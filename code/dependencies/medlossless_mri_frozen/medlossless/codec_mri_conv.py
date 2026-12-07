"""MRI lossless codec using dense masked-convolution probability maps."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from time import perf_counter

import numpy as np
import torch

from .bitstream_mri import BitstreamError, FRAME, pack_container, pack_frame, parse_container, read_frame
from .codec_g0 import decode_image, encode_image
from .codec_mri import (
    _bounds,
    _check_values,
    _fine_to_coarse,
    _stages,
    checkpoint_sha256,
    pixel_sha256,
    reference_sha256,
)
from .entropy import GaussianRans
from .learned_model_mri_conv import MriConvModel, causal_mask, parameter_count
from .polyphase import level_shapes, med_neighbors, neighbors
from .predictor import med_prediction, residuals


@lru_cache(maxsize=12)
def load_checkpoint(path: str):
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    model = MriConvModel(
        checkpoint["variant"], hidden=int(checkpoint.get("config", {}).get("hidden", 32)),
        value_scale=float(checkpoint.get("config", {}).get("value_scale", 4096.0)),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    device = torch.device(os.environ.get("MEDLOSSLESS_MODEL_DEVICE", "cpu"))
    model.to(device)
    return model, checkpoint


@lru_cache(maxsize=1)
def default_coder():
    return GaussianRans.frozen_g0()


def _feature_map(work, refs, prev_flair, value_scale: float, mask: np.ndarray) -> np.ndarray:
    channels = [np.where(mask, np.asarray(work), 0).astype(np.float32) / value_scale]
    if refs is not None:
        channels.extend(np.asarray(reference, dtype=np.float32) / value_scale for reference in refs)
    if prev_flair is not None:
        channels.append(np.asarray(prev_flair, dtype=np.float32) / value_scale)
    return np.stack(channels, axis=0).astype(np.float32, copy=False)


def _dense_prediction(work, positions, stage, refs, prev_flair, model, coder):
    mask = causal_mask(work.shape, stage).cpu().numpy().astype(bool, copy=False)
    feature_map = _feature_map(work, refs, prev_flair if model.variant == "m3" else None, model.value_scale, mask)
    device = next(model.parameters()).device
    with torch.inference_mode():
        outputs = model(torch.from_numpy(feature_map[None]).to(device), torch.from_numpy(mask).to(device))
    mean_map, scale_map = outputs[:2]
    rows, cols = positions[:, 0], positions[:, 1]
    row_tensor = torch.from_numpy(np.asarray(rows, dtype=np.int64).copy()).to(device)
    col_tensor = torch.from_numpy(np.asarray(cols, dtype=np.int64).copy()).to(device)
    mean_q = np.floor(mean_map[0, 0, row_tensor, col_tensor].cpu().numpy().astype(np.float64) + 0.5).astype(np.int64)
    scales = scale_map[0, 0, row_tensor, col_tensor].cpu().numpy()
    indexes = coder.build_indexes(scales)
    gate_cross = gate_inter = None
    output_index = 2
    if model.variant in ("m2", "m3"):
        gate_map = outputs[output_index][0, 0, row_tensor, col_tensor]
        gate_cross = model.gate_cross(gate_map).cpu().numpy()
        output_index += 1
    if model.variant == "m3":
        gate_map = outputs[output_index][0, 0, row_tensor, col_tensor]
        gate_inter = model.gate_inter(gate_map).cpu().numpy()
    med_values, med_valid = med_neighbors(work, positions, stage)
    prediction = med_prediction(med_values, med_valid)
    return prediction, mean_q, indexes, gate_cross, gate_inter


def _metadata_conv(volume, bits, group, levels, slope, intercept, sequence_id, geometry, model_path, model, coder, references):
    return {
        "shape": list(volume.shape), "dtype": volume.dtype.str, "bits_stored": int(bits),
        "signed_offset": 1 << (bits - 1) if volume.dtype.kind == "i" else 0,
        "rescale_slope": str(slope), "rescale_intercept": str(intercept),
        "group": int(group), "levels": int(levels), "variant": model.variant,
        "model_id": f"P2-MRI-{model.variant}-conv-v1", "model_sha256": checkpoint_sha256(str(model_path)),
        "scale_hash": coder.fingerprint, "value_scale": str(model.value_scale),
        "sequence_id": sequence_id, "reference_sha256": reference_sha256(references),
        "geometry": geometry or {"shape": list(volume.shape[1:]), "affine_sha256": ""},
        "anchor_codec_ids": [], "coarse_codec_ids": [],
    }


def _encode_slice(image, references, prev_flair, levels, offset, model, coder):
    levels_data = _fine_to_coarse(image, levels)
    reference_levels = None if references is None else tuple(_fine_to_coarse(reference, levels) for reference in references)
    previous_levels = None if prev_flair is None else _fine_to_coarse(prev_flair, levels)
    codec, coarse = encode_image(levels_data[-1], offset)
    frames = [pack_frame(coarse)]
    coarse_bytes, rans_bytes, bypass_bits = len(frames[0]), 0, 0
    work = None
    cross_gates, inter_gates = [], []
    for level, shape, stage, positions in _stages(level_shapes(image.shape, levels)):
        if stage == "A":
            work = np.empty(shape, dtype=image.dtype)
            work[::2, ::2] = levels_data[level + 1]
        refs = None if reference_levels is None else tuple(reference_levels[index][level] for index in range(2))
        previous = None if previous_levels is None else previous_levels[level]
        prediction, mean_q, indexes, gate_cross, gate_inter = _dense_prediction(work, positions, stage, refs, previous, model, coder)
        target = levels_data[level][positions[:, 0], positions[:, 1]]
        symbols = residuals(target, prediction).astype(np.int64) - mean_q
        payload = coder.encode(symbols.astype(np.int32), indexes)
        frames.append(pack_frame(payload))
        rans_bytes += len(frames[-1])
        bypass_bits += coder.bypass_bits(symbols, indexes)
        if gate_cross is not None:
            cross_gates.append(float(np.mean(gate_cross)))
        if gate_inter is not None:
            inter_gates.append(float(np.mean(gate_inter)))
        work[positions[:, 0], positions[:, 1]] = target
    return codec, b"".join(frames), coarse_bytes, rans_bytes, bypass_bits, cross_gates, inter_gates


def encode(volume, bits_stored, model_path, *, sequence_id="T1", references=None, geometry=None, group=8, levels=3, slope="1", intercept="0"):
    start = perf_counter()
    volume = np.asarray(volume)
    if volume.ndim != 3 or volume.dtype.kind not in "iu" or not volume.size:
        raise ValueError("expected a nonempty 3D integer MRI volume")
    if sequence_id not in ("T1", "T2", "FLAIR"):
        raise ValueError("invalid MRI sequence_id")
    model, _ = load_checkpoint(str(model_path))
    if model.variant == "m0" and references is not None:
        raise ValueError("M0 does not accept references")
    if model.variant != "m0" and references is None:
        raise ValueError("M1/M2/M3 require T1 and T2 references")
    if references is not None:
        references = tuple(np.asarray(reference) for reference in references)
        if len(references) != 2 or any(reference.shape != volume.shape for reference in references):
            raise ValueError("MRI references must be two volumes matching the target shape")
    _check_values(volume, volume.dtype, bits_stored)
    coder = default_coder()
    meta = _metadata_conv(volume, bits_stored, group, levels, slope, intercept, sequence_id, geometry, model_path, model, coder, references)
    layers, anchors, coarse, rans, bypass_bits, cross_gates, inter_gates = [], 0, 0, 0, 0, [], []
    for index, image in enumerate(volume):
        if index % group == 0:
            codec, payload = encode_image(image, meta["signed_offset"])
            layer = pack_frame(payload)
            meta["anchor_codec_ids"].append(codec)
            anchors += len(layer)
        else:
            ref_slices = None if references is None else tuple(reference[index] for reference in references)
            previous = None if index == 0 else volume[index - 1]
            codec, layer, coarse_bytes, rans_bytes, bypass, layer_cross, layer_inter = _encode_slice(image, ref_slices, previous, levels, meta["signed_offset"], model, coder)
            meta["coarse_codec_ids"].append(codec)
            coarse += coarse_bytes
            rans += rans_bytes
            bypass_bits += bypass
            cross_gates.extend(layer_cross)
            inter_gates.extend(layer_inter)
        layers.append(layer)
    stream, header = pack_container(meta, layers)
    voxels = int(np.prod(volume.shape, dtype=np.int64))
    return stream, {"operation": "encode", "sequence_id": sequence_id, "variant": model.variant, "shape": list(volume.shape), "total_bytes": len(stream), "header_bytes": header, "bpv": 8 * len(stream) / voxels, "anchor_bytes": anchors, "coarse_bytes": coarse, "rans_bytes": rans, "bypass_bits": bypass_bits, "elapsed_seconds": perf_counter() - start, "parameter_count": parameter_count(model), "mean_g": float(np.mean(cross_gates)) if cross_gates else None, "mean_g_cross": float(np.mean(cross_gates)) if cross_gates else None, "mean_g_inter": float(np.mean(inter_gates)) if inter_gates else None}


def _decode_slice(meta, stream, start, limit, index, model, coder, references, prev_flair=None):
    dtype = np.dtype(meta["dtype"])
    shapes = level_shapes(meta["shape"][1:], meta["levels"])
    expected = 1 if index % meta["group"] == 0 else 1 + 2 * meta["levels"]
    frames, cursor = [], start
    for _ in range(expected):
        payload, cursor = read_frame(stream, cursor, limit)
        frames.append(payload)
    if cursor != limit:
        raise BitstreamError("unexpected bytes after MRI layer frames")
    if index % meta["group"] == 0:
        codec = meta["anchor_codec_ids"][index // meta["group"]]
        return decode_image(codec, frames[0], shapes[0], dtype, meta["signed_offset"], meta["bits_stored"]), 0.0, 0.0
    coarse_index = index - index // meta["group"] - 1
    image = decode_image(meta["coarse_codec_ids"][coarse_index], frames[0], shapes[-1], dtype, meta["signed_offset"], meta["bits_stored"])
    reference_levels = None if references is None else tuple(_fine_to_coarse(reference, meta["levels"]) for reference in references)
    previous_levels = None if prev_flair is None else _fine_to_coarse(prev_flair, meta["levels"])
    work = None
    cross_gates, inter_gates = [], []
    for frame_index, (level, shape, stage, positions) in enumerate(_stages(shapes), start=1):
        if stage == "A":
            work = np.empty(shape, dtype=dtype)
            work[::2, ::2] = image
        refs = None if reference_levels is None else tuple(reference_levels[item][level] for item in range(2))
        previous = None if previous_levels is None else previous_levels[level]
        prediction, mean_q, indexes, gate_cross, gate_inter = _dense_prediction(work, positions, stage, refs, previous, model, coder)
        try:
            symbols = coder.decode(frames[frame_index], indexes).astype(np.int64)
            pixels = prediction + symbols + mean_q
            _check_values(pixels, dtype, meta["bits_stored"])
        except (ValueError, RuntimeError) as exc:
            raise BitstreamError(f"invalid MRI layer {index} phase {stage}: {exc}") from exc
        if gate_cross is not None:
            cross_gates.append(float(np.mean(gate_cross)))
        if gate_inter is not None:
            inter_gates.append(float(np.mean(gate_inter)))
        work[positions[:, 0], positions[:, 1]] = pixels.astype(dtype)
        if stage == "B":
            image = work
    return work, float(np.mean(cross_gates)) if cross_gates else 0.0, float(np.mean(inter_gates)) if inter_gates else 0.0


def decode(data, model_path, *, references=None):
    start = perf_counter()
    meta, offsets, stream = parse_container(data)
    model, _ = load_checkpoint(str(model_path))
    if checkpoint_sha256(str(model_path)) != meta["model_sha256"] or model.variant != meta["variant"]:
        raise BitstreamError("MRI checkpoint hash or variant mismatch")
    if meta["scale_hash"] != default_coder().fingerprint:
        raise BitstreamError("MRI scale table fingerprint mismatch")
    if meta["variant"] == "m0":
        references = None
    elif references is None or reference_sha256(tuple(np.asarray(x) for x in references)) != meta["reference_sha256"]:
        raise BitstreamError("MRI reference sequence hash mismatch")
    volume = np.empty(meta["shape"], dtype=np.dtype(meta["dtype"]))
    gates_cross, gates_inter = [], []
    previous = None
    for index, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        ref_slices = None if references is None else tuple(reference[index] for reference in references)
        image, mean_cross, mean_inter = _decode_slice(meta, stream, begin, end, index, model, default_coder(), ref_slices, previous)
        volume[index] = image
        previous = image
        if mean_cross:
            gates_cross.append(mean_cross)
        if mean_inter:
            gates_inter.append(mean_inter)
    voxels = int(np.prod(volume.shape, dtype=np.int64))
    return volume, {"operation": "decode", "sequence_id": meta["sequence_id"], "variant": meta["variant"], "shape": list(volume.shape), "total_bytes": len(data), "header_bytes": offsets[0], "bpv": 8 * len(data) / voxels, "elapsed_seconds": perf_counter() - start, "mean_g": float(np.mean(gates_cross)) if gates_cross else None, "mean_g_cross": float(np.mean(gates_cross)) if gates_cross else None, "mean_g_inter": float(np.mean(gates_inter)) if gates_inter else None}


__all__ = ["encode", "decode", "load_checkpoint", "default_coder", "causal_mask", "pixel_sha256"]
