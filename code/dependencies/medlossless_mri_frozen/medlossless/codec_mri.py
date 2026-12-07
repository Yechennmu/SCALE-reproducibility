"""P2-MRI M0/M1/M2 causal multi-sequence lossless codec."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from time import perf_counter

import numpy as np
import torch

from .bitstream_mri import BitstreamError, FRAME, pack_container, pack_frame, parse_container, read_frame
from .codec_g0 import decode_image, encode_image
from .entropy import GaussianRans
from .learned_model_mri import MriCausalProbabilityModel, parameter_count
from .polyphase import level_shapes, med_neighbors, neighbors, stage_positions
from .predictor import med_prediction, pairwise_variation, residuals


@lru_cache(maxsize=12)
def load_checkpoint(path: str):
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    model = MriCausalProbabilityModel(
        checkpoint["variant"], hidden=int(checkpoint.get("config", {}).get("hidden", 64)),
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


def checkpoint_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pixel_sha256(array: np.ndarray) -> str:
    value = np.asarray(array)
    little = np.ascontiguousarray(value.astype(value.dtype.newbyteorder("<"), copy=False))
    return hashlib.sha256(little.tobytes()).hexdigest()


def reference_sha256(references: tuple[np.ndarray, ...] | None) -> str:
    if references is None:
        return hashlib.sha256(b"").hexdigest()
    digest = hashlib.sha256()
    for reference in references:
        value = np.asarray(reference)
        digest.update(value.astype(value.dtype.newbyteorder("<"), copy=False).tobytes(order="C"))
    return digest.hexdigest()


def _bounds(dtype, bits):
    offset = 1 << (bits - 1) if dtype.kind == "i" else 0
    return -offset, (1 << bits) - 1 - offset


def _check_values(values, dtype, bits):
    minimum, maximum = _bounds(dtype, bits)
    values = np.asarray(values)
    if values.size and (int(values.min()) < minimum or int(values.max()) > maximum):
        raise ValueError(f"pixel values outside BitsStored={bits} range [{minimum}, {maximum}]")


def _fine_to_coarse(image, levels):
    result = [np.asarray(image)]
    for _ in range(levels):
        result.append(result[-1][::2, ::2])
    return result


def _stages(shapes):
    for level, shape in reversed(list(enumerate(shapes[:-1]))):
        for stage, positions in zip(("A", "B"), stage_positions(shape)):
            yield level, shape, stage, positions


def gate_features(known, positions, stage, references, value_scale):
    """Compute M2 gate signals from references and already decoded coarse data."""
    ref_features = []
    for reference in references:
        values, valid = neighbors(reference, positions, stage)
        count = np.maximum(valid.sum(axis=1), 1)
        mean = values.sum(axis=1) / count
        variance = ((values - mean[:, None]) ** 2 * valid).sum(axis=1) / count
        ref_features.append(np.log1p(variance) / np.log1p(value_scale))
    parent_rows = (positions[:, 0] // 2) * 2
    parent_cols = (positions[:, 1] // 2) * 2
    coarse = known[parent_rows, parent_cols].astype(np.float32)
    reference_parent = references[0][parent_rows, parent_cols].astype(np.float32)
    difference = (coarse - reference_parent) / value_scale
    return np.stack((ref_features[0], ref_features[1], difference), axis=1).astype(np.float32)


def inter_gate_features(known, positions, stage, prev_flair, value_scale):
    """Compute M3 layer-to-layer gate signals from previous FLAIR context."""
    values, valid = neighbors(prev_flair, positions, stage)
    count = np.maximum(valid.sum(axis=1), 1)
    mean = values.sum(axis=1) / count
    variance = ((values - mean[:, None]) ** 2 * valid).sum(axis=1) / count
    var_norm = np.log1p(variance) / np.log1p(value_scale)
    parent_rows = (positions[:, 0] // 2) * 2
    parent_cols = (positions[:, 1] // 2) * 2
    coarse = known[parent_rows, parent_cols].astype(np.float32)
    previous = prev_flair[parent_rows, parent_cols].astype(np.float32)
    difference = (coarse - previous) / value_scale
    return np.stack((var_norm, difference), axis=1).astype(np.float32)


def build_features(values, valid, prediction, references, variant, value_scale, gate=None, prev_flair_at_pos=None, gate_inter=None):
    values = np.asarray(values).astype(np.int64, copy=False)
    valid = np.asarray(valid, dtype=bool)
    prediction = np.asarray(prediction).astype(np.int64, copy=False)
    centered = np.where(valid, values - prediction[:, None], 0)
    if references is None:
        refs = np.zeros((len(prediction), 2), dtype=np.float32)
    else:
        refs = np.asarray(references, dtype=np.float32)
        if refs.shape != (len(prediction), 2):
            raise ValueError("MRI references must have shape (N, 2)")
        if variant in ("m2", "m3"):
            if gate is None:
                raise ValueError("M2/M3 requires cross-sequence gate values")
    reference_slots = np.zeros((len(prediction), 2), dtype=np.float32) if references is None else (refs - prediction[:, None]) / value_scale
    if references is not None and variant in ("m2", "m3"):
        reference_slots = reference_slots * np.asarray(gate, dtype=np.float32)[:, None]
    slots = [reference_slots]
    if variant == "m3":
        if prev_flair_at_pos is None or gate_inter is None:
            raise ValueError("M3 requires previous FLAIR and inter-layer gate values")
        previous_slot = (np.asarray(prev_flair_at_pos, dtype=np.float32) - prediction) / value_scale
        slots.append(previous_slot[:, None] * np.asarray(gate_inter, dtype=np.float32)[:, None])
    return np.concatenate((
        (prediction / value_scale).astype(np.float32)[:, None],
        (centered / value_scale).astype(np.float32),
        valid.astype(np.float32),
        *slots,
    ), axis=1).astype(np.float32, copy=False)


def predict_context(known, positions, stage, references, model, coder, prev_flair=None):
    values, valid = neighbors(known, positions, stage)
    med_values, med_valid = med_neighbors(known, positions, stage)
    prediction = med_prediction(med_values, med_valid)
    reference_values = None
    gate_cross = None
    gate_inter = None
    gate_signal = None
    inter_signal = None
    previous_values = None
    if references is not None:
        reference_values = np.stack([reference[positions[:, 0], positions[:, 1]] for reference in references], axis=1)
        if model.variant in ("m2", "m3"):
            gate_signal = gate_features(known, positions, stage, references, model.value_scale)
            with torch.inference_mode():
                gate_cross = model.gate_cross(torch.from_numpy(gate_signal).to(next(model.parameters()).device)).cpu().numpy()
    if model.variant == "m3":
        if prev_flair is None:
            previous_values = np.zeros(len(positions), dtype=np.float32)
            gate_inter = np.ones(len(positions), dtype=np.float32)
        else:
            previous_values = prev_flair[positions[:, 0], positions[:, 1]]
            inter_signal = inter_gate_features(known, positions, stage, prev_flair, model.value_scale)
            with torch.inference_mode():
                gate_inter = model.gate_inter(torch.from_numpy(inter_signal).to(next(model.parameters()).device)).cpu().numpy()
    features = build_features(values, valid, prediction, reference_values, model.variant, model.value_scale, gate_cross, previous_values, gate_inter)
    means, scales = [], []
    with torch.inference_mode():
        for begin in range(0, len(features), 65536):
            tensor = torch.from_numpy(features[begin:begin + 65536]).to(next(model.parameters()).device)
            mean, scale = model(tensor)
            means.append(mean.cpu().numpy())
            scales.append(scale.cpu().numpy())
    mean_float = np.concatenate(means) if means else np.empty(0, dtype=np.float32)
    scale_float = np.concatenate(scales) if scales else np.empty(0, dtype=np.float32)
    mean_q = np.floor(mean_float.astype(np.float64) + 0.5).astype(np.int64)
    return prediction, mean_q, coder.build_indexes(scale_float), gate_cross, gate_inter


def _metadata(volume, bits, group, levels, slope, intercept, sequence_id, geometry, model_path, model, coder, references):
    return {
        "shape": list(volume.shape), "dtype": volume.dtype.str, "bits_stored": int(bits),
        "signed_offset": 1 << (bits - 1) if volume.dtype.kind == "i" else 0,
        "rescale_slope": str(slope), "rescale_intercept": str(intercept),
        "group": int(group), "levels": int(levels), "variant": model.variant,
        "model_id": f"P2-MRI-{model.variant}-neural-v2", "model_sha256": checkpoint_sha256(str(model_path)),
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
        refs = None if reference_levels is None else tuple(reference_levels[seq][level] for seq in range(2))
        previous = None if previous_levels is None else previous_levels[level]
        prediction, mean_q, indexes, gate_cross, gate_inter = predict_context(work, positions, stage, refs, model, coder, previous)
        target = levels_data[level][positions[:, 0], positions[:, 1]]
        symbols = residuals(target, prediction).astype(np.int64) - mean_q
        if symbols.size and (int(symbols.min()) < -(1 << 28) or int(symbols.max()) >= (1 << 28)):
            raise ValueError("MRI residual symbol outside safe rANS range")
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
    meta = _metadata(volume, bits_stored, group, levels, slope, intercept, sequence_id, geometry, model_path, model, coder, references)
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
    coarse_bytes = FRAME.size + len(frames[0])
    if index % meta["group"] == 0:
        codec = meta["anchor_codec_ids"][index // meta["group"]]
        return decode_image(codec, frames[0], shapes[0], dtype, meta["signed_offset"], meta["bits_stored"]), 0.0, 0.0
    coarse_index = index - index // meta["group"] - 1
    image = decode_image(meta["coarse_codec_ids"][coarse_index], frames[0], shapes[-1], dtype, meta["signed_offset"], meta["bits_stored"])
    reference_levels = None if references is None else tuple(_fine_to_coarse(reference, meta["levels"]) for reference in references)
    work = None
    cross_gates, inter_gates = [], []
    previous_levels = None if prev_flair is None else _fine_to_coarse(prev_flair, meta["levels"])
    for frame_index, (level, shape, stage, positions) in enumerate(_stages(shapes), start=1):
        if stage == "A":
            work = np.empty(shape, dtype=dtype)
            work[::2, ::2] = image
        refs = None if reference_levels is None else tuple(reference_levels[seq][level] for seq in range(2))
        previous = None if previous_levels is None else previous_levels[level]
        prediction, mean_q, indexes, gate_cross, gate_inter = predict_context(work, positions, stage, refs, model, coder, previous)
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
    coder = default_coder()
    if meta["scale_hash"] != coder.fingerprint:
        raise BitstreamError("MRI scale table fingerprint mismatch")
    if meta["variant"] == "m0":
        references = None
    else:
        if references is None or reference_sha256(tuple(np.asarray(x) for x in references)) != meta["reference_sha256"]:
            raise BitstreamError("MRI reference sequence hash mismatch")
    volume = np.empty(meta["shape"], dtype=np.dtype(meta["dtype"]))
    gates_cross, gates_inter = [], []
    previous = None
    for index, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        ref_slices = None if references is None else tuple(reference[index] for reference in references)
        image, mean_cross, mean_inter = _decode_slice(meta, stream, begin, end, index, model, coder, ref_slices, previous)
        volume[index] = image
        previous = image
        if mean_cross:
            gates_cross.append(mean_cross)
        if mean_inter:
            gates_inter.append(mean_inter)
    voxels = int(np.prod(volume.shape, dtype=np.int64))
    return volume, {"operation": "decode", "sequence_id": meta["sequence_id"], "variant": meta["variant"], "shape": list(volume.shape), "total_bytes": len(data), "header_bytes": offsets[0], "bpv": 8 * len(data) / voxels, "elapsed_seconds": perf_counter() - start, "mean_g": float(np.mean(gates_cross)) if gates_cross else None, "mean_g_cross": float(np.mean(gates_cross)) if gates_cross else None, "mean_g_inter": float(np.mean(gates_inter)) if gates_inter else None}
