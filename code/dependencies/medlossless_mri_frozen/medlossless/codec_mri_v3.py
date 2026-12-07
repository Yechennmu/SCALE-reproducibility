"""JPEG-LS-base MRI v3 codecs with MED residual features and channel attention."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from time import perf_counter

import numpy as np
import torch

from .bitstream_mri import BitstreamError, FRAME, pack_container, pack_frame, parse_container, read_frame
from .codec_g0 import decode_image, encode_image
from .codec_mri import _check_values, _fine_to_coarse, _stages, checkpoint_sha256, pixel_sha256, reference_sha256
from .laplace_rans import LaplaceRans
from .learned_model_mri_v3 import MriV3Model, parameter_count
from .learned_model_mri_conv import causal_mask
from .polyphase import level_shapes, med_neighbors, neighbors, stage_positions
from .predictor import med_prediction, pairwise_variation, residuals


MODEL_TO_META = {"m1v3": "m1", "m2v3": "m2", "m3v3": "m3"}
META_TO_MODEL = {value: key for key, value in MODEL_TO_META.items()}
VALUE_SCALE = 4096.0


@lru_cache(maxsize=12)
def load_checkpoint(path: str):
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    model = MriV3Model(
        checkpoint["variant"], hidden=int(checkpoint.get("config", {}).get("hidden", 32)),
        value_scale=float(checkpoint.get("config", {}).get("value_scale", VALUE_SCALE)),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    device = torch.device(os.environ.get("MEDLOSSLESS_MODEL_DEVICE", "cpu"))
    model.to(device)
    return model, checkpoint


@lru_cache(maxsize=1)
def default_coder():
    return LaplaceRans.frozen_lap()


def _base_scale(values, valid):
    variation, pairs = pairwise_variation(values, valid)
    return np.maximum(0.5, np.divide(variation, pairs)).astype(np.float32)


def _feature_map(work, refs, prev_flair, value_scale, mask, stage):
    """Build causal features with MED residuals at already known phase-A pixels."""
    residual_map = np.zeros_like(work, dtype=np.float32)
    if stage == "B":
        known_positions = stage_positions(work.shape)[0]
        med_values, med_valid = med_neighbors(work, known_positions, "A")
        prediction = med_prediction(med_values, med_valid)
        known = work[known_positions[:, 0], known_positions[:, 1]].astype(np.float32)
        residual_map[known_positions[:, 0], known_positions[:, 1]] = known - prediction.astype(np.float32)
    channels = [np.where(mask, residual_map / value_scale, 0.0).astype(np.float32)]
    channels.extend(np.asarray(reference, dtype=np.float32) / value_scale for reference in refs)
    if prev_flair is not None:
        channels.append(np.asarray(prev_flair, dtype=np.float32) / value_scale)
    return np.stack(channels, axis=0).astype(np.float32, copy=False)


def _dense_mean_prediction(work, positions, stage, refs, prev_flair, model, coder):
    mask = causal_mask(work.shape, stage).cpu().numpy().astype(bool, copy=False)
    feature_map = _feature_map(work, refs, prev_flair if model.variant == "m3v3" else None, model.value_scale, mask, stage)
    device = next(model.parameters()).device
    with torch.inference_mode():
        outputs = model(torch.from_numpy(feature_map[None]).to(device), torch.from_numpy(mask).to(device))
    mean_map = outputs[0]
    rows, cols = positions[:, 0], positions[:, 1]
    row_tensor = torch.from_numpy(np.asarray(rows, dtype=np.int64).copy()).to(device)
    col_tensor = torch.from_numpy(np.asarray(cols, dtype=np.int64).copy()).to(device)
    mean_q = np.floor(mean_map[0, 0, row_tensor, col_tensor].cpu().numpy().astype(np.float64) + 0.5).astype(np.int64)
    values, valid = neighbors(work, positions, stage)
    med_values, med_valid = med_neighbors(work, positions, stage)
    prediction = med_prediction(med_values, med_valid)
    indexes = coder.build_indexes(_base_scale(values, valid))
    return prediction, mean_q, indexes


def _metadata(volume, bits, group, levels, sequence_id, geometry, model_path, model, coder, references):
    return {
        "shape": list(volume.shape), "dtype": volume.dtype.str,
        "bits_stored": int(bits), "signed_offset": 1 << (bits - 1) if volume.dtype.kind == "i" else 0,
        "rescale_slope": "1", "rescale_intercept": "0", "group": int(group), "levels": int(levels),
        "variant": MODEL_TO_META[model.variant], "route_variant": model.variant,
        "model_id": f"P2-MRI-{model.variant}-v3", "model_sha256": checkpoint_sha256(str(model_path)),
        "scale_hash": coder.fingerprint, "value_scale": str(model.value_scale), "sequence_id": sequence_id,
        "reference_sha256": reference_sha256(references),
        "geometry": geometry or {"shape": list(volume.shape[1:]), "affine_sha256": ""},
        "anchor_codec_ids": [], "coarse_codec_ids": [],
    }


def _encode_slice(image, references, previous, levels, offset, model, coder):
    is_m3 = model.variant == "m3v3"
    target_image = image.astype(np.int64) - previous.astype(np.int64) if is_m3 else image
    target_image = target_image.astype(image.dtype, copy=False)
    levels_data = _fine_to_coarse(target_image, levels)
    reference_levels = tuple(_fine_to_coarse(reference, levels) for reference in references)
    previous_levels = _fine_to_coarse(previous, levels) if is_m3 else None
    codec, coarse = encode_image(levels_data[-1], offset)
    frames = [pack_frame(coarse)]
    work = None
    for level, shape, stage, positions in _stages(level_shapes(image.shape, levels)):
        if stage == "A":
            work = np.empty(shape, dtype=image.dtype)
            work[::2, ::2] = levels_data[level + 1]
        refs = tuple(reference_levels[index][level] for index in range(2))
        previous_level = None if previous_levels is None else previous_levels[level]
        prediction, mean_q, indexes = _dense_mean_prediction(work, positions, stage, refs, previous_level, model, coder)
        target = levels_data[level][positions[:, 0], positions[:, 1]]
        symbols = residuals(target, prediction).astype(np.int64) - mean_q
        frames.append(pack_frame(coder.encode(symbols.astype(np.int32), indexes)))
        work[positions[:, 0], positions[:, 1]] = target
    return codec, b"".join(frames)


def encode(volume, bits_stored, model_path, *, sequence_id="FLAIR", references=None,
           geometry=None, group=8, levels=3):
    start = perf_counter()
    volume = np.asarray(volume)
    if volume.ndim != 3 or volume.dtype.kind not in "iu" or not volume.size:
        raise ValueError("expected a nonempty 3D integer MRI volume")
    model, _ = load_checkpoint(str(model_path))
    if references is None or len(references) != 2:
        raise ValueError("Route AB-v3 requires T1 and T2 references")
    references = tuple(np.asarray(reference) for reference in references)
    if any(reference.shape != volume.shape for reference in references):
        raise ValueError("MRI references must match the target shape")
    _check_values(volume, volume.dtype, bits_stored)
    coder = default_coder()
    meta = _metadata(volume, bits_stored, group, levels, sequence_id, geometry, model_path, model, coder, references)
    layers, anchors, coarse, rans = [], 0, 0, 0
    for index, image in enumerate(volume):
        if index % group == 0:
            codec, payload = encode_image(image, meta["signed_offset"])
            layer = pack_frame(payload)
            meta["anchor_codec_ids"].append(codec)
            anchors += len(layer)
        else:
            previous = volume[index - 1]
            ref_slice = tuple(reference[index] for reference in references)
            codec, layer = _encode_slice(image, ref_slice, previous, levels, meta["signed_offset"], model, coder)
            meta["coarse_codec_ids"].append(codec)
            coarse += FRAME.size + len(layer)
            rans += len(layer)
        layers.append(layer)
    stream, header = pack_container(meta, layers)
    voxels = int(np.prod(volume.shape, dtype=np.int64))
    return stream, {
        "operation": "encode", "sequence_id": sequence_id, "variant": model.variant,
        "shape": list(volume.shape), "total_bytes": len(stream), "header_bytes": header,
        "anchor_bytes": anchors, "coarse_bytes": coarse, "rans_bytes": rans,
        "bpv": 8 * len(stream) / voxels, "elapsed_seconds": perf_counter() - start,
        "parameter_count": parameter_count(model),
    }


def _decode_slice(meta, stream, start, limit, index, model, coder, references, previous):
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
        return decode_image(codec, frames[0], shapes[0], dtype, meta["signed_offset"], meta["bits_stored"])
    is_m3 = model.variant == "m3v3"
    coarse_index = index - index // meta["group"] - 1
    decoded_target = decode_image(meta["coarse_codec_ids"][coarse_index], frames[0], shapes[-1], dtype, meta["signed_offset"], meta["bits_stored"])
    reference_levels = tuple(_fine_to_coarse(reference, meta["levels"]) for reference in references)
    previous_levels = _fine_to_coarse(previous, meta["levels"]) if is_m3 else None
    work = None
    for frame_index, (level, shape, stage, positions) in enumerate(_stages(shapes), start=1):
        if stage == "A":
            work = np.empty(shape, dtype=dtype)
            work[::2, ::2] = decoded_target
        refs = tuple(reference_levels[item][level] for item in range(2))
        previous_level = None if previous_levels is None else previous_levels[level]
        prediction, mean_q, indexes = _dense_mean_prediction(work, positions, stage, refs, previous_level, model, coder)
        try:
            symbols = coder.decode(frames[frame_index], indexes).astype(np.int64)
            pixels = prediction + symbols + mean_q
            _check_values(pixels, dtype, meta["bits_stored"])
        except (ValueError, RuntimeError) as exc:
            raise BitstreamError(f"invalid MRI layer {index} phase {stage}: {exc}") from exc
        work[positions[:, 0], positions[:, 1]] = pixels.astype(dtype)
        if stage == "B":
            decoded_target = work
    if is_m3:
        return (decoded_target.astype(np.int64) + previous.astype(np.int64)).astype(dtype)
    return decoded_target


def decode(data, model_path, *, references=None):
    start = perf_counter()
    meta, offsets, stream = parse_container(data)
    if not str(meta.get("model_id", "")).endswith("-v3"):
        raise BitstreamError("not a Route AB-v3 MRI stream")
    model, _ = load_checkpoint(str(model_path))
    if checkpoint_sha256(str(model_path)) != meta["model_sha256"] or MODEL_TO_META[model.variant] != meta["variant"]:
        raise BitstreamError("Route AB-v3 checkpoint hash or variant mismatch")
    coder = default_coder()
    if meta["scale_hash"] != coder.fingerprint:
        raise BitstreamError("scale table fingerprint mismatch")
    if references is None:
        raise BitstreamError("Route AB-v3 decode requires T1 and T2 references")
    references = tuple(np.asarray(reference) for reference in references)
    if reference_sha256(references) != meta["reference_sha256"]:
        raise BitstreamError("MRI reference sequence hash mismatch")
    volume = np.empty(meta["shape"], dtype=np.dtype(meta["dtype"]))
    previous = None
    for index, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        ref_slice = tuple(reference[index] for reference in references)
        volume[index] = _decode_slice(meta, stream, begin, end, index, model, coder, ref_slice, previous)
        previous = volume[index]
    voxels = int(np.prod(volume.shape, dtype=np.int64))
    return volume, {
        "operation": "decode", "sequence_id": meta["sequence_id"], "variant": model.variant,
        "shape": list(volume.shape), "total_bytes": len(data), "header_bytes": offsets[0],
        "bpv": 8 * len(data) / voxels, "elapsed_seconds": perf_counter() - start,
    }


__all__ = ["encode", "decode", "load_checkpoint", "default_coder", "pixel_sha256"]
