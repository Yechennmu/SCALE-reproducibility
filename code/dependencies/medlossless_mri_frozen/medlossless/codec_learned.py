"""C0/C1 learned causal lossless volume codec."""

from functools import lru_cache
import hashlib
import os
from time import perf_counter

import numpy as np
import torch

from .bitstream_p1 import BitstreamError, FRAME, pack_container, pack_frame, parse_container, read_frame
from .codec_g0 import decode_image, encode_image
from .entropy import GaussianRans
from .learned_model import CausalProbabilityModel, parameter_count
from .polyphase import level_shapes, neighbors, stage_positions
from .predictor import median_prediction, pairwise_variation, residuals


@lru_cache(maxsize=8)
def load_checkpoint(path):
    """Load a CPU checkpoint and construct the deterministic inference model."""
    checkpoint_path = str(path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    variant = checkpoint["variant"]
    config = checkpoint.get("config", {})
    model = CausalProbabilityModel(
        variant, hidden=int(config.get("hidden", 64)),
        value_scale=float(config.get("value_scale", 4096.0)),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    device = torch.device(os.environ.get("MEDLOSSLESS_MODEL_DEVICE", "cpu"))
    model.to(device)
    return model, checkpoint


@lru_cache(maxsize=1)
def default_coder():
    return GaussianRans.frozen_g0()


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bounds(dtype, bits):
    offset = 1 << (bits - 1) if dtype.kind == "i" else 0
    return -offset, (1 << bits) - 1 - offset


def _check_values(values, dtype, bits):
    minimum, maximum = _bounds(dtype, bits)
    values = np.asarray(values)
    if values.size and (int(values.min()) < minimum or int(values.max()) > maximum):
        raise ValueError(f"pixel values outside BitsStored={bits} range [{minimum}, {maximum}]")


def _stages(shapes):
    for level, shape in reversed(list(enumerate(shapes[:-1]))):
        for stage, positions in zip(("A", "B"), stage_positions(shape)):
            yield level, shape, stage, positions


def build_features(values, valid, prediction, reference, variant, value_scale):
    """Build model features from causal integer context only."""
    values = np.asarray(values).astype(np.int64, copy=False)
    valid = np.asarray(valid, dtype=bool)
    prediction = np.asarray(prediction).astype(np.int64, copy=False)
    centered = np.where(valid, values - prediction[:, None], 0)
    base = [
        (prediction / value_scale).astype(np.float32)[:, None],
        (centered / value_scale).astype(np.float32),
        valid.astype(np.float32),
    ]
    if variant in ("c1", "c1r"):
        if reference is None:
            raise ValueError("C1 requires a reference level")
        reference = np.asarray(reference).astype(np.int64, copy=False)
        base.append(((reference - prediction) / value_scale).astype(np.float32)[:, None])
    elif variant in ("c0", "c0r"):
        base.append(np.zeros((len(prediction), 1), dtype=np.float32))
    else:
        raise ValueError("variant must be c0 or c1")
    return np.concatenate(base, axis=1)


def predict_context(known, positions, stage, reference, model, coder):
    """Predict integer residual means and shared-CDF indexes causally."""
    values, valid = neighbors(known, positions, stage)
    prediction = median_prediction(values, valid)
    reference_values = None if reference is None else reference[positions[:, 0], positions[:, 1]]
    features = build_features(
        values, valid, prediction, reference_values, model.variant, model.value_scale
    )
    means = []
    scales = []
    with torch.inference_mode():
        for begin in range(0, len(features), 65536):
            tensor = torch.from_numpy(features[begin:begin + 65536]).to(next(model.parameters()).device)
            mean, scale = model(tensor)
            means.append(mean.cpu().numpy())
            scales.append(scale.cpu().numpy())
    mean_float = np.concatenate(means) if means else np.empty(0, dtype=np.float32)
    scale_float = np.concatenate(scales) if scales else np.empty(0, dtype=np.float32)
    if model.variant.endswith("r"):
        values, valid = neighbors(known, positions, stage)
        variation, pairs = pairwise_variation(values, valid)
        base_scale = np.maximum(0.5, np.divide(variation, pairs)).astype(np.float32)
        scale_float = base_scale * np.exp(np.clip(scale_float, -4.0, 4.0))
    mean_q = np.floor(mean_float.astype(np.float64) + 0.5).astype(np.int64)
    indexes = coder.build_indexes(scale_float)
    return prediction, mean_q, indexes


def _fine_to_coarse(image, levels):
    result = [np.asarray(image)]
    for _ in range(levels):
        result.append(result[-1][::2, ::2])
    return result


def _metadata(volume, bits, group, levels, slope, intercept, model_path, model, coder, ct_geometry=None):
    return {
        "shape": list(volume.shape), "dtype": volume.dtype.str, "bits_stored": int(bits),
        "signed_offset": 1 << (bits - 1) if volume.dtype.kind == "i" else 0,
        "rescale_slope": str(slope), "rescale_intercept": str(intercept),
        "group": int(group), "levels": int(levels), "variant": model.variant,
        "model_id": f"P1-{model.variant}-neural-v2", "model_sha256": checkpoint_sha256(model_path),
        "scale_hash": coder.fingerprint, "value_scale": str(model.value_scale),
        "anchor_codec_ids": [], "coarse_codec_ids": [],
        **({"ct_geometry": ct_geometry} if ct_geometry is not None else {}),
    }


def _encode_slice(image, previous, levels, offset, model, coder):
    levels_data = _fine_to_coarse(image, levels)
    previous_data = None if previous is None else _fine_to_coarse(previous, levels)
    codec, coarse = encode_image(levels_data[-1], offset)
    frames = [pack_frame(coarse)]
    coarse_bytes = len(frames[0])
    rans_bytes = 0
    bypass_bits = 0
    work = None
    for level, shape, stage, positions in _stages(level_shapes(image.shape, levels)):
        if stage == "A":
            work = np.empty(shape, dtype=image.dtype)
            work[::2, ::2] = levels_data[level + 1]
        reference = None if model.variant in ("c0", "c0r") else previous_data[level]
        prediction, mean_q, indexes = predict_context(work, positions, stage, reference, model, coder)
        target = levels_data[level][positions[:, 0], positions[:, 1]]
        symbols = residuals(target, prediction).astype(np.int64) - mean_q
        if symbols.size and (int(symbols.min()) < -(1 << 28) or int(symbols.max()) >= (1 << 28)):
            raise ValueError("learned residual symbol outside safe rANS range")
        payload = coder.encode(symbols.astype(np.int32), indexes)
        frames.append(pack_frame(payload))
        rans_bytes += len(frames[-1])
        bypass_bits += coder.bypass_bits(symbols, indexes)
        work[positions[:, 0], positions[:, 1]] = target
    return codec, b"".join(frames), coarse_bytes, rans_bytes, bypass_bits


def _report(total_bytes, shape, header_bytes, anchors, coarse, rans, bypass_bits, operation, elapsed, model):
    voxels = int(np.prod(shape, dtype=np.int64))
    return {
        "operation": operation, "variant": model.variant, "shape": list(shape),
        "total_bytes": int(total_bytes), "header_bytes": int(header_bytes),
        "anchor_bytes": int(anchors), "coarse_bytes": int(coarse),
        "rans_bytes": int(rans), "bypass_bits": int(bypass_bits),
        "bypass_bytes_ceil": int((bypass_bits + 7) // 8),
        "payload_bytes": int(total_bytes - header_bytes),
        "bpv": float(8 * total_bytes / voxels), "payload_bpv": float(8 * (total_bytes - header_bytes) / voxels),
        "elapsed_seconds": float(elapsed), "parameter_count": int(parameter_count(model)),
    }


def encode(volume, bits_stored, model_path, group=8, levels=3, slope="1", intercept="0", ct_geometry=None):
    """Encode a complete integer volume with C0 or C1."""
    start = perf_counter()
    volume = np.asarray(volume)
    if volume.ndim != 3 or volume.dtype.kind not in "iu":
        raise ValueError("expected a 3D integer volume")
    if type(bits_stored) is not int or not 1 <= bits_stored <= 8 * volume.dtype.itemsize:
        raise ValueError("invalid BitsStored")
    if type(group) is not int or group < 1 or type(levels) is not int or not 0 <= levels <= 32:
        raise ValueError("invalid group or levels")
    _check_values(volume, volume.dtype, bits_stored)
    model, _ = load_checkpoint(str(model_path))
    coder = default_coder()
    meta = _metadata(volume, bits_stored, group, levels, slope, intercept, str(model_path), model, coder, ct_geometry)
    layers = []
    anchors = coarse = rans = bypass_bits = 0
    for index, image in enumerate(volume):
        if index % group == 0:
            codec, payload = encode_image(image, meta["signed_offset"])
            layer = pack_frame(payload)
            meta["anchor_codec_ids"].append(codec)
            anchors += len(layer)
        else:
            previous = volume[index - 1]
            codec, layer, coarse_bytes, rans_layer, bypass = _encode_slice(
                image, previous, levels, meta["signed_offset"], model, coder
            )
            meta["coarse_codec_ids"].append(codec)
            coarse += coarse_bytes
            rans += rans_layer
            bypass_bits += bypass
        layers.append(layer)
    stream, header = pack_container(meta, layers)
    stats = _report(len(stream), volume.shape, header, anchors, coarse, rans, bypass_bits, "encode", perf_counter() - start, model)
    stats["dtype"] = volume.dtype.str
    stats["model_sha256"] = meta["model_sha256"]
    return stream, stats


def _decode_slice(meta, stream, start, limit, index, model, coder, previous):
    dtype = np.dtype(meta["dtype"])
    bits, group, levels = meta["bits_stored"], meta["group"], meta["levels"]
    shapes = level_shapes(meta["shape"][1:], levels)
    expected = 1 if index % group == 0 else 1 + 2 * levels
    frames = []
    cursor = start
    for _ in range(expected):
        payload, cursor = read_frame(stream, cursor, limit)
        frames.append(payload)
    if cursor != limit:
        raise BitstreamError("unexpected bytes after P1 layer frames")
    coarse_bytes = FRAME.size + len(frames[0])
    if index % group == 0:
        codec = meta["anchor_codec_ids"][index // group]
        image = decode_image(codec, frames[0], shapes[0], dtype, meta["signed_offset"], bits)
        return image, coarse_bytes, 0, 0, 0
    coarse_index = index - index // group - 1
    image = decode_image(meta["coarse_codec_ids"][coarse_index], frames[0], shapes[-1], dtype, meta["signed_offset"], bits)
    previous_data = _fine_to_coarse(previous, levels) if model.variant in ("c1", "c1r") else None
    work = None
    rans_bytes = 0
    bypass_bits = 0
    for frame_index, (level, shape, stage, positions) in enumerate(_stages(shapes), start=1):
        if stage == "A":
            work = np.empty(shape, dtype=dtype)
            work[::2, ::2] = image
        reference = None if model.variant in ("c0", "c0r") else previous_data[level]
        prediction, mean_q, indexes = predict_context(work, positions, stage, reference, model, coder)
        try:
            symbols = coder.decode(frames[frame_index], indexes).astype(np.int64)
            residual = symbols + mean_q
            pixels = prediction + residual
            _check_values(pixels, dtype, bits)
        except (ValueError, RuntimeError) as exc:
            raise BitstreamError(f"invalid P1 layer {index} phase {stage}: {exc}") from exc
        work[positions[:, 0], positions[:, 1]] = pixels.astype(dtype)
        if stage == "B":
            image = work
        rans_bytes += FRAME.size + len(frames[frame_index])
        bypass_bits += coder.bypass_bits(symbols, indexes)
    return work, coarse_bytes, rans_bytes, bypass_bits, 0


def decode(data, model_path):
    """Decode a P1 stream with only the stream and checkpoint available."""
    start = perf_counter()
    meta, offsets, stream = parse_container(data)
    model, _ = load_checkpoint(str(model_path))
    digest = checkpoint_sha256(str(model_path))
    if digest != meta["model_sha256"] or model.variant != meta["variant"]:
        raise BitstreamError("P1 checkpoint hash or variant mismatch")
    coder = default_coder()
    if meta["scale_hash"] != coder.fingerprint:
        raise BitstreamError("P1 scale table fingerprint mismatch")
    volume = np.empty(meta["shape"], dtype=np.dtype(meta["dtype"]))
    anchors = coarse = rans = bypass_bits = 0
    previous = None
    for index, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        image, anchor_bytes, coarse_bytes, rans_layer, bypass = _decode_slice(
            meta, stream, begin, end, index, model, coder, previous
        )
        volume[index] = image
        previous = image
        if index % meta["group"] == 0:
            anchors += anchor_bytes
        else:
            coarse += coarse_bytes
        rans += rans_layer
        bypass_bits += bypass
    stats = _report(len(data), meta["shape"], offsets[0], anchors, coarse, rans, bypass_bits, "decode", perf_counter() - start, model)
    stats["dtype"] = np.dtype(meta["dtype"]).str
    stats["model_sha256"] = meta["model_sha256"]
    return volume, stats









