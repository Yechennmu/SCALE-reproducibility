"""Lossless MRI FLAIR refinement with causal flat flags and active Rice codes."""

from functools import lru_cache
import hashlib
import math
from struct import Struct
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bitstream_mri import FRAME, ZERO_LAYER, BitstreamError, pack_container, pack_frame, parse_container, read_frame
from .brain_mask import extract_brain_mask, rle_decode_mask, rle_encode_mask
from .codec_g0 import decode_image, encode_image
from .codec_mri import _check_values, _fine_to_coarse, _stages, checkpoint_sha256, pixel_sha256, reference_sha256
from .codec_mri_v2 import VALUE_SCALE, _base_scale, _feature_map
from .flat_detector import is_flat_3d
from .learned_model_mri_conv import causal_mask
from .learned_model_mri_v2 import MriV2Model, parameter_count
from .polyphase import level_shapes, med_neighbors, neighbors
from .predictor import med_prediction
from .rice_codec import MAX_K, rice_decode, rice_decode_unsigned, rice_encode, rice_encode_unsigned


BASE_VARIANT = {"m1flat": "m1v2", "m2flat": "m2v2", "m3flat": "m2v2"}
MODEL_TO_META = {"m1flat": "m1", "m2flat": "m2", "m3flat": "m3"}
COUNT = Struct("<I")
FLAG_HEADER = Struct("<IIB")  # Active count, Rice payload length, Rice k.
RICE_PROFILES = {
    1: hashlib.sha256(b"mri-flat-v1:rice-zigzag-k0-10-msb").hexdigest(),
    2: hashlib.sha256(b"mri-flat-v2:rice-zigzag-k0-10-msb,flags-active-gap-rice").hexdigest(),
    3: hashlib.sha256(b"mri-flat-v3:shared-t1-positive-rle,flags-active-gap-rice,k0-10-msb").hexdigest(),
}
STREAM_VERSION = 2
MASK_STREAM_VERSION = 3
MASK_THRESHOLD_RATIO = 0.0
ZERO_LAYER_PAYLOAD = b"\x00"


class MriFlatModel(MriV2Model):
    def __init__(self, variant, hidden=32, value_scale=VALUE_SCALE):
        super().__init__(BASE_VARIANT[variant], hidden, value_scale)
        self.flat_variant = variant
        if variant == "m3flat":
            self.scale_prior = nn.Sequential(
                nn.Conv2d(3, hidden, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(hidden, hidden, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(),
                nn.Conv2d(hidden, 1, 1),
            )
            nn.init.zeros_(self.scale_prior[-1].weight)
            nn.init.zeros_(self.scale_prior[-1].bias)

    def flat_outputs(self, features, mask, positions):
        rows, cols = torch.as_tensor(positions.copy(), device=features.device).T
        mean = self(features[:, :3], mask)[0][0, 0, rows, cols]
        log_scale = None
        if self.flat_variant == "m3flat":
            prior = self.scale_prior(features[:, 1:4])
            prior = F.interpolate(prior, size=features.shape[-2:], mode="bilinear", align_corners=False)
            log_scale = prior[0, 0, rows, cols]
        return mean, log_scale


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    source_variant = checkpoint["variant"]
    variant = "m1flat" if source_variant == "m1v2" else source_variant
    if variant not in BASE_VARIANT:
        raise ValueError("the reusable v2 checkpoint must be M1_v2")
    config = checkpoint.get("config", {})
    model = MriFlatModel(variant, int(config.get("hidden", 32)), float(config.get("value_scale", VALUE_SCALE)))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint


def quantized_mean(mean):
    return torch.floor(mean.double() + 0.5).to(torch.int64)


def rice_log2_scale(base_scale, log_scale=None):
    log2_scale = torch.log2(torch.clamp(base_scale, min=0.5))
    if log_scale is not None:
        log2_scale = log2_scale + log_scale / math.log(2.0)
    return torch.clamp(log2_scale, min=0.0, max=MAX_K)


def rice_parameters(log2_scale):
    return torch.round(log2_scale).to(torch.int64)


def phase_context(work, positions, stage, previous):
    values, valid = neighbors(work, positions, stage)
    prior_values, prior_valid = neighbors(previous, positions, stage) if previous is not None else (None, None)
    candidates = is_flat_3d(values, valid, prior_values, prior_valid)
    prediction = med_prediction(*med_neighbors(work, positions, stage))
    return candidates, prediction, values, valid


def encode_flags(mask):
    """Send the number of flat positions before each active position."""
    active_indices = np.flatnonzero(~mask).astype(np.int64)
    if not len(active_indices):
        return FLAG_HEADER.pack(0, 0, 0)
    gaps = np.diff(active_indices, prepend=-1) - 1
    # Use one k per phase, minimizing the exact Rice length before byte padding.
    k = min(range(MAX_K + 1), key=lambda k: int((gaps >> k).sum()) + len(gaps) * (k + 1))
    encoded = rice_encode_unsigned(gaps, np.full(len(gaps), k, dtype=np.uint8))
    return FLAG_HEADER.pack(len(gaps), len(encoded), k) + encoded


def decode_flags(payload, count):
    if len(payload) < FLAG_HEADER.size:
        raise BitstreamError("truncated delta Rice flags header")
    active_count, length, k = FLAG_HEADER.unpack_from(payload)
    end = FLAG_HEADER.size + length
    if active_count > count or end > len(payload) or k > MAX_K:
        raise BitstreamError("invalid delta Rice flags header")
    if not active_count and (length or k):
        raise BitstreamError("noncanonical empty delta Rice flags")
    if active_count * (1 + k) > 8 * length:
        raise BitstreamError("truncated delta Rice flags")
    try:
        gaps = rice_decode_unsigned(
            payload[FLAG_HEADER.size:end], np.full(active_count, k, dtype=np.uint8), active_count,
        )
    except ValueError as exc:
        raise BitstreamError(f"invalid delta Rice flags: {exc}") from exc
    mask = np.ones(count, dtype=bool)
    if active_count:
        active_indices = np.cumsum(gaps.astype(np.int64) + 1) - 1
        if active_indices[-1] >= count:
            raise BitstreamError("delta Rice flag index outside refinement phase")
        mask[active_indices] = False
    return mask, payload[end:]


def _decode_raw_flags(payload, count):
    end = COUNT.size + (count + 7) // 8
    if len(payload) < end or COUNT.unpack_from(payload)[0] != count:
        raise BitstreamError("invalid flat flag count")
    packed = np.frombuffer(payload[COUNT.size:end], dtype=np.uint8)
    pad = -count % 8
    if pad and int(packed[-1]) & ((1 << pad) - 1):
        raise BitstreamError("nonzero flat flag padding")
    flags = np.unpackbits(packed, count=count, bitorder="big").astype(bool)
    return flags, payload[end:]


def _encode_exceptions(candidates, residual):
    exceptions = np.flatnonzero(candidates & (residual != 0)).astype("<u4")
    return exceptions, COUNT.pack(len(exceptions)) + exceptions.tobytes()


def _decode_exceptions(payload, candidates):
    if len(payload) < COUNT.size:
        raise BitstreamError("truncated flat exception count")
    count = COUNT.unpack_from(payload)[0]
    end = COUNT.size + 4 * count
    if count > len(candidates) or len(payload) < end:
        raise BitstreamError("invalid flat exception count")
    exceptions = np.frombuffer(payload[COUNT.size:end], dtype="<u4")
    if count and (np.any(exceptions[1:] <= exceptions[:-1]) or exceptions[-1] >= len(candidates)):
        raise BitstreamError("invalid flat exception index")
    if not candidates[exceptions].all():
        raise BitstreamError("flat exception index outside causal candidates")
    return exceptions, payload[end:]


def _active(candidates, exceptions):
    active = ~candidates
    active[exceptions] = True
    return active


def phase_features(work, stage, refs, previous, value_scale):
    mask = causal_mask(work.shape, stage).cpu().numpy().astype(bool, copy=False)
    features = _feature_map(work, refs, previous, value_scale, mask)
    return features, mask


@torch.inference_mode()
def _active_parameters(model, work, positions, stage, refs, previous, base_scale):
    if not len(positions):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    features, mask = phase_features(work, stage, refs, previous, model.value_scale)
    mean, log_scale = model.flat_outputs(torch.from_numpy(features[None]), torch.from_numpy(mask), positions)
    k = rice_parameters(rice_log2_scale(torch.from_numpy(base_scale), log_scale))
    return quantized_mean(mean).numpy(), k.numpy()


@lru_cache(maxsize=32)
def _layout(shape, levels):
    shapes = level_shapes(shape, levels)
    return shapes, tuple(_stages(shapes))


def _foreground_positions(positions, mask_levels, level):
    if mask_levels is None:
        return positions
    return positions[mask_levels[level][positions[:, 0], positions[:, 1]]]


def _encode_slice(image, refs, previous, levels, offset, model, layer_mask=None):
    _, layout = _layout(image.shape, levels)
    pyramid = _fine_to_coarse(image, levels)
    mask_levels = _fine_to_coarse(layer_mask, levels) if layer_mask is not None else None
    ref_levels = tuple(_fine_to_coarse(ref, levels) for ref in refs)
    previous_levels = _fine_to_coarse(previous, levels) if previous is not None else [None] * levels
    codec, coarse = encode_image(pyramid[-1], offset)
    frames = [pack_frame(coarse)]
    stats = dict(coarse_bytes=len(frames[0]), flag_bytes=0, exception_bytes=0, rice_bytes=0, exceptions=0, phase_frames=0)
    for level, _, stage, positions in layout:
        positions = _foreground_positions(positions, mask_levels, level)
        if mask_levels is not None and not len(positions):
            continue
        # neighbors and the stage mask restrict reads to the known phases.
        work = pyramid[level]
        prior = previous_levels[level]
        candidates, prediction, values, valid = phase_context(work, positions, stage, prior)
        target = work[positions[:, 0], positions[:, 1]].astype(np.int64)
        residual = target - prediction
        exceptions, exception_payload = _encode_exceptions(candidates, residual)
        active = _active(candidates, exceptions)
        mean, k = _active_parameters(
            model, work, positions[active], stage, tuple(ref[level] for ref in ref_levels),
            prior, _base_scale(values[active], valid[active]),
        )
        rice_payload = rice_encode(residual[active] - mean, k)
        flags = encode_flags(candidates)
        frames.append(pack_frame(flags + exception_payload + rice_payload))
        stats["phase_frames"] += 1
        stats["flag_bytes"] += len(flags)
        stats["exception_bytes"] += len(exception_payload)
        stats["rice_bytes"] += len(rice_payload)
        stats["exceptions"] += len(exceptions)
    return codec, b"".join(frames), stats


def _references(volume_shape, references):
    if references is None or len(references) != 2:
        raise ValueError("MRI flat requires T1 and T2 references")
    arrays = tuple(np.asarray(ref) for ref in references)
    if any(ref.shape != tuple(volume_shape) or ref.dtype.kind not in "iu" for ref in arrays):
        raise ValueError("MRI references must be integer arrays matching the target")
    return arrays


def _model_id(model, version):
    return f"P2-MRI-{model.flat_variant}-rice-v{version}"


def encode(volume, bits_stored, model_path, *, sequence_id="FLAIR", references=None,
           geometry=None, group=8, levels=3, use_mask=True):
    start = perf_counter()
    volume = np.asarray(volume)
    if volume.ndim != 3 or not volume.size or volume.dtype.kind not in "iu" or volume.dtype.itemsize > 2:
        raise ValueError("expected a nonempty 3D MRI volume with 8- or 16-bit integer storage")
    if type(bits_stored) is not int or not 1 <= bits_stored <= 8 * volume.dtype.itemsize:
        raise ValueError("invalid MRI BitsStored")
    if type(group) is not int or group < 1 or type(levels) is not int or not 0 <= levels <= 32:
        raise ValueError("invalid MRI group or levels")
    _check_values(volume, volume.dtype, bits_stored)
    refs = _references(volume.shape, references)
    brain_mask = extract_brain_mask(refs[0], MASK_THRESHOLD_RATIO) if use_mask else None
    mask_payload = b""
    version = STREAM_VERSION
    if brain_mask is not None:
        background = ~brain_mask
        for label, array in (("T1", refs[0]), ("T2", refs[1]), (sequence_id, volume)):
            if np.any(array[background]):
                raise ValueError(f"nonzero {label} pixel outside the shared T1 brain mask")
        mask_payload = rle_encode_mask(brain_mask)
        version = MASK_STREAM_VERSION
    model, _ = load_checkpoint(model_path)
    offset = 1 << (bits_stored - 1) if volume.dtype.kind == "i" else 0
    meta = dict(
        shape=list(volume.shape), dtype=volume.dtype.str, bits_stored=bits_stored, signed_offset=offset,
        rescale_slope="1", rescale_intercept="0", group=group, levels=levels, sequence_id=sequence_id,
        variant=MODEL_TO_META[model.flat_variant], route_variant=model.flat_variant, model_id=_model_id(model, version),
        model_sha256=checkpoint_sha256(str(model_path)), scale_hash=RICE_PROFILES[version], value_scale=str(model.value_scale),
        reference_sha256=reference_sha256(refs),
        geometry=geometry or dict(shape=list(volume.shape[1:]), affine_sha256=""),
        anchor_codec_ids=[], coarse_codec_ids=[],
    )
    if brain_mask is not None:
        meta["brain_mask_sha256"] = hashlib.sha256(mask_payload).hexdigest()
        meta["brain_mask_bytes"] = len(mask_payload)
        meta["brain_mask_threshold_ratio"] = MASK_THRESHOLD_RATIO
    layers = []
    totals = dict(
        anchor_bytes=0, coarse_bytes=0, flag_bytes=0, exception_bytes=0, rice_bytes=0,
        exceptions=0, phase_frames=0, zero_layer_bytes=0, zero_layers=0, mask_bytes=len(mask_payload),
    )
    for index, image in enumerate(volume):
        layer_mask = brain_mask[index] if brain_mask is not None else None
        anchor = index % group == 0
        if layer_mask is not None and not layer_mask.any():
            codec, layer = ZERO_LAYER, pack_frame(ZERO_LAYER_PAYLOAD)
            totals["zero_layer_bytes"] += len(layer)
            totals["zero_layers"] += 1
        elif anchor:
            image = np.where(layer_mask, image, 0) if layer_mask is not None else image
            codec, payload = encode_image(image, offset)
            layer = pack_frame(payload)
            totals["anchor_bytes"] += len(layer)
        else:
            previous = volume[index - 1] if model.flat_variant == "m3flat" else None
            codec, layer, stats = _encode_slice(
                image, tuple(ref[index] for ref in refs), previous, levels, offset, model, layer_mask,
            )
            for key, value in stats.items():
                totals[key] += value
        meta["anchor_codec_ids" if anchor else "coarse_codec_ids"].append(codec)
        layers.append(layer)
    stream, header = pack_container(meta, layers, mask_payload=mask_payload)
    totals["phase_frame_bytes"] = totals["phase_frames"] * FRAME.size
    return stream, dict(
        variant=model.flat_variant, shape=meta["shape"], total_bytes=len(stream), header_bytes=header,
        bpv=8 * len(stream) / volume.size, elapsed_seconds=perf_counter() - start,
        parameter_count=parameter_count(model), **totals,
    )


def _decode_slice(meta, stream, begin, end, index, model, refs, previous, flag_decoder, layer_mask):
    dtype = np.dtype(meta["dtype"])
    levels, group = meta["levels"], meta["group"]
    shapes, layout = _layout(tuple(meta["shape"][1:]), levels)
    coarse, cursor = read_frame(stream, begin, end)
    anchor = index % group == 0
    codec = (meta["anchor_codec_ids"][index // group] if anchor
             else meta["coarse_codec_ids"][index - index // group - 1])
    zero_layer = layer_mask is not None and not layer_mask.any()
    if zero_layer or codec == ZERO_LAYER:
        if not zero_layer or codec != ZERO_LAYER or coarse != ZERO_LAYER_PAYLOAD or cursor != end:
            raise BitstreamError("invalid all-background MRI layer")
        return np.zeros(shapes[0], dtype=dtype)

    mask_levels = _fine_to_coarse(layer_mask, levels) if layer_mask is not None else None
    restored = decode_image(
        codec, coarse, shapes[0 if anchor else -1], dtype, meta["signed_offset"], meta["bits_stored"],
    )
    if mask_levels is not None and np.any(restored[~mask_levels[0 if anchor else -1]]):
        raise BitstreamError("nonzero independently coded pixel outside the MRI brain mask")
    if anchor:
        if cursor != end:
            raise BitstreamError("unexpected bytes after MRI flat anchor")
        return restored

    ref_levels = tuple(_fine_to_coarse(ref, levels) for ref in refs)
    previous_levels = _fine_to_coarse(previous, levels) if previous is not None else [None] * levels
    for level, shape, stage, positions in layout:
        if stage == "A":
            work = np.zeros(shape, dtype=dtype)
            work[::2, ::2] = restored
        positions = _foreground_positions(positions, mask_levels, level)
        if mask_levels is not None and not len(positions):
            if stage == "B":
                restored = work
            continue
        payload, cursor = read_frame(stream, cursor, end)
        prior = previous_levels[level]
        candidates, prediction, values, valid = phase_context(work, positions, stage, prior)
        flags, payload = flag_decoder(payload, len(positions))
        if not np.array_equal(candidates, flags):
            raise BitstreamError(f"flat flag mismatch in slice {index}, level {level}, phase {stage}")
        exceptions, payload = _decode_exceptions(payload, candidates)
        active = _active(candidates, exceptions)
        mean, k = _active_parameters(
            model, work, positions[active], stage, tuple(ref[level] for ref in ref_levels),
            prior, _base_scale(values[active], valid[active]),
        )
        try:
            residual = rice_decode(payload, k, len(mean)).astype(np.int64) + mean
            if np.any(residual[candidates[active]] == 0):
                raise ValueError("flat exception has zero MED residual")
            prediction[active] += residual
            _check_values(prediction, dtype, meta["bits_stored"])
        except ValueError as exc:
            raise BitstreamError(f"invalid MRI flat slice {index}, level {level}, phase {stage}: {exc}") from exc
        work[positions[:, 0], positions[:, 1]] = prediction.astype(dtype)
        if stage == "B":
            restored = work
    if cursor != end:
        raise BitstreamError("unexpected bytes after MRI flat refinement")
    return restored


def _decode_brain_mask(meta, stream, offset, t1):
    length = meta["brain_mask_bytes"]
    payload = stream[offset - length:offset]
    if meta.get("brain_mask_threshold_ratio") != MASK_THRESHOLD_RATIO:
        raise BitstreamError("invalid shared T1 brain mask threshold")
    if hashlib.sha256(payload).hexdigest() != meta["brain_mask_sha256"]:
        raise BitstreamError("shared T1 brain mask checksum mismatch")
    try:
        mask = rle_decode_mask(payload, tuple(meta["shape"]))
    except ValueError as exc:
        raise BitstreamError(f"invalid shared T1 brain mask RLE: {exc}") from exc
    if not np.array_equal(mask, extract_brain_mask(t1, MASK_THRESHOLD_RATIO)):
        raise BitstreamError("brain mask mismatch with independently decoded T1")
    return mask


def decode(data, model_path, *, references=None):
    start = perf_counter()
    meta, offsets, stream = parse_container(data)
    if np.dtype(meta["dtype"]).itemsize > 2:
        raise BitstreamError("unsupported MRI flat storage width")
    model, _ = load_checkpoint(model_path)
    version = next((v for v in RICE_PROFILES if meta["model_id"] == _model_id(model, v)), None)
    if (version is None
            or meta.get("route_variant") != model.flat_variant
            or meta["variant"] != MODEL_TO_META[model.flat_variant]
            or meta["model_sha256"] != checkpoint_sha256(str(model_path))
            or meta["value_scale"] != str(model.value_scale)
            or meta["scale_hash"] != RICE_PROFILES[version]):
        raise BitstreamError("MRI flat stream profile or checkpoint mismatch")
    try:
        refs = _references(meta["shape"], references)
    except ValueError as exc:
        raise BitstreamError(str(exc)) from exc
    if reference_sha256(refs) != meta["reference_sha256"]:
        raise BitstreamError("MRI flat reference sequence hash mismatch")

    has_mask = version == MASK_STREAM_VERSION
    if has_mask != ("brain_mask_bytes" in meta):
        raise BitstreamError("shared brain mask does not match the MRI flat stream profile")
    brain_mask = _decode_brain_mask(meta, stream, offsets[0], refs[0]) if has_mask else None
    flag_decoder = _decode_raw_flags if version == 1 else decode_flags
    volume = np.empty(meta["shape"], dtype=np.dtype(meta["dtype"]))
    for index, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        previous = volume[index - 1] if index and model.flat_variant == "m3flat" else None
        volume[index] = _decode_slice(
            meta, stream, begin, end, index, model, tuple(ref[index] for ref in refs), previous, flag_decoder,
            brain_mask[index] if brain_mask is not None else None,
        )
    return volume, dict(
        variant=model.flat_variant, shape=meta["shape"], total_bytes=len(data), header_bytes=offsets[0],
        bpv=8 * len(data) / volume.size, elapsed_seconds=perf_counter() - start,
    )


__all__ = ["encode", "decode", "load_checkpoint", "pixel_sha256"]
