"""MRI Flat-Final coding with causal flat decisions, sparse exceptions and MED prediction."""

import hashlib
import math
from time import perf_counter

import numpy as np
import torch

from .bitstream_mri import (
    FRAME, T1_SELF_MASK_MODEL, T2_MASK_ONLY_MODEL, T2_MODELS, T2_REFERENCE_MODEL, ZERO_LAYER, BitstreamError,
    pack_container, pack_frame, parse_container, read_frame,
)
from .brain_mask import extract_and_smooth_brain_mask, rle_decode_mask, rle_encode_mask
from .codec_g0 import decode_image, encode_image
from .codec_mri import _check_values, _fine_to_coarse, checkpoint_sha256, pixel_sha256, reference_sha256
from .codec_mri_flat import (
    COUNT, MODEL_TO_META, ZERO_LAYER_PAYLOAD, _active_parameters, _decode_exceptions,
    _encode_exceptions, _foreground_positions, _layout, _references, load_checkpoint, phase_context,
    phase_features, quantized_mean,
)
from .codec_mri_v2 import _base_scale
from .flatfinal_rans import residual_rans
from .learned_model_mri_v2 import parameter_count
from .no_anchor_rice import profile_rice_k
from .local_contrast import contrast_radius, local_contrast_predict
from .polyphase import med_neighbors, neighbors
from .predictor import med_prediction
from .rice_codec import MAX_K, adaptive_k_from_t1, rice_decode, rice_encode


CLOSING_RADIUS = 3
MASK_THRESHOLD_RATIO = 0.0
LEGACY_STREAM_PROFILE = hashlib.sha256(b"mri-flatfinal-v1:zero-flags,closing-3,med-exceptions,local-ridge").hexdigest()
STREAM_PROFILE = hashlib.sha256(b"mri-flatfinal-v2:zero-flags,closing-3,med").hexdigest()
T1_RICE_C = 1.9
T1_RICE_STREAM_PROFILE = hashlib.sha256(
    b"mri-flatfinal-v3:zero-flags,closing-3,med,t1-mad-r1-c1.9-k0-8"
).hexdigest()
FLAIR_RICE_C = 0.8
FLAIR_RICE_STREAM_PROFILE = hashlib.sha256(
    b"mri-flatfinal-v4:zero-flags,closing-3,med,flair-rice-c0.8"
).hexdigest()
NO_ANCHOR_VERSION = 9
FROZEN_M2_LEVELS = 4
FROZEN_M2_BITS_STORED = 16
FROZEN_M2_CLOSING_RADIUS = 0
FROZEN_M2_CHECKPOINT_SHA256 = "7be4ba10894071488a6be3af727fddc32deae46c79045330d6944c48e3d2dfa8"
SHARED_MASK_FLAIR_CHECKPOINT_SHA256 = "efbf543150f6163ab6775611d321a9cbbe46ab8b14f987d6f12ad79bb5bdb3b2"
NO_ANCHOR_PROFILE = "08d0f1ff83d1928ccaebbbe3c451147e82d3dbbda8fb64ed973feced5360b2e6"
ENTROPY_VERSIONS = {"rice": 2, "scaled-rice": 4, "ggd-rans": 5, "no-anchor-rice": NO_ANCHOR_VERSION}
EXCEPTION_DTYPE = np.dtype("<i4")
MODALITY_PROFILES = {
    name: hashlib.sha256((name + ":" + NO_ANCHOR_PROFILE).encode()).hexdigest()
    for name in (*T2_MODELS, T1_SELF_MASK_MODEL)
}


def _model_id(model, version=2):
    return f"P2-MRI-{model.flat_variant}-final-v{version}"


def _uniform_rice_profile(profile, *, med_only=False, rice_profile=None):
    suffix = ":uniform-rice-med-v1" if med_only else ":uniform-rice-v1"
    if rice_profile is not None:
        suffix += f":tuned-v1:{tuple(rice_profile)}"
    return hashlib.sha256((profile + suffix).encode("ascii")).hexdigest()


def _check_rice_profile(profile, levels):
    if profile is None:
        return None
    if isinstance(profile, dict):
        if set(profile) != {"phases"} or len(profile["phases"]) != levels:
            raise ValueError("tuned Rice table must cover each pyramid level")
        result = []
        for phases in profile["phases"]:
            if len(phases) != 2:
                raise ValueError("tuned Rice table requires stages A and B at each level")
            result.append(tuple(_check_rice_parameters(params) for params in phases))
        return tuple(result)
    return _check_rice_parameters(profile)


def _check_rice_parameters(profile):
    weight, factor, k_min, k_max = profile
    if (not 0 <= weight <= 1 or not math.isfinite(factor) or factor <= 0
            or type(k_min) is not int or type(k_max) is not int or not 0 <= k_min <= k_max <= MAX_K):
        raise ValueError("invalid tuned Rice profile")
    return float(weight), float(factor), k_min, k_max


def _phase_prediction_context(work, positions, stage, prior, uniform_rice, model):
    if model is None:
        return None, med_prediction(*med_neighbors(work, positions, stage)), None, None
    if uniform_rice:
        values, valid = neighbors(work, positions, stage)
        med = med_prediction(*med_neighbors(work, positions, stage))
        return None, med, values, valid
    return phase_context(work, positions, stage, prior)


def _empty_reference(shape, dtype):
    return np.broadcast_to(np.array(0, dtype=dtype), shape)


def _t1_references(shape, dtype, references):
    if references is not None:
        raise ValueError("T1 Flat-Final does not accept external references")
    zeros = _empty_reference(shape, dtype)
    return zeros, zeros


def _t2_references(shape, references, predict_from_t1):
    if references is None or len(references) != 1:
        raise ValueError("T2 Flat-Final requires one decoded T1 reference")
    t1 = np.asarray(references[0])
    if t1.shape != tuple(shape) or t1.dtype.kind not in "iu":
        raise ValueError("T1 must be an integer array matching T2")
    # The M2 network keeps two slots; absent reference channels are fixed to zero.
    zeros = _empty_reference(t1.shape, t1.dtype)
    return t1, (t1 if predict_from_t1 else zeros, zeros)


def _active_prediction(work, positions, stage, refs, previous, model, values, valid, prediction):
    mean, k = _active_parameters(model, work, positions, stage, refs, previous, _base_scale(values, valid))
    return prediction + mean, k


@torch.inference_mode()
def _uniform_prediction(work, positions, stage, refs, previous, model, med):
    features, mask = phase_features(work, stage, refs, previous, model.value_scale)
    mean, _ = model.flat_outputs(torch.from_numpy(features[None]), torch.from_numpy(mask), positions)
    return med + quantized_mean(mean).numpy()


def _t1_rice_parameters(t1_volume, z, positions, level):
    rows, cols = (positions * (1 << level)).T
    return adaptive_k_from_t1(t1_volume, z, rows, cols, C=T1_RICE_C)


def scaled_rice_k(scales, factor=FLAIR_RICE_C):
    log_scale = np.log2(scales.astype(np.float64) * factor)
    return np.rint(np.clip(log_scale, 0, MAX_K)).astype(np.int64)


def _entropy_indexes(version, k, values, valid):
    if version in (4, 5):
        scale = _base_scale(values, valid)
        return scaled_rice_k(scale) if version == 4 else residual_rans(0.7).build_indexes(scale)
    return k


def _encode_slice(image, refs, previous, levels, offset, model, layer_mask, *, version=2,
                  entropy_previous=None, uniform_rice=False, rice_profile=None, rice_indexer=profile_rice_k,
                  coarse_encoder=encode_image, entropy_encoder=None, prediction_cache=None):
    _, stages = _layout(image.shape, levels)
    pyramid = _fine_to_coarse(image, levels)
    masks = _fine_to_coarse(layer_mask, levels)
    ref_levels = tuple(_fine_to_coarse(ref, levels) for ref in refs)
    prior_levels = _fine_to_coarse(previous, levels) if previous is not None else [None] * levels
    codec, coarse = coarse_encoder(pyramid[-1], offset)
    frames = [pack_frame(coarse)]
    rans = residual_rans(0.7) if version == 5 else None
    counts = dict(rans_bytes=0, coarse_bytes=len(frames[0]), flag_bytes=0, exception_bytes=0, rice_bytes=0, exceptions=0, phase_frames=0)
    restored = pyramid[-1]
    for level, shape, stage, positions in stages:
        if stage == "A":
            work = np.zeros(shape, dtype=image.dtype)
            work[::2, ::2] = restored
        positions = _foreground_positions(positions, masks, level)
        if len(positions):
            prior = prior_levels[level]
            if uniform_rice and version == NO_ANCHOR_VERSION:
                med = None
            else:
                flat, med, values, valid = _phase_prediction_context(work, positions, stage, prior, uniform_rice, model)
            active = slice(None) if uniform_rice else ~flat
            rows, cols = positions.T
            target = pyramid[level][rows, cols].astype(np.int64)
            exception_payload = b""
            if not uniform_rice:
                residual = target - med
                exceptions, indices = _encode_exceptions(flat, residual)
                exception_payload = indices + residual[exceptions].astype(EXCEPTION_DTYPE).tobytes()
                counts["exceptions"] += len(exceptions)
            if uniform_rice and version == NO_ANCHOR_VERSION:
                key = (level, stage)
                predict = prediction_cache.get(key) if prediction_cache is not None else None
                if predict is None:
                    med = med_prediction(*med_neighbors(work, positions, stage))
                    predict = (med if model is None else _uniform_prediction(
                        work, positions, stage, tuple(ref[level] for ref in ref_levels), prior, model, med))
                    if prediction_cache is not None:
                        prediction_cache[key] = predict
            elif model is None:
                predict = med
            else:
                predict, k = _active_prediction(
                    work, positions[active], stage, tuple(ref[level] for ref in ref_levels),
                    prior, model, values[active], valid[active], med[active],
                )
            if version == NO_ANCHOR_VERSION:
                indexes = rice_indexer(work, entropy_previous, positions[active], stage, level, rice_profile)
            else:
                indexes = _entropy_indexes(version, k, values[active], valid[active])
            symbols = target[active] - predict
            if entropy_encoder is not None:
                payload = entropy_encoder(symbols, indexes, level, stage)
            else:
                payload = rans.encode(symbols, indexes) if rans else rice_encode(symbols, indexes)
            frames.append(pack_frame(COUNT.pack(len(indexes)) + exception_payload + payload))
            counts["phase_frames"] += 1
            counts["exception_bytes"] += len(exception_payload)
            counts["rans_bytes" if rans else "rice_bytes"] += len(payload)
            work[rows, cols] = target
        if stage == "B":
            restored = work
    return codec, b"".join(frames), counts


def _check_external_mask(mask, shape):
    if not isinstance(mask, np.ndarray) or mask.shape != tuple(shape) or mask.dtype != np.bool_:
        raise ValueError("external mask must be a boolean array matching the volume")
    return hashlib.sha256(rle_encode_mask(mask)).hexdigest()


def encode(volume, bits_stored, model_path, *, sequence_id="FLAIR", references=None,
           geometry=None, group=8, levels=3, entropy="rice", t2_predict_from_t1=True,
           shared_mask=None, uniform_rice=False, med_only=False, rice_profile=None):
    """Use no references for T1, (T1,) for T2 or (T1, T2) for FLAIR in anchor-free mode."""
    start = perf_counter()
    volume = np.asarray(volume)
    if volume.ndim != 3 or not volume.size or volume.dtype.kind not in "iu" or volume.dtype.itemsize > 2:
        raise ValueError("expected a nonempty 3D MRI volume with 8- or 16-bit integer storage")
    if type(bits_stored) is not int or not 1 <= bits_stored <= 8 * volume.dtype.itemsize:
        raise ValueError("invalid MRI BitsStored")
    if type(group) is not int or group < 0 or type(levels) is not int or not 0 <= levels <= 32:
        raise ValueError("invalid MRI group or levels")
    _check_values(volume, volume.dtype, bits_stored)
    if entropy not in ENTROPY_VERSIONS:
        raise ValueError(f"unsupported Flat-Final entropy mode: {entropy}")
    version = ENTROPY_VERSIONS[entropy]
    if (group == 0) != (version == NO_ANCHOR_VERSION):
        raise ValueError("anchor-free profile requires group=0")
    anchor_free = version == NO_ANCHOR_VERSION
    rice_profile = _check_rice_profile(rice_profile, levels)
    if uniform_rice and (not anchor_free or (shared_mask is None and sequence_id != "T1")):
        raise ValueError("uniform Rice requires anchor-free encoding with a stored or shared mask")
    if med_only and (not uniform_rice or shared_mask is None or references is not None):
        raise ValueError("MED-only requires uniform Rice, a shared mask and no intensity references")
    if rice_profile is not None and (not uniform_rice or med_only or not 1 <= levels <= 8):
        raise ValueError("tuned Rice requires learned uniform refinement and 1–8 levels")
    flair_checkpoint = (
        SHARED_MASK_FLAIR_CHECKPOINT_SHA256 if shared_mask is not None else FROZEN_M2_CHECKPOINT_SHA256
    )
    self_mask = anchor_free and sequence_id == "T1"
    t2_profile = anchor_free and sequence_id == "T2"
    checkpoint_hash = checkpoint_sha256(str(model_path))
    frozen_levels = levels if rice_profile is not None else FROZEN_M2_LEVELS
    if (self_mask or t2_profile) and (levels != frozen_levels or bits_stored != FROZEN_M2_BITS_STORED):
        raise ValueError(f"{sequence_id} Flat-Final requires levels=4 and 16 stored bits")
    if med_only:
        if levels != FROZEN_M2_LEVELS or bits_stored != FROZEN_M2_BITS_STORED:
            raise ValueError("MED-only requires levels=4 and 16 stored bits")
        if sequence_id == "FLAIR" and checkpoint_hash != flair_checkpoint:
            raise ValueError("MED-only FLAIR requires the frozen shared-mask checkpoint")
        refs, external_refs, labelled_arrays = (), None, ()
    elif self_mask:
        refs = _t1_references(volume.shape, volume.dtype, references)
        t1, external_refs, labelled_arrays = volume, None, ()
    elif t2_profile:
        t1, refs = _t2_references(volume.shape, references, t2_predict_from_t1)
        external_refs = (t1,)
        labelled_arrays = (("T1", t1), ("T2", volume))
    else:
        refs = _references(volume.shape, references)
        t1 = refs[0]
        external_refs = refs
        labelled_arrays = (("T1", refs[0]), ("T2", refs[1]), (sequence_id, volume))
        if anchor_free and (levels != frozen_levels or bits_stored != FROZEN_M2_BITS_STORED
                            or sequence_id != "FLAIR"
                            or (rice_profile is None and checkpoint_hash != flair_checkpoint)):
            raise ValueError("frozen M2 requires FLAIR, levels=4, 16 stored bits and its pinned checkpoint")
    radius = FROZEN_M2_CLOSING_RADIUS if anchor_free else CLOSING_RADIUS
    # T1 sends its own support. Include signed nonzero samples for exact recovery.
    if shared_mask is None:
        brain_mask = volume != 0 if self_mask else extract_and_smooth_brain_mask(
            t1, threshold_ratio=MASK_THRESHOLD_RATIO, closing_radius=radius,
        )
        shared_digest = None
    else:
        if not anchor_free:
            raise ValueError("external masks require the anchor-free profile")
        shared_digest = _check_external_mask(shared_mask, volume.shape)
        if np.any(volume[~shared_mask]):
            raise ValueError(f"nonzero {sequence_id} pixel outside the external mask")
        brain_mask = shared_mask
    background = ~brain_mask
    for label, array in labelled_arrays:
        if np.any(array[background]):
            raise ValueError(f"nonzero {label} pixel outside the coding brain mask")
    mask_payload = b"" if shared_digest else rle_encode_mask(brain_mask)
    model, _ = load_checkpoint(model_path)
    if version != 2 and model.flat_variant != "m2flat":
        raise ValueError("experimental entropy modes require M2 Flat-Final")
    model_id = _model_id(model) if version == 2 else _model_id(model, version)
    profile = {2: STREAM_PROFILE, 4: FLAIR_RICE_STREAM_PROFILE, NO_ANCHOR_VERSION: NO_ANCHOR_PROFILE}.get(version)
    if self_mask:
        model_id = T1_SELF_MASK_MODEL
    elif t2_profile:
        model_id = T2_REFERENCE_MODEL if t2_predict_from_t1 else T2_MASK_ONLY_MODEL
    if model_id in MODALITY_PROFILES:
        profile = MODALITY_PROFILES[model_id]
    elif version == 5:
        profile = residual_rans(0.7).fingerprint
    if uniform_rice:
        profile = _uniform_rice_profile(profile, med_only=med_only, rice_profile=rice_profile)
    offset = 1 << (bits_stored - 1) if volume.dtype.kind == "i" else 0
    meta = dict(
        shape=list(volume.shape), dtype=volume.dtype.str, bits_stored=bits_stored, signed_offset=offset,
        rescale_slope="1", rescale_intercept="0", group=group, levels=levels, sequence_id=sequence_id,
        variant=MODEL_TO_META[model.flat_variant], route_variant=model.flat_variant, model_id=model_id,
        model_sha256=checkpoint_hash, scale_hash=profile, value_scale=str(model.value_scale),
        reference_sha256=reference_sha256(external_refs),
        geometry=geometry or dict(shape=list(volume.shape[1:]), affine_sha256=""),
        anchor_codec_ids=[], coarse_codec_ids=[],
    )
    if shared_digest:
        meta["external_mask_sha256"] = shared_digest
    else:
        meta["brain_mask_sha256"] = hashlib.sha256(mask_payload).hexdigest()
        meta["brain_mask_bytes"] = len(mask_payload)
        meta["brain_mask_threshold_ratio"] = MASK_THRESHOLD_RATIO
        meta["brain_mask_closing_radius"] = radius
    layers = []
    totals = dict(
        anchor_bytes=0, coarse_bytes=0, flag_bytes=0, exception_bytes=0, rice_bytes=0, rans_bytes=0,
        exceptions=0, phase_frames=0, zero_layer_bytes=0, zero_layers=0, mask_bytes=len(mask_payload),
    )
    for index, image in enumerate(volume):
        layer_mask = brain_mask[index]
        anchor = group > 0 and index % group == 0
        if not layer_mask.any():
            codec, layer = ZERO_LAYER, pack_frame(ZERO_LAYER_PAYLOAD)
            totals["zero_layer_bytes"] += len(layer)
            totals["zero_layers"] += 1
        elif anchor:
            image = np.where(layer_mask, image, 0)
            codec, payload = encode_image(image, offset)
            layer = pack_frame(payload)
            totals["anchor_bytes"] += len(layer)
        else:
            previous = volume[index - 1] if model.flat_variant == "m3flat" else None
            options = {"version": version} if version != 2 else {}
            if anchor_free and index:
                options["entropy_previous"] = volume[index - 1]
            if uniform_rice:
                options["uniform_rice"] = True
            if rice_profile is not None:
                options["rice_profile"] = rice_profile
            codec, layer, stats = _encode_slice(
                image, tuple(ref[index] for ref in refs), previous, levels, offset,
                None if med_only else model, layer_mask,
                **options,
            )
            for key, value in stats.items():
                totals[key] += value
        meta["anchor_codec_ids" if anchor else "coarse_codec_ids"].append(codec)
        layers.append(layer)
    stream, header = pack_container(meta, layers, mask_payload=mask_payload)
    totals["phase_frame_bytes"] = totals["phase_frames"] * (FRAME.size + COUNT.size)
    return stream, dict(
        variant=model.flat_variant, shape=meta["shape"], total_bytes=len(stream), header_bytes=header,
        bpv=8 * len(stream) / volume.size, elapsed_seconds=perf_counter() - start,
        parameter_count=0 if med_only else parameter_count(model), **totals,
    )


def _decode_slice(meta, stream, begin, end, index, model, refs, previous, layer_mask, *, version=2,
                  t1_volume=None, entropy_previous=None, uniform_rice=False, rice_profile=None,
                  rice_indexer=profile_rice_k, entropy_decoder=None):
    dtype = np.dtype(meta["dtype"])
    levels, group = meta["levels"], meta["group"]
    shapes, stages = _layout(tuple(meta["shape"][1:]), levels)
    frame, cursor = read_frame(stream, begin, end)
    anchor = group > 0 and index % group == 0
    prior_anchor_count = (index - 1) // group + 1 if group and index else 0
    codec = (meta["anchor_codec_ids"][prior_anchor_count] if anchor
             else meta["coarse_codec_ids"][index - prior_anchor_count])
    if codec == ZERO_LAYER or not layer_mask.any():
        if codec != ZERO_LAYER or layer_mask.any() or frame != ZERO_LAYER_PAYLOAD or cursor != end:
            raise BitstreamError("invalid all-background MRI layer")
        return np.zeros(shapes[0], dtype=dtype)
    rans = residual_rans(0.7) if version == 5 else None
    masks = _fine_to_coarse(layer_mask, levels)
    restored = decode_image(
        codec, frame, shapes[0 if anchor else -1], dtype, meta["signed_offset"], meta["bits_stored"],
    )
    if np.any(restored[~masks[0 if anchor else -1]]):
        raise BitstreamError("independent MRI frame contains a nonzero background pixel")
    if anchor:
        if cursor != end:
            raise BitstreamError("unexpected bytes after MRI anchor")
        return restored

    ref_levels = tuple(_fine_to_coarse(ref, levels) for ref in refs)
    prior_levels = _fine_to_coarse(previous, levels) if previous is not None else [None] * levels
    for level, shape, stage, positions in stages:
        if stage == "A":
            work = np.zeros(shape, dtype=dtype)
            work[::2, ::2] = restored
        positions = _foreground_positions(positions, masks, level)
        if len(positions):
            payload, cursor = read_frame(stream, cursor, end)
            prior = prior_levels[level]
            if uniform_rice and version == NO_ANCHOR_VERSION:
                med = med_prediction(*med_neighbors(work, positions, stage))
            else:
                flat, med, values, valid = _phase_prediction_context(work, positions, stage, prior, uniform_rice, model)
            active = slice(None) if uniform_rice else ~flat
            active_count = len(positions) if uniform_rice else np.count_nonzero(active)
            if len(payload) < COUNT.size or COUNT.unpack_from(payload)[0] != active_count:
                raise BitstreamError(f"active count mismatch at layer {index}, level {level}, phase {stage}")
            payload = payload[COUNT.size:]
            if not uniform_rice:
                exceptions, payload = _decode_exceptions(payload, flat)
                exception_size = len(exceptions) * EXCEPTION_DTYPE.itemsize
                if len(payload) < exception_size:
                    raise BitstreamError("truncated MRI flat exception residuals")
                corrections = np.frombuffer(payload[:exception_size], dtype=EXCEPTION_DTYPE)
                if np.any(corrections == 0):
                    raise BitstreamError("zero MRI flat exception residual")
                payload = payload[exception_size:]
            phase_refs = tuple(ref[level] for ref in ref_levels)
            base = med[active]
            if version == 1:
                base = local_contrast_predict(
                    work, positions[active], stage, *phase_refs, radius=contrast_radius(level),
                )
            if model is None:
                predict = base
            elif uniform_rice and version == NO_ANCHOR_VERSION:
                predict = _uniform_prediction(work, positions, stage, phase_refs, prior, model, base)
            else:
                predict, k = _active_prediction(
                    work, positions[active], stage, phase_refs, prior, model, values[active], valid[active], base,
                )
            if t1_volume is not None:
                k = _t1_rice_parameters(t1_volume, index, positions[active], level)
            if version == NO_ANCHOR_VERSION:
                indexes = rice_indexer(work, entropy_previous, positions[active], stage, level, rice_profile)
            else:
                indexes = _entropy_indexes(version, k, values[active], valid[active])
            try:
                if entropy_decoder is not None:
                    symbols = entropy_decoder(payload, indexes, level, stage)
                elif rans:
                    symbols = rans.decode(payload, indexes)
                else:
                    symbols = rice_decode(payload, indexes, len(indexes))
                if not uniform_rice:
                    med[exceptions] += corrections
                med[active] = predict + symbols
                _check_values(med, dtype, meta["bits_stored"])
            except ValueError as exc:
                raise BitstreamError(f"invalid MRI slice {index}, level {level}, phase {stage}: {exc}") from exc
            work[positions[:, 0], positions[:, 1]] = med.astype(dtype)
        if stage == "B":
            restored = work
    if cursor != end:
        raise BitstreamError("unexpected bytes after MRI refinement")
    return restored


def _decode_brain_mask(meta, stream, offset, t1, radius):
    length = meta.get("brain_mask_bytes")
    if length is None or meta.get("brain_mask_threshold_ratio") != MASK_THRESHOLD_RATIO or meta.get("brain_mask_closing_radius") != radius:
        raise BitstreamError("invalid closed brain mask metadata")
    payload = stream[offset - length:offset]
    if hashlib.sha256(payload).hexdigest() != meta["brain_mask_sha256"]:
        raise BitstreamError("closed brain mask checksum mismatch")
    try:
        mask = rle_decode_mask(payload, tuple(meta["shape"]))
    except ValueError as exc:
        raise BitstreamError(f"invalid closed brain mask: {exc}") from exc
    if t1 is not None and not np.array_equal(
        mask, extract_and_smooth_brain_mask(t1, threshold_ratio=MASK_THRESHOLD_RATIO, closing_radius=radius),
    ):
        raise BitstreamError("closed brain mask disagrees with independently decoded T1")
    return mask


def decode(data, model_path, *, references=None, shared_mask=None, rice_profile=None):
    start = perf_counter()
    meta, offsets, stream = parse_container(data)
    if np.dtype(meta["dtype"]).itemsize > 2:
        raise BitstreamError("unsupported MRI flat storage width")
    model, _ = load_checkpoint(model_path)
    profiles = {1: LEGACY_STREAM_PROFILE, 2: STREAM_PROFILE, 3: T1_RICE_STREAM_PROFILE, 4: FLAIR_RICE_STREAM_PROFILE}
    profiles[NO_ANCHOR_VERSION] = NO_ANCHOR_PROFILE
    versions = (*profiles, 5)
    self_mask = meta["model_id"] == T1_SELF_MASK_MODEL
    t2_profile = meta["model_id"] in T2_MODELS
    if self_mask or t2_profile:
        version, profile = NO_ANCHOR_VERSION, MODALITY_PROFILES[meta["model_id"]]
    else:
        version = next((item for item in versions if meta["model_id"] == _model_id(model, item)), None)
        profile = residual_rans(0.7).fingerprint if version == 5 else profiles.get(version)
    shared_anchor_free = version == NO_ANCHOR_VERSION and "external_mask_sha256" in meta
    rice_profile = _check_rice_profile(rice_profile, meta["levels"])
    med_only = shared_anchor_free and meta["scale_hash"] == _uniform_rice_profile(profile, med_only=True)
    uniform_rice = med_only or (
        (shared_anchor_free or self_mask)
        and meta["scale_hash"] == _uniform_rice_profile(profile, rice_profile=rice_profile)
    )
    if rice_profile is not None and (not uniform_rice or med_only or not 1 <= meta["levels"] <= 8):
        raise BitstreamError("tuned Rice profile does not match this stream")
    if uniform_rice:
        profile = _uniform_rice_profile(profile, med_only=med_only, rice_profile=rice_profile)
    if (version is None or (version >= 3 and model.flat_variant != "m2flat")
            or (meta["group"] == 0) != (version == NO_ANCHOR_VERSION)
            or meta.get("route_variant") != model.flat_variant
            or meta["variant"] != MODEL_TO_META[model.flat_variant]
            or meta["model_sha256"] != checkpoint_sha256(str(model_path))
            or meta["value_scale"] != str(model.value_scale)
            or meta["scale_hash"] != profile):
        raise BitstreamError("MRI flat stream profile or checkpoint mismatch")
    anchor_free = version == NO_ANCHOR_VERSION
    flair_checkpoint = (
        SHARED_MASK_FLAIR_CHECKPOINT_SHA256 if shared_mask is not None else FROZEN_M2_CHECKPOINT_SHA256
    )
    if anchor_free:
        if ((rice_profile is None and meta["levels"] != FROZEN_M2_LEVELS)
                or meta["bits_stored"] != FROZEN_M2_BITS_STORED):
            raise BitstreamError("stream parameters do not match the anchor-free profile")
        if not (self_mask or t2_profile) and (meta["sequence_id"] != "FLAIR"
                or (rice_profile is None and meta["model_sha256"] != flair_checkpoint)):
            raise BitstreamError("stream parameters do not match the frozen M2 profile")
    try:
        if med_only:
            if references is not None:
                raise ValueError("MED-only does not accept intensity references")
            refs, t1, external_refs = (), None, None
        elif self_mask:
            refs = _t1_references(meta["shape"], np.dtype(meta["dtype"]), references)
            t1 = external_refs = None
        elif t2_profile:
            t1, refs = _t2_references(meta["shape"], references, meta["model_id"] == T2_REFERENCE_MODEL)
            external_refs = (t1,)
        else:
            refs = _references(meta["shape"], references)
            t1, external_refs = refs[0], refs
    except ValueError as exc:
        raise BitstreamError(str(exc)) from exc
    if reference_sha256(external_refs) != meta["reference_sha256"]:
        raise BitstreamError("MRI flat reference sequence hash mismatch")

    radius = FROZEN_M2_CLOSING_RADIUS if anchor_free else CLOSING_RADIUS
    shared_digest = meta.get("external_mask_sha256")
    if shared_digest is None and shared_mask is None:
        brain_mask = _decode_brain_mask(meta, stream, offsets[0], t1, radius)
    elif shared_digest is not None and shared_mask is not None:
        if _check_external_mask(shared_mask, meta["shape"]) != shared_digest:
            raise BitstreamError("external brain mask checksum mismatch")
        brain_mask = shared_mask
    else:
        raise BitstreamError("external mask presence does not match stream metadata")
    volume = np.empty(meta["shape"], dtype=np.dtype(meta["dtype"]))
    for index, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        previous = volume[index - 1] if index and model.flat_variant == "m3flat" else None
        volume[index] = _decode_slice(
            meta, stream, begin, end, index, None if med_only else model,
            tuple(ref[index] for ref in refs), previous, brain_mask[index],
            version=version, t1_volume=refs[0] if version == 3 else None,
            entropy_previous=volume[index - 1] if index and version == NO_ANCHOR_VERSION else None,
            uniform_rice=uniform_rice,
            rice_profile=rice_profile,
        )
    if self_mask and shared_mask is None and not np.array_equal(brain_mask, volume != 0):
        raise BitstreamError("T1 mask disagrees with reconstructed nonzero support")
    return volume, dict(
        variant=model.flat_variant, shape=meta["shape"], total_bytes=len(data), header_bytes=offsets[0],
        bpv=8 * len(data) / volume.size, elapsed_seconds=perf_counter() - start,
    )
