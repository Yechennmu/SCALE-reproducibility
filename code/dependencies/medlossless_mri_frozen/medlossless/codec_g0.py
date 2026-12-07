"""G0 lossless volume codec with independent CPU slice refinement."""

from functools import lru_cache
import hashlib
from time import perf_counter

import imagecodecs
import numpy as np
import zstandard

from .bitstream import (
    BitstreamError, FRAME, JPEG_LS, MODEL_ID, ZSTD, pack_container, pack_frame,
    parse_container, read_frame, validate_metadata,
)
from .entropy import GaussianRans
from .polyphase import level_shapes, neighbors, stage_positions
from .predictor import median_prediction, pairwise_variation, residuals


@lru_cache(maxsize=1)
def default_coder():
    """Load and cache the fixed scale table in the current process."""
    return GaussianRans.frozen_g0()


def canonical_pixels(array):
    """Serialize pixels in little-endian C order without changing their values."""
    return np.asarray(array, dtype=array.dtype.newbyteorder("<"), order="C").tobytes()


def pixel_sha256(array):
    """Return the SHA-256 digest of canonical pixel bytes."""
    return hashlib.sha256(canonical_pixels(array)).hexdigest()


def _bounds(dtype, bits):
    offset = 1 << (bits - 1) if dtype.kind == "i" else 0
    return -offset, (1 << bits) - 1 - offset


def _check_values(values, dtype, bits):
    minimum, maximum = _bounds(dtype, bits)
    if int(values.min()) < minimum or int(values.max()) > maximum:
        raise ValueError(f"pixel values outside BitsStored={bits} range [{minimum}, {maximum}]")


def encode_image(image, offset):
    """Return (codec ID, payload), using zstd if uint16 JPEG-LS is unavailable."""
    adjusted = image.astype(np.int64) + offset
    if int(adjusted.min()) >= 0 and int(adjusted.max()) <= 65535:
        try:
            result = imagecodecs.jpegls_encode(adjusted.astype(np.uint16), level=0)
            if result:
                return JPEG_LS, result
        except (ValueError, RuntimeError, OverflowError):
            pass
    return ZSTD, zstandard.ZstdCompressor().compress(canonical_pixels(image))


def decode_image(codec, payload, shape, dtype, offset, bits):
    """Restore and validate a standalone anchor or coarsest image."""
    try:
        if codec == JPEG_LS:
            restored = imagecodecs.jpegls_decode(bytes(payload))
            if restored.shape != shape or restored.dtype != np.dtype(np.uint16):
                raise ValueError("unexpected JPEG-LS shape or dtype")
            pixels = restored.astype(np.int64) - offset
        elif codec == ZSTD:
            encoded = bytes(payload)
            expected = shape[0] * shape[1] * dtype.itemsize
            if zstandard.frame_content_size(encoded) != expected:
                raise ValueError("invalid uncompressed zstd frame size")
            decoded = zstandard.ZstdDecompressor().decompress(
                encoded, max_output_size=expected, allow_extra_data=False
            )
            if len(decoded) != expected:
                raise ValueError("unexpected uncompressed zstd length")
            pixels = np.frombuffer(decoded, dtype=dtype.newbyteorder("<")).reshape(shape)
        else:
            raise ValueError(f"unknown image codec ID {codec}")
        _check_values(pixels, dtype, bits)
        return pixels.astype(dtype, copy=False)
    except (ValueError, RuntimeError, zstandard.ZstdError) as exc:
        raise BitstreamError(f"invalid image segment: {exc}") from exc


def _context(image, positions, stage, scale_factor, coder):
    values, valid = neighbors(image, positions, stage)
    prediction = median_prediction(values, valid)
    magnitude, pairs = pairwise_variation(values, valid)
    scales = np.maximum(0.5, scale_factor * np.divide(magnitude, pairs))
    return prediction, coder.build_indexes(scales)


def _stages(shapes):
    for level, shape in reversed(list(enumerate(shapes[:-1]))):
        for stage, positions in zip(("A", "B"), stage_positions(shape)):
            yield level, shape, stage, positions


def _encode_slice(image, shapes, offset, scale_factor, coder):
    fine_to_coarse = [image]
    for _ in shapes[:-1]:
        fine_to_coarse.append(fine_to_coarse[-1][::2, ::2])
    codec, coarsest = encode_image(fine_to_coarse[-1], offset)
    frames = [pack_frame(coarsest)]
    coarse_bytes = len(frames[0])
    bypass = 0
    for level, _, stage, positions in _stages(shapes):
        known = fine_to_coarse[level]
        prediction, indexes = _context(known, positions, stage, scale_factor, coder)
        symbols = residuals(known[positions[:, 0], positions[:, 1]], prediction)
        frames.append(pack_frame(coder.encode(symbols, indexes)))
        bypass += coder.bypass_bits(symbols, indexes)
    return codec, b"".join(frames), coarse_bytes, bypass


def _metadata(volume, bits, group, levels, slope, intercept, scale_factor, coder):
    return {
        "shape": list(volume.shape), "dtype": volume.dtype.str, "bits_stored": bits,
        "signed_offset": 1 << (bits - 1) if volume.dtype.kind == "i" else 0,
        "rescale_slope": str(slope), "rescale_intercept": str(intercept),
        "group": group, "levels": levels, "mode": 0, "scale_factor": str(scale_factor),
        "model_hash": MODEL_ID, "scale_hash": coder.fingerprint,
        "anchor_codec_ids": [], "coarse_codec_ids": [],
    }


def _report(size, shape, header, anchors, coarse, rans, bypass, operation, elapsed):
    return {
        "bpv": 8 * size / (shape[0] * shape[1] * shape[2]), "total_bytes": size,
        "header_bytes": header, "anchor_bytes": anchors, "coarsest_bytes": coarse,
        "rans_bytes_including_bypass": rans, "bypass_bits": bypass,
        "bypass_bytes_equivalent": bypass / 8, f"{operation}_seconds": elapsed,
    }


def encode(volume, bits_stored=16, *, group=8, levels=3, slope="1", intercept="0",
           scale_factor="1.0", ct_geometry=None):
    """Encode an integer Z×H×W volume and return (bytes, JSON-ready statistics)."""
    start = perf_counter()
    volume = np.asarray(volume)
    if volume.ndim != 3 or not volume.size or volume.dtype.kind not in "iu" or volume.dtype.itemsize not in (1, 2, 4):
        raise ValueError("expected a nonempty 3D volume with 8-, 16- or 32-bit integer dtype")
    if type(bits_stored) is not int or not 1 <= bits_stored <= 8 * volume.dtype.itemsize:
        raise ValueError("invalid BitsStored for the input dtype")
    if type(group) is not int or group < 1 or type(levels) is not int or not 0 <= levels <= 32:
        raise ValueError("invalid group size or level count")
    _check_values(volume, volume.dtype, bits_stored)
    coder = default_coder()
    meta = _metadata(volume, bits_stored, group, levels, slope, intercept, scale_factor, coder)
    if ct_geometry is not None:
        meta["ct_geometry"] = ct_geometry
    scale_factor = float(meta["scale_factor"])
    if not 0 < scale_factor <= 1e6:
        raise ValueError("invalid scale factor")
    shapes = level_shapes(volume.shape[1:], levels)
    layers = []
    anchors = coarse = rans = bypass = 0
    for index, image in enumerate(volume):
        if index % group == 0:
            codec, payload = encode_image(image, meta["signed_offset"])
            layer = pack_frame(payload)
            meta["anchor_codec_ids"].append(codec)
            anchors += len(layer)
        else:
            codec, layer, coarse_bytes, bypass_bits = _encode_slice(
                image, shapes, meta["signed_offset"], scale_factor, coder
            )
            meta["coarse_codec_ids"].append(codec)
            coarse += coarse_bytes
            rans += len(layer) - coarse_bytes
            bypass += bypass_bits
        layers.append(layer)
    validate_metadata(meta)
    stream, header = pack_container(meta, layers)
    return stream, _report(len(stream), volume.shape, header, anchors, coarse, rans,
                           bypass, "encode", perf_counter() - start)


def _decode_slice(meta, stream, start, limit, index, coder):
    group, levels, bits = (meta[key] for key in ("group", "levels", "bits_stored"))
    dtype, offset = np.dtype(meta["dtype"]), meta["signed_offset"]
    shapes = level_shapes(meta["shape"][1:], levels)
    is_anchor = index % group == 0
    expected = 1 if is_anchor else 1 + 2 * levels
    frames = []
    cursor = start
    for _ in range(expected):
        payload, cursor = read_frame(stream, cursor, limit)
        frames.append(payload)
    if cursor != limit:
        raise BitstreamError("unexpected bytes after the final layer frame")
    coarse_bytes = FRAME.size + len(frames[0])
    if is_anchor:
        codec = meta["anchor_codec_ids"][index // group]
        array = decode_image(codec, frames[0], shapes[0], dtype, offset, bits)
        return array, coarse_bytes, 0, 0, 0
    codec = meta["coarse_codec_ids"][index - index // group - 1]
    array = decode_image(codec, frames[0], shapes[-1], dtype, offset, bits)
    bypass = 0
    scale_factor = float(meta["scale_factor"])
    for (_, shape, stage, positions), payload in zip(_stages(shapes), frames[1:]):
        if stage == "A":
            refined = np.empty(shape, dtype=dtype)
            refined[::2, ::2] = array
            array = refined
        prediction, indexes = _context(array, positions, stage, scale_factor, coder)
        try:
            symbols = coder.decode(payload, indexes)
            pixels = prediction + symbols.astype(np.int64)
            if pixels.size:
                _check_values(pixels, dtype, bits)
        except (ValueError, RuntimeError) as exc:
            raise BitstreamError(f"invalid layer {index} phase {stage}: {exc}") from exc
        array[positions[:, 0], positions[:, 1]] = pixels.astype(dtype)
        bypass += coder.bypass_bits(symbols, indexes)
    return array, 0, coarse_bytes, limit - start - coarse_bytes, bypass


def _read_header(data):
    meta, offsets, stream = parse_container(data)
    coder = default_coder()
    if meta["scale_hash"] != coder.fingerprint:
        raise BitstreamError("scale table fingerprint mismatch")
    return meta, offsets, stream, coder


def decode_slice(data, index):
    """Restore one zero-based layer using only its indexed byte range."""
    meta, offsets, stream, coder = _read_header(data)
    if not 0 <= index < meta["shape"][0]:
        raise IndexError("layer index outside volume")
    return _decode_slice(meta, stream, offsets[index], offsets[index + 1], index, coder)[0]


def decode(data):
    """Decode the whole volume and return (array, JSON-ready statistics)."""
    start = perf_counter()
    meta, offsets, stream, coder = _read_header(data)
    anchors = coarse = rans = bypass = 0
    volume = np.empty(meta["shape"], dtype=meta["dtype"])
    for index, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        image, anchor_bytes, coarse_bytes, rans_bytes, bypass_bits = _decode_slice(
            meta, stream, begin, end, index, coder
        )
        volume[index] = image
        anchors += anchor_bytes
        coarse += coarse_bytes
        rans += rans_bytes
        bypass += bypass_bits
    return volume, _report(len(stream), volume.shape, offsets[0], anchors, coarse, rans,
                           bypass, "decode", perf_counter() - start)
