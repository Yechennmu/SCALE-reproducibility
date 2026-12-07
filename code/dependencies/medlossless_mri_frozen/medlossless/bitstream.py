"""Version 1 little-endian, indexed and checksummed G0 container."""

import json
from decimal import Decimal, InvalidOperation
from struct import Struct
from zlib import crc32

import numpy as np


MAGIC = b"MEDLLG0\0"
VERSION = 1
PREFIX = Struct("<8sHII")
OFFSET = Struct("<Q")
FRAME = Struct("<QI")
MODEL_ID = "G0-fixed-gaussian-v1"
JPEG_LS, ZSTD = 1, 2


class BitstreamError(ValueError):
    """Invalid, unsupported or incomplete encoded data."""


def pack_frame(payload):
    """Pack a length, CRC-32 and the corresponding bytes."""
    return FRAME.pack(len(payload), crc32(payload)) + payload


def read_frame(stream, offset, limit):
    """Read one bounded frame and verify it before passing it to a native decoder."""
    if not 0 <= offset <= limit <= len(stream) or limit - offset < FRAME.size:
        raise BitstreamError("truncated frame header")
    length, checksum = FRAME.unpack_from(stream, offset)
    start = offset + FRAME.size
    if length > limit - start:
        raise BitstreamError("frame length exceeds its bounds (truncated or invalid)")
    end = start + length
    payload = stream[start:end]
    if crc32(payload) != checksum:
        raise BitstreamError("frame checksum mismatch")
    return payload, end


def _decimal(value):
    if type(value) is not str or not Decimal(value).is_finite():
        raise ValueError("expected a finite decimal string")
    return Decimal(value)


def _validate_ct_geometry(geometry, depth):
    if geometry["photometric_interpretation"] != "MONOCHROME2":
        raise ValueError("invalid CT photometric interpretation")
    slices = geometry["slices"]
    if type(slices) is not list or len(slices) != depth:
        raise ValueError("CT geometry slice count does not match volume")
    for layer in slices:
        for field, size in (("image_position_patient", 3), ("image_orientation_patient", 6), ("pixel_spacing", 2)):
            values = layer[field]
            if type(values) is not list or len(values) != size:
                raise ValueError(f"invalid CT {field}")
            values = [_decimal(value) for value in values]
            if field == "pixel_spacing" and min(values) <= 0:
                raise ValueError("nonpositive CT pixel spacing")
        if _decimal(layer["rescale_slope"]) == 0:
            raise ValueError("zero CT rescale slope")
        _decimal(layer["rescale_intercept"])
        if "rescale_type" in layer and type(layer["rescale_type"]) is not str:
            raise ValueError("invalid CT rescale type")


def validate_metadata(meta):
    """Validate header values needed to interpret volume storage and metadata."""
    try:
        depth, height, width = meta["shape"]
        dtype = np.dtype(meta["dtype"])
        bits, group, levels = (meta[key] for key in ("bits_stored", "group", "levels"))
        if any(type(value) is not int or value < 1 for value in (depth, height, width, bits, group)):
            raise ValueError("nonpositive or noninteger dimension, bit depth or group size")
        if dtype.kind not in "iu" or dtype.itemsize not in (1, 2, 4) or bits > 8 * dtype.itemsize:
            raise ValueError("unsupported pixel dtype or BitsStored")
        if type(levels) is not int or not 0 <= levels <= 32:
            raise ValueError("levels must be between 0 and 32")
        expected_offset = 1 << (bits - 1) if dtype.kind == "i" else 0
        if type(meta["signed_offset"]) is not int or meta["signed_offset"] != expected_offset:
            raise ValueError("invalid signed pixel offset")
        for key in ("rescale_slope", "rescale_intercept", "scale_factor"):
            if type(meta[key]) is not str or not Decimal(meta[key]).is_finite():
                raise ValueError(f"invalid {key}")
        if not 0 < float(meta["scale_factor"]) <= 1e6:
            raise ValueError("invalid scale factor")
        if meta["model_hash"] != MODEL_ID or meta["mode"] != 0:
            raise ValueError("unsupported model or mode")
        fingerprint = meta["scale_hash"]
        if type(fingerprint) is not str or len(fingerprint) != 64 or any(
            char not in "0123456789abcdef" for char in fingerprint
        ):
            raise ValueError("invalid scale fingerprint")
        for key, count in (("anchor_codec_ids", (depth - 1) // group + 1),
                           ("coarse_codec_ids", depth - (depth - 1) // group - 1)):
            if type(meta[key]) is not list or len(meta[key]) != count or any(
                type(codec) is not int or codec not in (JPEG_LS, ZSTD) for codec in meta[key]
            ):
                raise ValueError(f"invalid {key}")
        if "ct_geometry" in meta:
            _validate_ct_geometry(meta["ct_geometry"], depth)
    except (KeyError, TypeError, ValueError, InvalidOperation, OverflowError) as exc:
        raise BitstreamError(f"invalid volume metadata: {exc}") from exc


def pack_container(meta, layers):
    """Wrap compressed layers using absolute offsets and a terminal end offset."""
    validate_metadata(meta)
    if len(layers) != meta["shape"][0]:
        raise ValueError("layer count does not match volume shape")
    header = json.dumps(meta, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    beginning = PREFIX.size + len(header) + OFFSET.size * (len(layers) + 1)
    table = bytearray(OFFSET.pack(beginning))
    offset = beginning
    for layer in layers:
        offset += len(layer)
        table.extend(OFFSET.pack(offset))
    prefix = PREFIX.pack(MAGIC, VERSION, len(header), crc32(header + table))
    return b"".join((prefix, header, table, *layers)), beginning


def parse_container(data):
    """Validate header and offset table and return (metadata, offsets, buffer)."""
    stream = memoryview(data)
    if len(stream) < PREFIX.size:
        raise BitstreamError("truncated container prefix")
    magic, version, header_length, checksum = PREFIX.unpack_from(stream)
    if magic != MAGIC or version != VERSION:
        raise BitstreamError("unknown magic or container version")
    end_header = PREFIX.size + header_length
    if end_header > len(stream):
        raise BitstreamError("truncated metadata or invalid metadata length")
    try:
        meta = json.loads(bytes(stream[PREFIX.size:end_header]))
    except (ValueError, UnicodeError) as exc:
        raise BitstreamError("invalid metadata JSON") from exc
    validate_metadata(meta)
    depth = meta["shape"][0]
    end_table = end_header + (depth + 1) * OFFSET.size
    if end_table > len(stream):
        raise BitstreamError("truncated layer offset table")
    if crc32(stream[PREFIX.size:end_table]) != checksum:
        raise BitstreamError("metadata or offset table checksum mismatch")
    offsets = tuple(item[0] for item in OFFSET.iter_unpack(stream[end_header:end_table]))
    if offsets[0] != end_table or offsets[-1] != len(stream):
        raise BitstreamError("layer offsets disagree with file length (truncated or invalid)")
    if any(after - before < FRAME.size for before, after in zip(offsets, offsets[1:])):
        raise BitstreamError("layer offsets are not increasing or a layer is truncated")
    return meta, offsets, stream
