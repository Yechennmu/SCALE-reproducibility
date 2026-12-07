"""Independent P1 learned-model container with bounded frames and offsets."""

import json
from struct import Struct
from zlib import crc32

import numpy as np

MAGIC = b"MEDLLP1\0"
VERSION = 1
PREFIX = Struct("<8sHII")
OFFSET = Struct("<Q")
FRAME = Struct("<QI")
JPEG_LS, ZSTD = 1, 2


class BitstreamError(ValueError):
    """Invalid, unsupported, or incomplete P1 data."""


def pack_frame(payload):
    payload = bytes(payload)
    return FRAME.pack(len(payload), crc32(payload)) + payload


def read_frame(stream, offset, limit):
    if not 0 <= offset <= limit <= len(stream) or limit - offset < FRAME.size:
        raise BitstreamError("truncated P1 frame header")
    length, checksum = FRAME.unpack_from(stream, offset)
    start = offset + FRAME.size
    if length > limit - start:
        raise BitstreamError("P1 frame length exceeds its bounds (truncated or invalid)")
    end = start + length
    payload = stream[start:end]
    if crc32(payload) != checksum:
        raise BitstreamError("P1 frame checksum mismatch")
    return payload, end


def _hex_digest(value, field):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"invalid {field}")


def validate_metadata(meta):
    try:
        depth, height, width = meta["shape"]
        dtype = np.dtype(meta["dtype"])
        bits, group, levels = (meta[key] for key in ("bits_stored", "group", "levels"))
        if any(type(value) is not int or value < 1 for value in (depth, height, width, bits, group)):
            raise ValueError("nonpositive P1 dimensions, bits, or group")
        if dtype.kind not in "iu" or dtype.itemsize not in (1, 2, 4) or bits > 8 * dtype.itemsize:
            raise ValueError("unsupported P1 dtype or BitsStored")
        if type(levels) is not int or not 0 <= levels <= 32:
            raise ValueError("invalid P1 level count")
        expected_offset = 1 << (bits - 1) if dtype.kind == "i" else 0
        if meta["signed_offset"] != expected_offset:
            raise ValueError("invalid P1 signed offset")
        if meta["variant"] not in ("c0", "c1", "c0r", "c1r"):
            raise ValueError("unsupported P1 variant")
        if not isinstance(meta["model_id"], str) or not meta["model_id"].startswith("P1-"):
            raise ValueError("invalid P1 model id")
        _hex_digest(meta["model_sha256"], "model_sha256")
        _hex_digest(meta["scale_hash"], "scale_hash")
        for key in ("rescale_slope", "rescale_intercept"):
            if not isinstance(meta[key], str) or not meta[key]:
                raise ValueError(f"invalid {key}")
        expected_anchors = (depth - 1) // group + 1
        expected_coarse = depth - expected_anchors
        for key, count in (("anchor_codec_ids", expected_anchors), ("coarse_codec_ids", expected_coarse)):
            values = meta[key]
            if type(values) is not list or len(values) != count or any(value not in (JPEG_LS, ZSTD) for value in values):
                raise ValueError(f"invalid {key}")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise BitstreamError(f"invalid P1 metadata: {exc}") from exc


def pack_container(meta, layers):
    validate_metadata(meta)
    if len(layers) != meta["shape"][0]:
        raise ValueError("P1 layer count does not match shape")
    header = json.dumps(meta, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    beginning = PREFIX.size + len(header) + OFFSET.size * (len(layers) + 1)
    table = bytearray(OFFSET.pack(beginning))
    cursor = beginning
    for layer in layers:
        cursor += len(layer)
        table.extend(OFFSET.pack(cursor))
    prefix = PREFIX.pack(MAGIC, VERSION, len(header), crc32(header + table))
    return b"".join((prefix, header, table, *layers)), beginning


def parse_container(data):
    stream = memoryview(data)
    if len(stream) < PREFIX.size:
        raise BitstreamError("truncated P1 prefix")
    magic, version, header_length, checksum = PREFIX.unpack_from(stream)
    if magic != MAGIC or version != VERSION:
        raise BitstreamError("unknown P1 magic or version")
    end_header = PREFIX.size + header_length
    if end_header > len(stream):
        raise BitstreamError("truncated P1 metadata or invalid metadata length")
    try:
        meta = json.loads(bytes(stream[PREFIX.size:end_header]))
    except (ValueError, UnicodeError) as exc:
        raise BitstreamError("invalid P1 metadata JSON") from exc
    validate_metadata(meta)
    depth = meta["shape"][0]
    end_table = end_header + OFFSET.size * (depth + 1)
    if end_table > len(stream):
        raise BitstreamError("truncated P1 offset table")
    if crc32(stream[PREFIX.size:end_table]) != checksum:
        raise BitstreamError("P1 metadata or offset checksum mismatch")
    offsets = tuple(item[0] for item in OFFSET.iter_unpack(stream[end_header:end_table]))
    if offsets[0] != end_table or offsets[-1] != len(stream):
        raise BitstreamError("P1 offsets disagree with file length")
    if any(left > right for left, right in zip(offsets, offsets[1:])):
        raise BitstreamError("P1 offsets are not monotonic")
    return meta, offsets, stream
