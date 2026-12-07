"""Versioned MRI container with sequence and reference integrity fields."""

from __future__ import annotations

import json
from struct import Struct
from zlib import crc32

import numpy as np

from .bitstream_p1 import FRAME, JPEG_LS, ZSTD, BitstreamError, pack_frame, read_frame


MAGIC = b"MEDLLMRI"
VERSION = 2
PREFIX = Struct("<8sHII")
OFFSET = Struct("<Q")
ZERO_LAYER = 0
SEQUENCES = {"T1", "T2", "FLAIR"}
T1_SELF_MASK_MODEL = "P2-MRI-m2flat-t1-self-mask-v1"
T2_REFERENCE_MODEL = "P2-MRI-m2flat-t2-t1-v1"
T2_MASK_ONLY_MODEL = "P2-MRI-m2flat-t2-mask-only-v1"
T2_MODELS = {T2_REFERENCE_MODEL, T2_MASK_ONLY_MODEL}
FLAIR_NO_MASK_MODEL = "P2-MRI-m2flat-flair-no-mask-v1"
FLAIR_SINGLE_SCALE_MODEL = "P2-MRI-m2flat-flair-single-scale-v1"
FLAIR_DIRECT_MODELS = {
    "P2-MRI-m2flat-flair-direct-v1": None,
    "P2-MRI-m2flat-flair-direct-no-mask-v1": "no-mask",
    "P2-MRI-m2flat-flair-direct-single-scale-v1": "single-scale",
}


def _digest(value: object, field: str) -> None:
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise BitstreamError(f"invalid MRI {field}")


def validate_metadata(meta: dict) -> None:
    try:
        depth, height, width = meta["shape"]
        dtype = np.dtype(meta["dtype"])
        if any(type(value) is not int or value < 1 for value in (depth, height, width)):
            raise ValueError("invalid MRI dimensions")
        if dtype.kind not in "iu" or dtype.itemsize not in (1, 2, 4):
            raise ValueError("MRI storage dtype must be 8-, 16-, or 32-bit integer")
        bits, group, levels = meta["bits_stored"], meta["group"], meta["levels"]
        if type(bits) is not int or not 1 <= bits <= 8 * dtype.itemsize:
            raise ValueError("invalid MRI BitsStored")
        expected_offset = 1 << (bits - 1) if dtype.kind == "i" else 0
        if meta["signed_offset"] != expected_offset:
            raise ValueError("invalid MRI signed_offset")
        if type(group) is not int or group < 0 or type(levels) is not int or not 0 <= levels <= 32:
            raise ValueError("invalid MRI group or levels")
        if meta["sequence_id"] not in SEQUENCES:
            raise ValueError("invalid MRI sequence_id")
        if meta["variant"] not in ("m0", "m1", "m2", "m3"):
            raise ValueError("invalid MRI variant")
        if not isinstance(meta["model_id"], str) or not meta["model_id"].startswith("P2-MRI-"):
            raise ValueError("invalid MRI model_id")
        _digest(meta["model_sha256"], "model_sha256")
        _digest(meta["scale_hash"], "scale_hash")
        _digest(meta["reference_sha256"], "reference_sha256")
        if not isinstance(meta["geometry"], dict) or tuple(meta["geometry"].get("shape", ())) != (height, width):
            raise ValueError("invalid MRI geometry")
        affine_hash = meta["geometry"].get("affine_sha256", "")
        if affine_hash:
            _digest(affine_hash, "geometry.affine_sha256")
        mask_bytes = meta.get("brain_mask_bytes", 0)
        if "brain_mask_bytes" in meta or "brain_mask_sha256" in meta:
            if type(mask_bytes) is not int or mask_bytes < 3 or mask_bytes % 2 != 1:
                raise ValueError("invalid MRI brain_mask_bytes")
            _digest(meta.get("brain_mask_sha256"), "brain_mask_sha256")
        codecs = (ZERO_LAYER, JPEG_LS, ZSTD) if mask_bytes else (JPEG_LS, ZSTD)
        if meta["model_id"] == T1_SELF_MASK_MODEL:
            if group != 0 or meta["sequence_id"] != "T1" or not mask_bytes:
                raise ValueError("invalid anchor-free T1 configuration")
        elif meta["model_id"] in T2_MODELS:
            if group != 0 or meta["sequence_id"] != "T2" or not mask_bytes:
                raise ValueError("invalid anchor-free T2 configuration")
        elif meta["model_id"] in FLAIR_DIRECT_MODELS:
            mode = FLAIR_DIRECT_MODELS[meta["model_id"]]
            if group != 0 or meta["sequence_id"] != "FLAIR" or bool(mask_bytes) == (mode == "no-mask"):
                raise ValueError("invalid direct FLAIR configuration")
        elif meta["model_id"] in (FLAIR_NO_MASK_MODEL, FLAIR_SINGLE_SCALE_MODEL):
            if group != 0 or meta["sequence_id"] != "FLAIR":
                raise ValueError("invalid anchor-free FLAIR ablation configuration")
            if bool(mask_bytes) != (meta["model_id"] == FLAIR_SINGLE_SCALE_MODEL):
                raise ValueError("invalid FLAIR ablation mask payload")
        elif group == 0 and meta["model_id"] != "P2-MRI-m2flat-final-v9":
            raise ValueError("zero anchor interval requires the anchor-free M2 profile")
        expected_anchors = (depth - 1) // group + 1 if group else 0
        expected_coarse = depth - expected_anchors
        for key, count in (("anchor_codec_ids", expected_anchors), ("coarse_codec_ids", expected_coarse)):
            values = meta[key]
            if type(values) is not list or len(values) != count or any(value not in codecs for value in values):
                raise ValueError(f"invalid MRI {key}")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise BitstreamError(f"invalid MRI metadata: {exc}") from exc


def pack_container(meta: dict, layers: list[bytes], *, mask_payload: bytes = b"") -> tuple[bytes, int]:
    validate_metadata(meta)
    if len(layers) != meta["shape"][0]:
        raise ValueError("MRI layer count does not match shape")
    if len(mask_payload) != meta.get("brain_mask_bytes", 0):
        raise ValueError("MRI mask payload length does not match metadata")
    header = json.dumps(meta, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    beginning = PREFIX.size + len(header) + OFFSET.size * (len(layers) + 1) + len(mask_payload)
    table = bytearray(OFFSET.pack(beginning))
    cursor = beginning
    for layer in layers:
        cursor += len(layer)
        table.extend(OFFSET.pack(cursor))
    prefix = PREFIX.pack(MAGIC, VERSION, len(header), crc32(header + table))
    return b"".join((prefix, header, table, mask_payload, *layers)), beginning


def parse_container(data: bytes):
    stream = memoryview(data)
    if len(stream) < PREFIX.size:
        raise BitstreamError("truncated MRI prefix")
    magic, version, header_length, checksum = PREFIX.unpack_from(stream)
    if magic != MAGIC or version != VERSION:
        raise BitstreamError("unknown MRI magic or version")
    end_header = PREFIX.size + header_length
    if end_header > len(stream):
        raise BitstreamError("truncated MRI metadata")
    try:
        meta = json.loads(bytes(stream[PREFIX.size:end_header]))
    except (ValueError, UnicodeError) as exc:
        raise BitstreamError("invalid MRI metadata JSON") from exc
    validate_metadata(meta)
    end_table = end_header + OFFSET.size * (meta["shape"][0] + 1)
    if end_table > len(stream) or crc32(stream[PREFIX.size:end_table]) != checksum:
        raise BitstreamError("MRI metadata or offset checksum mismatch")
    offsets = tuple(item[0] for item in OFFSET.iter_unpack(stream[end_header:end_table]))
    if offsets[0] != end_table + meta.get("brain_mask_bytes", 0) or offsets[-1] != len(stream) or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise BitstreamError("invalid MRI offsets")
    return meta, offsets, stream


__all__ = ["BitstreamError", "FRAME", "JPEG_LS", "ZSTD", "ZERO_LAYER", "pack_frame", "read_frame", "pack_container", "parse_container", "validate_metadata", "VERSION"]
