"""Slice-wise lossless JPEG-LS, JPEG 2000, and zstd MRI baselines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import imagecodecs
import numpy as np
import zstandard


SEQUENCES = ("t1", "t2", "flair")
CODECS = ("jpeg_ls", "jpeg2000", "zstd")


def _pixel_sha256(array: np.ndarray) -> str:
    value = np.asarray(array)
    return hashlib.sha256(np.ascontiguousarray(value.astype(value.dtype.newbyteorder("<"), copy=False)).tobytes()).hexdigest()


def _encode_slice(image: np.ndarray, codec: str) -> bytes:
    adjusted = image.astype(np.int64) + 32768
    if int(adjusted.min()) < 0 or int(adjusted.max()) > 65535:
        raise ValueError("int16 MRI slice is outside uint16 offset range")
    if codec == "jpeg_ls":
        return bytes(imagecodecs.jpegls_encode(adjusted.astype(np.uint16), level=0))
    if codec == "jpeg2000":
        return bytes(imagecodecs.jpeg2k_encode(adjusted.astype(np.uint16), reversible=True))
    if codec == "zstd":
        little = np.ascontiguousarray(image.astype(image.dtype.newbyteorder("<"), copy=False))
        return zstandard.ZstdCompressor().compress(little.tobytes())
    raise ValueError(f"unknown codec {codec}")


def _decode_slice(payload: bytes, codec: str, shape: tuple[int, int], dtype: np.dtype) -> np.ndarray:
    if codec == "jpeg_ls":
        restored = imagecodecs.jpegls_decode(payload)
        if restored.shape != shape or restored.dtype != np.dtype(np.uint16):
            raise ValueError("unexpected JPEG-LS output")
        return (restored.astype(np.int64) - 32768).astype(dtype)
    if codec == "jpeg2000":
        restored = imagecodecs.jpeg2k_decode(payload)
        if restored.shape != shape or restored.dtype != np.dtype(np.uint16):
            raise ValueError("unexpected JPEG 2000 output")
        return (restored.astype(np.int64) - 32768).astype(dtype)
    if codec == "zstd":
        expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        raw = zstandard.ZstdDecompressor().decompress(payload, max_output_size=expected)
        if len(raw) != expected:
            raise ValueError("unexpected zstd output length")
        return np.frombuffer(raw, dtype=dtype.newbyteorder("<")).reshape(shape).copy()
    raise ValueError(f"unknown codec {codec}")


def _compress_volume(volume: np.ndarray, codec: str) -> tuple[bytes, float, float, str]:
    start_encode = time.perf_counter()
    payloads = [_encode_slice(np.asarray(image), codec) for image in volume]
    encode_seconds = time.perf_counter() - start_encode
    start_decode = time.perf_counter()
    restored = np.stack([_decode_slice(payload, codec, volume.shape[1:], volume.dtype) for payload in payloads])
    decode_seconds = time.perf_counter() - start_decode
    if not np.array_equal(restored, volume):
        raise RuntimeError(f"{codec} roundtrip mismatch")
    stream_hash = hashlib.sha256(b"".join(payloads)).hexdigest()
    repeat = [_encode_slice(np.asarray(image), codec) for image in volume]
    if hashlib.sha256(b"".join(repeat)).hexdigest() != stream_hash:
        raise RuntimeError(f"{codec} repeat encoding hash mismatch")
    return b"".join(payloads), encode_seconds, decode_seconds, _pixel_sha256(restored)


def evaluate(args) -> dict:
    cache = Path(args.cache_dir)
    ids = json.loads(Path(args.ids_json).read_text(encoding="utf-8"))["val_ids"][:12]
    rows = []
    for case_id in ids:
        metrics = {"case_id": case_id}
        for sequence in SEQUENCES:
            volume = np.load(cache / f"{case_id}_{sequence}.npy", mmap_mode="r", allow_pickle=False)
            voxels = int(np.prod(volume.shape, dtype=np.int64))
            for codec in CODECS:
                stream, encode_seconds, decode_seconds, digest = _compress_volume(volume, codec)
                metrics[f"{sequence}_{codec}_bpv"] = 8 * len(stream) / voxels
                metrics[f"{sequence}_{codec}_encode_seconds"] = encode_seconds
                metrics[f"{sequence}_{codec}_decode_seconds"] = decode_seconds
                metrics[f"{sequence}_{codec}_sha256"] = digest
        for codec in CODECS:
            metrics[f"{codec}_total_bpv"] = sum(metrics[f"{sequence}_{codec}_bpv"] for sequence in SEQUENCES)
        rows.append(metrics)
    summary = {"cases": rows, "mean_bpv": {codec: {sequence: float(np.mean([row[f"{sequence}_{codec}_bpv"] for row in rows])) for sequence in SEQUENCES} for codec in CODECS}, "mean_total_bpv": {codec: float(np.mean([row[f"{codec}_total_bpv"] for row in rows])) for codec in CODECS}, "encode_p50_seconds": {codec: {sequence: float(np.percentile([row[f"{sequence}_{codec}_encode_seconds"] for row in rows], 50)) for sequence in SEQUENCES} for codec in CODECS}, "decode_p50_seconds": {codec: {sequence: float(np.percentile([row[f"{sequence}_{codec}_decode_seconds"] for row in rows], 50)) for sequence in SEQUENCES} for codec in CODECS}}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--ids-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
