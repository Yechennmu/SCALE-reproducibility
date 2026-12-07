"""Run the synthetic P0a volume benchmark or the full rANS escape probe."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import imagecodecs
import numpy as np
import zstandard

from .bitstream import pack_frame, read_frame
from .codec_g0 import canonical_pixels, default_coder, encode, pixel_sha256
from .entropy import bypass_probe


def make_phantom():
    """Generate the fixed int16/BitsStored=12 smooth phantom with integer noise."""
    layer = np.arange(256, dtype=np.int32)[:, None, None]
    row = np.arange(512, dtype=np.int32)[None, :, None]
    column = np.arange(512, dtype=np.int32)[None, None, :]
    radius = ((row - 256)**2 + (column - 256)**2) // 96
    depth = (layer - 128)**2 // 32
    pixels = 900 - radius - depth
    pixels += np.random.default_rng(20261118).integers(-8, 9, size=pixels.shape, dtype=np.int32)
    return pixels.clip(-2048, 2047).astype(np.int16)


def compare_pixels(original, restored):
    """Compute exact round-trip metrics without floating-point pixels."""
    if original.shape != restored.shape or original.dtype != restored.dtype:
        raise RuntimeError("decoded shape or dtype differs from the source")
    mismatch = error = 0
    for source_layer, restored_layer in zip(original, restored):
        difference = source_layer.astype(np.int32) - restored_layer.astype(np.int32)
        mismatch += int(np.count_nonzero(difference))
        error = max(error, int(np.abs(difference).max()))
    fingerprint = pixel_sha256(restored)
    if mismatch or error or fingerprint != pixel_sha256(original):
        raise RuntimeError(f"decoded pixels differ: mismatch_voxels={mismatch}, max_abs_error={error}")
    return {"mismatch_voxels": mismatch, "max_abs_error": error, "pixel_sha256": fingerprint}


def _g0_benchmark(volume, bits_stored=12, ct_geometry=None):
    with TemporaryDirectory(prefix="medll_p0a_") as directory:
        source = Path(directory, "source.npy")
        coded = Path(directory, "volume.mll")
        restored = Path(directory, "restored.npy")
        restored_metadata = Path(directory, "restored.json")
        command = [sys.executable, "-m", "medlossless.cli"]
        if ct_geometry is None:
            np.save(source, volume, allow_pickle=False)
            encoded = subprocess.run(command + ["encode", "--in", str(source), "--out", str(coded),
                                                "--bits-stored", str(bits_stored)],
                                     stdout=subprocess.PIPE, text=True, check=True)
            metrics = json.loads(encoded.stdout)
            source.unlink()
        else:
            first = ct_geometry["slices"][0]
            stream, metrics = encode(volume, bits_stored, slope=first["rescale_slope"],
                                     intercept=first["rescale_intercept"], ct_geometry=ct_geometry)
            coded.write_bytes(stream)
        decode_command = command + ["decode", "--in", str(coded), "--out", str(restored)]
        if ct_geometry is not None:
            decode_command += ["--metadata-out", str(restored_metadata)]
        decoded = subprocess.run(decode_command,
                                 stdout=subprocess.PIPE, text=True, check=True)
        if ct_geometry is not None:
            header = json.loads(restored_metadata.read_text(encoding="utf-8"))
            if header["ct_geometry"] != ct_geometry or header["bits_stored"] != bits_stored:
                raise RuntimeError("decoded CT geometry or bit depth differs")
        metrics.update(json.loads(decoded.stdout))
        metrics.update(compare_pixels(volume, np.load(restored, allow_pickle=False)))
        return metrics


def _slice_benchmark(volume, encode_image, decode_image):
    start = perf_counter()
    stream = b"".join(pack_frame(encode_image(image)) for image in volume)
    encode_seconds = perf_counter() - start
    start = perf_counter()
    restored = np.empty_like(volume)
    data = memoryview(stream)
    offset = 0
    for image in restored:
        payload, offset = read_frame(data, offset, len(data))
        decoded = decode_image(bytes(payload))
        if decoded.shape != image.shape or decoded.dtype != image.dtype:
            raise RuntimeError("invalid decoded slice shape or dtype")
        image[...] = decoded
    if offset != len(data):
        raise RuntimeError("unexpected trailing slice stream data")
    decode_seconds = perf_counter() - start
    return {"total_bytes": len(stream), "bpv": 8 * len(stream) / volume.size,
            "encode_seconds": encode_seconds, "decode_seconds": decode_seconds,
            **compare_pixels(volume, restored)}


def _jpegls_benchmark(volume, bits_stored=12):
    offset = 1 << (bits_stored - 1) if volume.dtype.kind == "i" else 0

    def encode_image(image):
        return imagecodecs.jpegls_encode((image.astype(np.int32) + offset).astype(np.uint16), level=0)

    def decode_image(payload):
        image = imagecodecs.jpegls_decode(payload)
        if image.dtype != np.uint16:
            raise RuntimeError("invalid JPEG-LS dtype")
        return (image.astype(np.int32) - offset).astype(volume.dtype)

    return _slice_benchmark(volume, encode_image, decode_image)


def _jpeg2000_benchmark(volume, bits_stored):
    def encode_image(image):
        return imagecodecs.jpeg2k_encode(image, level=0, reversible=True, codecformat="J2K",
                                        bitspersample=bits_stored, numthreads=1)

    def decode_image(payload):
        image = imagecodecs.jpeg2k_decode(payload, numthreads=1)
        if image.dtype.kind != volume.dtype.kind or image.dtype.itemsize > volume.dtype.itemsize:
            raise RuntimeError("invalid JPEG 2000 dtype")
        return image.astype(volume.dtype, copy=False)

    return _slice_benchmark(volume, encode_image, decode_image)


def _zstd_benchmark(volume):
    start = perf_counter()
    stream = zstandard.ZstdCompressor(level=19).compress(canonical_pixels(volume))
    encode_seconds = perf_counter() - start
    start = perf_counter()
    pixels = zstandard.ZstdDecompressor().decompress(stream, allow_extra_data=False)
    restored = np.frombuffer(pixels, dtype=volume.dtype.newbyteorder("<")).reshape(volume.shape)
    restored = restored.astype(volume.dtype, copy=False)
    decode_seconds = perf_counter() - start
    return {"total_bytes": len(stream), "bpv": 8 * len(stream) / volume.size,
            "encode_seconds": encode_seconds, "decode_seconds": decode_seconds,
            **compare_pixels(volume, restored)}


def _ct_benchmark(source, series_uid):
    from .dicom_ct import read_ct

    volume, geometry, audit = read_ct(source, series_uid)
    if volume is None:
        return {"ct_audit": audit}, 1
    entry = next(entry for entry in audit["series"] if entry["series_key"] == audit["selected_series"])
    bits_stored = entry["bits_stored"]
    g0 = _g0_benchmark(volume, bits_stored, geometry)
    g0["payload_bpv"] = 8 * (g0["total_bytes"] - g0["header_bytes"]) / volume.size
    return {"g0": g0, "jpegls": _jpegls_benchmark(volume, bits_stored),
            "jpeg2000": _jpeg2000_benchmark(volume, bits_stored),
            "zstd_19": _zstd_benchmark(volume), "ct_audit": audit}, 0


def main(argv=None):
    """Print the selected experiment's JSON results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("escape", "volume", "ct"))
    parser.add_argument("--in", dest="source", type=Path)
    parser.add_argument("--series-uid")
    args = parser.parse_args(argv)
    if args.experiment == "ct":
        if args.source is None:
            parser.error("ct requires --in pointing to a DICOM directory")
        result, status = _ct_benchmark(args.source, args.series_uid)
        print(json.dumps(result, sort_keys=True), flush=True)
        return status
    if args.source is not None or args.series_uid is not None:
        parser.error("--in and --series-uid apply only to the ct experiment")
    if args.experiment == "escape":
        coder = default_coder()
        result = {"upper_bound": coder.upper_bound, "fallback_reason": coder.fallback_reason,
                  "max_cdf_length": int(coder.model.cdf_length.max()), "scale_hash": coder.fingerprint,
                  "rows": bypass_probe(coder)}
    else:
        volume = make_phantom()
        result = {"shape": volume.shape, "dtype": volume.dtype.str, "bits_stored": 12,
                  "g0": _g0_benchmark(volume), "jpegls": _jpegls_benchmark(volume),
                  "zstd_19": _zstd_benchmark(volume)}
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
