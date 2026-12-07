"""Run the frozen real-data G0 and B0-B3 validation benchmark."""

import csv
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .benchmark import _jpeg2000_benchmark, _jpegls_benchmark, _zstd_benchmark, compare_pixels
from .codec_g0 import encode, pixel_sha256
from .baselines.b3 import encode as b3_encode, decode as b3_decode
from .lidc_split import read_csv


def _rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _g0(volume, metadata, python=sys.executable):
    bits = int(metadata["bits_stored"])
    geometry = metadata["geometry"]
    start = perf_counter()
    stream, encoded_stats = encode(
        volume, bits, group=8, levels=3,
        slope=geometry["slices"][0]["rescale_slope"],
        intercept=geometry["slices"][0]["rescale_intercept"],
        ct_geometry=geometry,
    )
    encode_seconds = perf_counter() - start
    repeated, _ = encode(
        volume, bits, group=8, levels=3,
        slope=geometry["slices"][0]["rescale_slope"],
        intercept=geometry["slices"][0]["rescale_intercept"],
        ct_geometry=geometry,
    )
    stream_sha = hashlib.sha256(stream).hexdigest()
    repeated_sha = hashlib.sha256(repeated).hexdigest()
    if stream_sha != repeated_sha:
        raise RuntimeError(f"G0 nondeterministic stream: {stream_sha} != {repeated_sha}")
    with TemporaryDirectory(prefix="medlossless_g0_val_") as directory:
        directory = Path(directory)
        coded = directory / "case.mll"
        restored_path = directory / "restored.npy"
        metadata_path = directory / "restored.json"
        coded.write_bytes(stream)
        command = [python, "-m", "medlossless.cli", "decode", "--in", str(coded),
                   "--out", str(restored_path), "--metadata-out", str(metadata_path)]
        timed = ["/usr/bin/time", "-f", "__RSS_MB__%M"] + command
        decoded = subprocess.run(timed, capture_output=True, text=True)
        if decoded.returncode != 0:
            raise RuntimeError(f"G0 independent decode failed: {decoded.stderr}")
        decode_seconds = json.loads(decoded.stdout.strip().splitlines()[-1])["decode_seconds"]
        child_rss = next((float(line.split("__RSS_MB__", 1)[1]) / 1024
                          for line in decoded.stderr.splitlines() if "__RSS_MB__" in line), 0.0)
        restored = np.load(restored_path, allow_pickle=False)
        header = json.loads(metadata_path.read_text(encoding="utf-8"))
    exact = compare_pixels(volume, restored)
    if header.get("ct_geometry") != geometry or header.get("bits_stored") != bits:
        raise RuntimeError("G0 geometry or BitsStored mismatch")
    stats = dict(exact)
    stats.update({
        "total_bytes": len(stream),
        "bpv": 8 * len(stream) / volume.size,
        "payload_bpv": 8 * (len(stream) - encoded_stats["header_bytes"]) / volume.size,
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "stream_sha256": stream_sha,
        "repeated_stream_sha256": repeated_sha,
        "peak_memory_mb": child_rss,
        "header_bytes": encoded_stats["header_bytes"],
        "predictor_seconds": None,
        "cdf_rans_seconds": None,
        "io_seconds": None,
    })
    return stats


def _b3(volume, bits, mode):
    start = perf_counter()
    stream, encoded = b3_encode(volume, bits, group=8, mode=mode)
    encode_seconds = perf_counter() - start
    start = perf_counter()
    restored, decoded = b3_decode(stream)
    decode_seconds = perf_counter() - start
    stats = compare_pixels(volume, restored)
    stats.update({
        "total_bytes": len(stream),
        "bpv": 8 * len(stream) / volume.size,
        "payload_bpv": 8 * len(stream) / volume.size,
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "stream_sha256": hashlib.sha256(stream).hexdigest(),
        "peak_memory_mb": _rss_mb(),
    })
    return stats


def _traditional(volume, bits, method):
    start_rss = _rss_mb()
    if method == "b0_jpegls":
        stats = _jpegls_benchmark(volume, bits)
    elif method == "b1_jpeg2000":
        stats = _jpeg2000_benchmark(volume, bits)
    elif method == "b2_zstd":
        stats = _zstd_benchmark(volume)
    else:
        raise ValueError(method)
    stats["payload_bpv"] = stats["bpv"]
    stats["stream_sha256"] = None
    stats["peak_memory_mb"] = max(0.0, _rss_mb() - start_rss)
    return stats


def run_benchmark(run_dir, data_root):
    """Benchmark the frozen validation cohort from cached memmaps only."""
    run_dir = Path(run_dir)
    data_root = Path(data_root)
    manifest = read_csv(run_dir / "cohort_manifest.csv")
    cases = [row for row in manifest if row["split"] == "val"]
    if len(cases) != 12:
        raise ValueError(f"expected 12 validation cases, found {len(cases)}")
    rows = []
    roundtrips = []
    methods = ("g0", "b0_jpegls", "b1_jpeg2000", "b2_zstd", "b3_rice", "b3_zstd")
    for case in cases:
        anonymous_id = case["anonymous_id"]
        volume = np.load(data_root / "cache_ct" / f"{anonymous_id}.npy", mmap_mode="r", allow_pickle=False)
        metadata = json.loads((data_root / "cache_ct" / f"{anonymous_id}.json").read_text(encoding="utf-8"))
        method_stats = {"g0": _g0(volume, metadata)}
        for method in ("b0_jpegls", "b1_jpeg2000", "b2_zstd"):
            method_stats[method] = _traditional(volume, int(case["BitsStored"]), method)
        method_stats["b3_rice"] = _b3(volume, int(case["BitsStored"]), "rice")
        method_stats["b3_zstd"] = _b3(volume, int(case["BitsStored"]), "zstd")
        case_result = {
            "anonymous_id": anonymous_id,
            "spacing_bin": case["spacing_bin"],
            "spacing_median_mm": float(case["spacing_median_mm"]),
            "methods": method_stats,
        }
        roundtrips.append(case_result)
        for method in methods:
            stats = method_stats[method]
            rows.append({
                "anonymous_id": anonymous_id,
                "spacing_bin": case["spacing_bin"],
                "method": method,
                "bpv": stats["bpv"],
                "payload_bpv": stats["payload_bpv"],
                "encode_seconds": stats["encode_seconds"],
                "decode_seconds": stats["decode_seconds"],
                "encode_seconds_per_layer": stats["encode_seconds"] / volume.shape[0],
                "decode_seconds_per_layer": stats["decode_seconds"] / volume.shape[0],
                "peak_memory_mb": stats["peak_memory_mb"],
                "mismatch_voxels": stats["mismatch_voxels"],
                "max_abs_error": stats["max_abs_error"],
                "pixel_sha256": stats["pixel_sha256"],
                "stream_sha256": stats.get("stream_sha256"),
            })
        print(f"completed {anonymous_id}", file=sys.stderr, flush=True)
    b3_means = {method: float(np.mean([item["methods"][method]["bpv"] for item in roundtrips]))
                for method in ("b3_rice", "b3_zstd")}
    primary = min(b3_means, key=b3_means.get)
    summary = {"b3_patient_mean_bpv": b3_means, "b3_primary": primary,
               "g0_gate_passed": all(item["methods"]["g0"]["mismatch_voxels"] == 0 and
                                      item["methods"]["g0"]["max_abs_error"] == 0 and
                                      item["methods"]["g0"]["stream_sha256"] == item["methods"]["g0"]["repeated_stream_sha256"]
                                      for item in roundtrips)}
    columns = tuple(rows[0])
    with (run_dir / "case_metrics_val.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "roundtrip_val.json").write_text(json.dumps(roundtrips, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args.run_dir, args.data_root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()