"""Run independent-process P1a real-volume round trips and metrics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .bitstream_p1 import parse_container
from .codec_g0 import pixel_sha256
from .codec_learned import checkpoint_sha256, encode


P0B_CASES = Path("/NEW_EDS/JJ_Group/zhanght2504/chenye/medlossless_p0b_real_20261119_01/case_metrics_val.csv")


def rows_for(run_dir):
    with (Path(run_dir) / "cohort_manifest.csv").open(newline="", encoding="utf-8") as handle:
        return {row["anonymous_id"]: row for row in csv.DictReader(handle) if row["split"] == "val" and row["status"] == "included"}


def baseline_rows(path=P0B_CASES):
    result = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            result[(row["anonymous_id"], row["method"])] = row
    return result


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_case(row, model_path, cache_dir, run_dir, label):
    anonymous_id = row["anonymous_id"]
    volume_path = Path(cache_dir) / f"{anonymous_id}.npy"
    geometry_path = Path(cache_dir) / f"{anonymous_id}.json"
    volume = np.load(volume_path, mmap_mode="r", allow_pickle=False)
    geometry_record = json.loads(geometry_path.read_text(encoding="utf-8"))
    geometry = geometry_record["geometry"]
    bits = int(row["BitsStored"])
    stream_dir = Path(run_dir) / "streams" / label
    output_dir = Path(run_dir) / "decoded" / label
    stream_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    stream_path = stream_dir / f"{anonymous_id}.mll"
    rec_path = output_dir / f"{anonymous_id}.npy"
    start = time.perf_counter()
    stream, encode_stats = encode(volume, bits, model_path, group=8, levels=3,
                                   slope=geometry["slices"][0]["rescale_slope"],
                                   intercept=geometry["slices"][0]["rescale_intercept"],
                                   ct_geometry=geometry)
    encode_wall = time.perf_counter() - start
    stream_path.write_bytes(stream)
    repeat, _ = encode(volume, bits, model_path, group=8, levels=3,
                       slope=geometry["slices"][0]["rescale_slope"],
                       intercept=geometry["slices"][0]["rescale_intercept"],
                       ct_geometry=geometry)
    stream_sha = hashlib.sha256(stream).hexdigest()
    repeat_sha = hashlib.sha256(repeat).hexdigest()
    command = [sys.executable, "-m", "medlossless.cli", "decode", "--in", str(stream_path),
               "--out", str(rec_path), "--model", str(model_path)]
    decode_start = time.perf_counter()
    completed = subprocess.run(command, cwd=str(Path(__file__).resolve().parents[1]),
                               text=True, capture_output=True, check=False,
                               env={**os.environ, "MEDLOSSLESS_MODEL_DEVICE": os.environ.get("MEDLOSSLESS_MODEL_DEVICE", "cuda:0")})
    decode_wall = time.perf_counter() - decode_start
    if completed.returncode != 0:
        raise RuntimeError(f"independent decode failed for {anonymous_id}: {completed.stderr.strip()}")
    restored = np.load(rec_path, allow_pickle=False)
    mismatch = int(np.count_nonzero(np.asarray(volume) != restored))
    max_error = int(np.max(np.abs(np.asarray(volume, dtype=np.int64) - restored.astype(np.int64))))
    source_sha = pixel_sha256(volume)
    restored_sha = pixel_sha256(restored)
    metadata, _, _ = parse_container(stream)
    geometry_equal = metadata.get("ct_geometry") == geometry
    decode_stats = json.loads(completed.stdout.strip().splitlines()[-1])
    voxels = int(np.prod(volume.shape, dtype=np.int64))
    return {
        "anonymous_id": anonymous_id, "SeriesInstanceUID": row["SeriesInstanceUID"],
        "shape": row["shape"], "voxels": voxels, "spacing_median_mm": float(row["spacing_median_mm"]),
        "spacing_bin": row["spacing_bin"], "variant": metadata["variant"],
        "bpv": float(8 * len(stream) / voxels), "payload_bpv": float(8 * (len(stream) - encode_stats["header_bytes"]) / voxels),
        "total_bytes": len(stream), "header_bytes": encode_stats["header_bytes"],
        "anchor_bytes": encode_stats["anchor_bytes"], "coarse_bytes": encode_stats["coarse_bytes"],
        "rans_bytes": encode_stats["rans_bytes"], "bypass_bytes_ceil": encode_stats["bypass_bytes_ceil"],
        "encode_seconds": float(encode_wall), "decode_seconds": float(decode_wall),
        "codec_decode_seconds": float(decode_stats.get("elapsed_seconds", float("nan"))),
        "encode_seconds_per_layer": float(encode_wall / volume.shape[0]),
        "decode_seconds_per_layer": float(decode_wall / volume.shape[0]),
        "mismatch_voxels": mismatch, "max_abs_error": max_error,
        "pixel_sha256": restored_sha, "source_pixel_sha256": source_sha,
        "pixel_sha256_match": restored_sha == source_sha, "geometry_match": geometry_equal,
        "stream_sha256": stream_sha, "repeat_stream_sha256": repeat_sha,
        "repeat_stream_sha256_match": stream_sha == repeat_sha,
        "model_path": str(model_path), "model_sha256": checkpoint_sha256(model_path),
        "independent_decode": True,
        "decode_stderr": completed.stderr.strip(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("MEDLOSSLESS_MODEL_DEVICE", "cuda:0")
    rows = rows_for(args.run_dir)
    case_ids = args.cases or sorted(rows)
    results = [run_case(rows[case_id], args.model, args.cache_dir, args.run_dir, args.label) for case_id in case_ids]
    output = {"label": args.label, "model": str(args.model), "model_sha256": checkpoint_sha256(args.model),
              "cases": results, "all_lossless": all(item["mismatch_voxels"] == 0 and item["max_abs_error"] == 0 and item["pixel_sha256_match"] and item["geometry_match"] and item["repeat_stream_sha256_match"] for item in results)}
    args.out_json.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_csv:
        baseline = baseline_rows()
        c0 = {item["anonymous_id"]: item for item in results if item["variant"] == "c0"}
        c1 = {item["anonymous_id"]: item for item in results if item["variant"] == "c1"}
        fieldnames = ["anonymous_id", "SeriesInstanceUID", "voxels", "spacing_median_mm", "spacing_bin",
                      "b0_bpv", "g0_bpv", "c0_bpv", "c1_bpv", "c1_minus_c0_bpv",
                      "c0_encode_seconds", "c0_decode_seconds", "c1_encode_seconds", "c1_decode_seconds",
                      "c0_mismatch_voxels", "c1_mismatch_voxels", "c0_max_abs_error", "c1_max_abs_error",
                      "c0_pixel_sha256_match", "c1_pixel_sha256_match", "c0_geometry_match", "c1_geometry_match",
                      "c0_repeat_stream_sha256_match", "c1_repeat_stream_sha256_match",
                      "c0_header_bytes", "c0_anchor_bytes", "c0_coarse_bytes", "c0_rans_bytes", "c0_bypass_bytes_ceil",
                      "c1_header_bytes", "c1_anchor_bytes", "c1_coarse_bytes", "c1_rans_bytes", "c1_bypass_bytes_ceil"]
        rows_out = []
        for case_id in case_ids:
            a, b = c0[case_id], c1[case_id]
            rows_out.append({
                "anonymous_id": case_id, "SeriesInstanceUID": a["SeriesInstanceUID"], "voxels": a["voxels"],
                "spacing_median_mm": a["spacing_median_mm"], "spacing_bin": a["spacing_bin"],
                "b0_bpv": baseline[(case_id, "b0_jpegls")]["bpv"], "g0_bpv": baseline[(case_id, "g0")]["bpv"],
                "c0_bpv": a["bpv"], "c1_bpv": b["bpv"], "c1_minus_c0_bpv": b["bpv"] - a["bpv"],
                "c0_encode_seconds": a["encode_seconds"], "c0_decode_seconds": a["decode_seconds"],
                "c1_encode_seconds": b["encode_seconds"], "c1_decode_seconds": b["decode_seconds"],
                "c0_mismatch_voxels": a["mismatch_voxels"], "c1_mismatch_voxels": b["mismatch_voxels"],
                "c0_max_abs_error": a["max_abs_error"], "c1_max_abs_error": b["max_abs_error"],
                "c0_pixel_sha256_match": a["pixel_sha256_match"], "c1_pixel_sha256_match": b["pixel_sha256_match"],
                "c0_geometry_match": a["geometry_match"], "c1_geometry_match": b["geometry_match"],
                "c0_repeat_stream_sha256_match": a["repeat_stream_sha256_match"], "c1_repeat_stream_sha256_match": b["repeat_stream_sha256_match"],
                **{f"c0_{key}": a[key] for key in ("header_bytes", "anchor_bytes", "coarse_bytes", "rans_bytes", "bypass_bytes_ceil")},
                **{f"c1_{key}": b[key] for key in ("header_bytes", "anchor_bytes", "coarse_bytes", "rans_bytes", "bypass_bytes_ceil")},
            })
        with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows_out)
    print(json.dumps({"label": args.label, "cases": len(results), "all_lossless": output["all_lossless"]}, sort_keys=True))


if __name__ == "__main__":
    main()


