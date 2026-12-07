"""Aggregate completed P1a C0/C1 evaluations and write the final report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mean(items):
    return sum(items) / len(items)


def weighted(items, value_key="total_bytes"):
    return 8.0 * sum(float(item[value_key]) for item in items) / sum(int(item["voxels"]) for item in items)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_float(value, digits=4):
    return f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--p0b-csv", type=Path, required=True)
    parser.add_argument("--c0-json", type=Path, required=True)
    parser.add_argument("--c1-json", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    c0 = read_json(args.c0_json)
    c1 = read_json(args.c1_json)
    if len(c0["cases"]) != 12 or len(c1["cases"]) != 12:
        raise ValueError("P1a final evaluation must contain 12 C0 and 12 C1 cases")
    if not c0["all_lossless"] or not c1["all_lossless"]:
        raise ValueError("P1a final evaluation is not lossless")
    c0_cases = {item["anonymous_id"]: item for item in c0["cases"]}
    c1_cases = {item["anonymous_id"]: item for item in c1["cases"]}
    baseline = {(row["anonymous_id"], row["method"]): row for row in read_csv(args.p0b_csv)}
    case_ids = sorted(c0_cases)
    fieldnames = [
        "anonymous_id", "SeriesInstanceUID", "voxels", "spacing_median_mm", "spacing_bin",
        "b0_bpv", "g0_bpv", "c0_bpv", "c1_bpv", "c1_minus_c0_bpv",
        "c0_payload_bpv", "c1_payload_bpv", "c0_total_bytes", "c1_total_bytes",
        "c0_encode_seconds", "c0_decode_seconds", "c1_encode_seconds", "c1_decode_seconds",
        "c0_encode_seconds_per_layer", "c0_decode_seconds_per_layer",
        "c1_encode_seconds_per_layer", "c1_decode_seconds_per_layer",
        "c0_mismatch_voxels", "c1_mismatch_voxels", "c0_max_abs_error", "c1_max_abs_error",
        "c0_pixel_sha256_match", "c1_pixel_sha256_match", "c0_geometry_match", "c1_geometry_match",
        "c0_repeat_stream_sha256_match", "c1_repeat_stream_sha256_match",
        "c0_bpv_recomputed", "c1_bpv_recomputed",
        "c0_header_bytes", "c0_anchor_bytes", "c0_coarse_bytes", "c0_rans_bytes", "c0_bypass_bytes_ceil",
        "c1_header_bytes", "c1_anchor_bytes", "c1_coarse_bytes", "c1_rans_bytes", "c1_bypass_bytes_ceil",
    ]
    rows = []
    for case_id in case_ids:
        a, b = c0_cases[case_id], c1_cases[case_id]
        if a["SeriesInstanceUID"] != b["SeriesInstanceUID"] or a["voxels"] != b["voxels"]:
            raise ValueError(f"C0/C1 case identity mismatch for {case_id}")
        c0_bpv = 8.0 * a["total_bytes"] / a["voxels"]
        c1_bpv = 8.0 * b["total_bytes"] / b["voxels"]
        row = {
            "anonymous_id": case_id, "SeriesInstanceUID": a["SeriesInstanceUID"],
            "voxels": a["voxels"], "spacing_median_mm": a["spacing_median_mm"], "spacing_bin": a["spacing_bin"],
            "b0_bpv": baseline[(case_id, "b0_jpegls")]["bpv"],
            "g0_bpv": baseline[(case_id, "g0")]["bpv"],
            "c0_bpv": c0_bpv, "c1_bpv": c1_bpv, "c1_minus_c0_bpv": c1_bpv - c0_bpv,
            "c0_payload_bpv": a["payload_bpv"], "c1_payload_bpv": b["payload_bpv"],
            "c0_total_bytes": a["total_bytes"], "c1_total_bytes": b["total_bytes"],
            "c0_encode_seconds": a["encode_seconds"], "c0_decode_seconds": a["decode_seconds"],
            "c1_encode_seconds": b["encode_seconds"], "c1_decode_seconds": b["decode_seconds"],
            "c0_encode_seconds_per_layer": a["encode_seconds_per_layer"],
            "c0_decode_seconds_per_layer": a["decode_seconds_per_layer"],
            "c1_encode_seconds_per_layer": b["encode_seconds_per_layer"],
            "c1_decode_seconds_per_layer": b["decode_seconds_per_layer"],
            "c0_mismatch_voxels": a["mismatch_voxels"], "c1_mismatch_voxels": b["mismatch_voxels"],
            "c0_max_abs_error": a["max_abs_error"], "c1_max_abs_error": b["max_abs_error"],
            "c0_pixel_sha256_match": a["pixel_sha256_match"], "c1_pixel_sha256_match": b["pixel_sha256_match"],
            "c0_geometry_match": a["geometry_match"], "c1_geometry_match": b["geometry_match"],
            "c0_repeat_stream_sha256_match": a["repeat_stream_sha256_match"],
            "c1_repeat_stream_sha256_match": b["repeat_stream_sha256_match"],
            "c0_bpv_recomputed": abs(c0_bpv - a["bpv"]) < 1e-12,
            "c1_bpv_recomputed": abs(c1_bpv - b["bpv"]) < 1e-12,
        }
        for key in ("header_bytes", "anchor_bytes", "coarse_bytes", "rans_bytes", "bypass_bytes_ceil"):
            row[f"c0_{key}"] = a[key]
            row[f"c1_{key}"] = b[key]
        rows.append(row)
    with (run / "case_metrics_p1a.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    checks = {
        "c0_all_lossless": c0["all_lossless"], "c1_all_lossless": c1["all_lossless"],
        "c0_case_count": len(c0_cases), "c1_case_count": len(c1_cases),
        "c0_pixel_sha256_all_match": all(item["pixel_sha256_match"] for item in c0["cases"]),
        "c1_pixel_sha256_all_match": all(item["pixel_sha256_match"] for item in c1["cases"]),
        "c0_geometry_all_match": all(item["geometry_match"] for item in c0["cases"]),
        "c1_geometry_all_match": all(item["geometry_match"] for item in c1["cases"]),
        "c0_repeat_stream_hash_all_match": all(item["repeat_stream_sha256_match"] for item in c0["cases"]),
        "c1_repeat_stream_hash_all_match": all(item["repeat_stream_sha256_match"] for item in c1["cases"]),
        "c0_checkpoint": c0["model"], "c1_checkpoint": c1["model"],
        "c0_checkpoint_sha256": c0["model_sha256"], "c1_checkpoint_sha256": c1["model_sha256"],
    }
    (run / "roundtrip_p1a.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    g0 = [float(row["g0_bpv"]) for row in rows]
    b0 = [float(row["b0_bpv"]) for row in rows]
    c0_bpv = [float(row["c0_bpv"]) for row in rows]
    c1_bpv = [float(row["c1_bpv"]) for row in rows]
    c1_delta = [float(row["c1_minus_c0_bpv"]) for row in rows]
    summary = {
        "case_count": len(rows),
        "methods": {
            "b0_jpegls": {"patient_mean_bpv": mean(b0), "voxel_weighted_bpv": weighted([{**row, "total_bytes": float(row["b0_bpv"]) * int(row["voxels"]) / 8} for row in rows])},
            "g0": {"patient_mean_bpv": mean(g0), "voxel_weighted_bpv": weighted([{**row, "total_bytes": float(row["g0_bpv"]) * int(row["voxels"]) / 8} for row in rows])},
            "c0": {"patient_mean_bpv": mean(c0_bpv), "voxel_weighted_bpv": weighted([{**row, "total_bytes": row["c0_total_bytes"]} for row in rows])},
            "c1": {"patient_mean_bpv": mean(c1_bpv), "voxel_weighted_bpv": weighted([{**row, "total_bytes": row["c1_total_bytes"]} for row in rows])},
        },
        "c0_minus_g0_bpv": mean(c0_bpv) - mean(g0),
        "c0_minus_b0_bpv": mean(c0_bpv) - mean(b0),
        "c1_minus_c0_patient_mean_bpv": mean(c1_delta),
        "c1_minus_c0_voxel_weighted_bpv": weighted([{**row, "total_bytes": row["c1_total_bytes"] - row["c0_total_bytes"]} for row in rows]),
        "c1_better_count": sum(delta < -1e-12 for delta in c1_delta),
        "c1_tie_count": sum(abs(delta) <= 1e-12 for delta in c1_delta),
        "c1_worse_count": sum(delta > 1e-12 for delta in c1_delta),
        "c1_minus_c0_p50_decode_seconds": statistics.median(float(row["c1_decode_seconds"]) - float(row["c0_decode_seconds"]) for row in rows),
        "c0_decode_seconds_p50": statistics.median(float(row["c0_decode_seconds"]) for row in rows),
        "c1_decode_seconds_p50": statistics.median(float(row["c1_decode_seconds"]) for row in rows),
        "spacing_bins": {},
        "case_deltas": [{"anonymous_id": row["anonymous_id"], "spacing_bin": row["spacing_bin"], "c1_minus_c0_bpv": row["c1_minus_c0_bpv"]} for row in rows],
        "segment_bytes_patient_mean": {
            "c0": {key: mean([float(row[f"c0_{key}"]) for row in rows]) for key in ("header_bytes", "anchor_bytes", "coarse_bytes", "rans_bytes", "bypass_bytes_ceil")},
            "c1": {key: mean([float(row[f"c1_{key}"]) for row in rows]) for key in ("header_bytes", "anchor_bytes", "coarse_bytes", "rans_bytes", "bypass_bytes_ceil")},
        },
        "timing_patient_mean": {
            "c0_encode_seconds": mean([float(row["c0_encode_seconds"]) for row in rows]),
            "c0_decode_seconds": mean([float(row["c0_decode_seconds"]) for row in rows]),
            "c1_encode_seconds": mean([float(row["c1_encode_seconds"]) for row in rows]),
            "c1_decode_seconds": mean([float(row["c1_decode_seconds"]) for row in rows]),
            "c0_encode_seconds_per_layer": mean([float(row["c0_encode_seconds_per_layer"]) for row in rows]),
            "c0_decode_seconds_per_layer": mean([float(row["c0_decode_seconds_per_layer"]) for row in rows]),
            "c1_encode_seconds_per_layer": mean([float(row["c1_encode_seconds_per_layer"]) for row in rows]),
            "c1_decode_seconds_per_layer": mean([float(row["c1_decode_seconds_per_layer"]) for row in rows]),
        },
        "source_hashes": {
            "case_metrics_p1a.csv": sha256_file(run / "case_metrics_p1a.csv"),
            "roundtrip_p1a.json": sha256_file(run / "roundtrip_p1a.json"),
        },
    }
    for bucket in ("<=1.25 mm", ">1.25-2.5 mm", ">2.5 mm"):
        bucket_rows = [row for row in rows if row["spacing_bin"] == bucket]
        summary["spacing_bins"][bucket] = {
            "count": len(bucket_rows),
            "c0_mean_bpv": mean([float(row["c0_bpv"]) for row in bucket_rows]) if bucket_rows else None,
            "c1_mean_bpv": mean([float(row["c1_bpv"]) for row in bucket_rows]) if bucket_rows else None,
            "b0_mean_bpv": mean([float(row["b0_bpv"]) for row in bucket_rows]) if bucket_rows else None,
            "g0_mean_bpv": mean([float(row["g0_bpv"]) for row in bucket_rows]) if bucket_rows else None,
        }
    (run / "summary_p1a.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
