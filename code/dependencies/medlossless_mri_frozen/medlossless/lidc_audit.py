"""Audit the downloaded LIDC-IDRI train and validation series."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .dicom_ct import read_ct
from .lidc_split import read_csv


SPACING_BINS = ("<=1.25 mm", ">1.25-2.5 mm", ">2.5 mm")


def _spacing_bin(value):
    if value <= 1.25:
        return SPACING_BINS[0]
    if value <= 2.5:
        return SPACING_BINS[1]
    return SPACING_BINS[2]


def _record(row, case_dir):
    pixels, geometry, audit = read_ct(case_dir, row["SeriesInstanceUID"])
    record = {
        "PatientID": row["PatientID"],
        "split": row["split"],
        "SeriesInstanceUID": row["SeriesInstanceUID"],
        "expected_image_count": int(row["ImageCount"]),
        "audit": audit,
    }
    if pixels is None:
        selected = next((item for item in audit["series"] if item.get("status") == "rejected"), None)
        record["status"] = "rejected"
        record["reason"] = selected.get("reason", "no acceptable CT series") if selected else "no acceptable CT series"
        return record
    selected = next(item for item in audit["series"] if item["series_key"] == audit["selected_series"])
    gaps = np.asarray(selected.get("gaps_mm", []), dtype=np.float64)
    spacing = float(np.median(gaps)) if gaps.size else 0.0
    record.update({
        "status": "accepted",
        "shape": list(pixels.shape),
        "dtype": pixels.dtype.str,
        "bits_stored": int(selected["bits_stored"]),
        "pixel_representation": int(selected["PixelRepresentation"]),
        "pixel_range": [int(pixels.min()), int(pixels.max())],
        "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "coverage_mm": float(selected["coverage_mm"]),
        "gaps_mm": gaps.tolist(),
        "spacing_median_mm": spacing,
        "spacing_bin": _spacing_bin(spacing),
        "manufacturer": selected.get("manufacturer", ""),
        "geometry": geometry,
    })
    return record


def audit_downloads(run_dir, data_root):
    """Audit every downloaded selection and write deterministic JSON reports."""
    run_dir = Path(run_dir)
    data_root = Path(data_root)
    rows = read_csv(run_dir / "download_selection.csv")
    if any(row["split"] not in {"train", "val"} for row in rows):
        raise ValueError("download selection contains a test patient")
    records = []
    for row in rows:
        case_dir = data_root / "LIDC-IDRI" / row["PatientID"]
        records.append(_record(row, case_dir))
    reasons = Counter(record["reason"] for record in records if record["status"] != "accepted")
    accepted = [record for record in records if record["status"] == "accepted"]
    summary = {
        "selection_series": len(records),
        "selection_patients": len({record["PatientID"] for record in records}),
        "accepted_series": len(accepted),
        "accepted_patients": len({record["PatientID"] for record in accepted}),
        "rejected_series": len(records) - len(accepted),
        "accepted_rate": len(accepted) / len(records) if records else 0.0,
        "rejection_reasons": dict(sorted(reasons.items())),
        "rejection_reason_samples": {
            reason: [record["SeriesInstanceUID"] for record in records
                     if record.get("reason") == reason][:3]
            for reason in sorted(reasons)
        },
        "bits_stored": dict(sorted(Counter(str(record["bits_stored"]) for record in accepted).items())),
        "pixel_representation": dict(sorted(Counter(str(record["pixel_representation"]) for record in accepted).items())),
        "spacing_bins_mm": dict((name, sum(record["spacing_bin"] == name for record in accepted))
                                 for name in SPACING_BINS),
        "manufacturer": dict(sorted(Counter(record["manufacturer"] for record in accepted).items())),
        "value_domain": {
            "min": min((record["pixel_range"][0] for record in accepted), default=None),
            "max": max((record["pixel_range"][1] for record in accepted), default=None),
            "per_series": [
                {"SeriesInstanceUID": record["SeriesInstanceUID"], "min": record["pixel_range"][0],
                 "max": record["pixel_range"][1]}
                for record in accepted
            ],
        },
    }
    (run_dir / "audit_series.json").write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "data_audit_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_downloads(args.run_dir, args.data_root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()