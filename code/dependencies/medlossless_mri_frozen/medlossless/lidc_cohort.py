"""Freeze a small patient-level LIDC-IDRI cohort after pixel audit."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import random

from .lidc_split import csv_bytes

SEED = 42
COHORT_COLUMNS = (
    "PatientID", "split", "SeriesInstanceUID", "spacing_bin", "spacing_median_mm", "coverage_mm",
)


def _one_series_per_patient(records):
    selected = {}
    for record in records:
        if record.get("status") != "accepted":
            continue
        patient = record["PatientID"]
        current = selected.get(patient)
        key = (float(record["coverage_mm"]), record["SeriesInstanceUID"])
        if current is None or key > (float(current["coverage_mm"]), current["SeriesInstanceUID"]):
            selected[patient] = record
    return list(selected.values())


def _choose(records, split, count, rng):
    candidates = [record for record in records if record["split"] == split]
    if len(candidates) < count:
        raise ValueError(f"not enough accepted {split} patients: {len(candidates)} < {count}")
    groups = defaultdict(list)
    for record in sorted(candidates, key=lambda item: (item["spacing_bin"], item["PatientID"])):
        groups[record["spacing_bin"]].append(record)
    for values in groups.values():
        rng.shuffle(values)
    chosen = []
    for bucket in sorted(groups):
        if len(chosen) == count:
            break
        chosen.append(groups[bucket].pop())
    remaining = [record for values in groups.values() for record in values]
    rng.shuffle(remaining)
    chosen.extend(remaining[:count - len(chosen)])
    return sorted(chosen, key=lambda item: item["PatientID"])


def freeze_cohort(run_dir):
    """Write the deterministic 40-train/12-validation patient cohort."""
    run_dir = Path(run_dir)
    output = run_dir / "cohort_selection.csv"
    if output.exists():
        raise FileExistsError("cohort_selection.csv already exists")
    records = json.loads((run_dir / "audit_series.json").read_text(encoding="utf-8"))
    patients = _one_series_per_patient(records)
    rng = random.Random(SEED)
    chosen = _choose(patients, "train", 40, rng) + _choose(patients, "val", 12, rng)
    rows = [{column: record[column] for column in COHORT_COLUMNS} for record in chosen]
    output.write_bytes(csv_bytes(rows, COHORT_COLUMNS))
    summary = {
        "seed": SEED,
        "train_patients": sum(row["split"] == "train" for row in rows),
        "val_patients": sum(row["split"] == "val" for row in rows),
        "spacing_bins": {
            split: {bucket: sum(row["split"] == split and row["spacing_bin"] == bucket for row in rows)
                    for bucket in ("<=1.25 mm", ">1.25-2.5 mm", ">2.5 mm")}
            for split in ("train", "val")
        },
        "selection_rule": "one accepted series per patient, longest audited coverage, seed 42, one case per nonempty spacing bin before random fill",
    }
    (run_dir / "cohort_selection_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(freeze_cohort(args.run_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()