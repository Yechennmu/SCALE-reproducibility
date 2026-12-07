"""Freeze a patient-level LIDC-IDRI split using only TCIA metadata."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re


COLLECTION = "LIDC-IDRI"
SEED = 42
SPLITS = ("train", "val", "test")
WEIGHTS = (70, 15, 15)
STRATA = ("low", "middle", "high")
SPLIT_COLUMNS = ("PatientID", "split", "stratum_proxy", "n_ct_series")
SERIES_COLUMNS = (
    "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "ImageCount",
    "SeriesDescription", "Manufacturer", "Modality", "Collection", "FileSize",
)
PATIENT_ID = re.compile(r"LIDC-IDRI-[0-9]+\Z")
DICOM_UID = re.compile(r"[0-9]+(?:\.[0-9]+)+\Z")


def csv_bytes(rows, columns):
    """Serialize deterministic UTF-8 CSV bytes on both Windows and Linux."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def read_csv(path):
    """Read the CSV with a UTF-8 BOM accepted on input only."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize_series(rows, details):
    """Join public getSeries and getSeriesMetadata results by series UID."""
    description = {}
    for row in details:
        uid = row["SeriesInstanceUID"]
        if uid in description:
            raise ValueError(f"duplicate detail series UID: {uid}")
        description[uid] = row["SeriesDescription"]
    result = []
    seen = set()
    for row in rows:
        patient = row["PatientID"]
        uid = row["SeriesInstanceUID"]
        if row["Modality"] != "CT" or row["Collection"] != COLLECTION:
            raise ValueError(f"unexpected collection or modality: {uid}")
        if not PATIENT_ID.fullmatch(patient) or not DICOM_UID.fullmatch(uid):
            raise ValueError(f"invalid patient ID or series UID: {patient}, {uid}")
        if not DICOM_UID.fullmatch(row["StudyInstanceUID"]) or uid in seen:
            raise ValueError(f"invalid study UID or duplicate series UID: {uid}")
        if type(row["ImageCount"]) is not int or row["ImageCount"] < 1:
            raise ValueError(f"invalid ImageCount: {uid}")
        if uid not in description:
            raise ValueError(f"missing metadata detail for series UID: {uid}")
        seen.add(uid)
        record = {column: row.get(column, "") for column in SERIES_COLUMNS}
        record["SeriesDescription"] = description[uid]
        result.append(record)
    if not result or seen != description.keys():
        raise ValueError("series detail UIDs do not match the CT inventory")
    return sorted(result, key=lambda row: (row["PatientID"], row["SeriesInstanceUID"]))


def frozen_rows(series):
    """Stratify by empirical terciles of each patient's longest CT ImageCount."""
    counts = defaultdict(list)
    for row in series:
        counts[row["PatientID"]].append(int(row["ImageCount"]))
    longest = sorted(max(values) for values in counts.values())
    if len(longest) < 3:
        raise ValueError("at least three patients are required")
    first, second = ((len(longest) * part + 2) // 3 - 1 for part in (1, 2))
    cutoffs = (longest[first], longest[second])
    buckets = defaultdict(list)
    for patient, sizes in sorted(counts.items()):
        maximum = max(sizes)
        index = sum(maximum > cutoff for cutoff in cutoffs)
        buckets[STRATA[index]].append(patient)
    rng = random.Random(SEED)
    result = []
    for bucket in STRATA:
        patients = buckets[bucket]
        rng.shuffle(patients)
        quotients = [divmod(len(patients) * weight, 100) for weight in WEIGHTS]
        allocations = [whole for whole, _ in quotients]
        order = sorted(range(len(SPLITS)), key=lambda index: -quotients[index][1])
        for index in order[:len(patients) - sum(allocations)]:
            allocations[index] += 1
        start = 0
        for split, allocation in zip(SPLITS, allocations, strict=True):
            for patient in patients[start:start + allocation]:
                result.append(dict(PatientID=patient, split=split, stratum_proxy=bucket,
                                   n_ct_series=len(counts[patient])))
            start += allocation
    return sorted(result, key=lambda row: row["PatientID"]), cutoffs


def verify_split(run):
    """Reject edited splits before choosing or touching any pixel series."""
    path = run / "split_frozen.csv"
    expected = (run / "split_frozen.sha256").read_text(encoding="ascii").split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("split_frozen.csv SHA-256 mismatch; refusing to continue")
    return read_csv(path)


def freeze(run):
    """Write the validated metadata, split, and proxy summary exactly once."""
    paths = [run / name for name in (
        "lidc_series_metadata.csv", "split_frozen.csv", "split_frozen.sha256", "split_summary.json",
    )]
    if any(path.exists() for path in paths):
        raise FileExistsError("metadata or frozen split already exists; refusing to overwrite")
    rows = json.loads((run / "lidc_series_response.json").read_bytes())
    series = normalize_series(rows, read_csv(run / "lidc_series_detail_response.csv"))
    split, cutoffs = frozen_rows(series)
    split_bytes = csv_bytes(split, SPLIT_COLUMNS)
    digest = hashlib.sha256(split_bytes).hexdigest()
    summary = {
        "collection": COLLECTION, "modality": "CT", "seed": SEED,
        "stratum_proxy": "Longest CT series ImageCount per patient; not measured slice spacing",
        "tercile_upper_bounds": cutoffs, "rounding": "Largest remainder within each stratum",
        "missing_series_descriptions": sum(not row["SeriesDescription"] for row in series),
        "series_count": len(series), "patient_count": len(split), "split_sha256": digest,
        "distribution": {
            name: dict(Counter(row["stratum_proxy"] for row in split if row["split"] == name))
            for name in SPLITS
        },
    }
    payloads = [csv_bytes(series, SERIES_COLUMNS), split_bytes,
                f"{digest}  split_frozen.csv\n".encode("ascii"),
                (json.dumps(summary, indent=2) + "\n").encode("utf-8")]
    for path, payload in zip(paths, payloads, strict=True):
        with path.open("xb") as handle:
            handle.write(payload)
    return summary


def main():
    """Freeze a local TCIA inventory without downloading pixels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(freeze(args.run_dir), indent=2), flush=True)


if __name__ == "__main__":
    main()
