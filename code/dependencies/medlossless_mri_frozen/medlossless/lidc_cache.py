"""Write and verify memmap-readable cached LIDC-IDRI volumes."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .dicom_ct import read_ct
from .lidc_split import read_csv

MANIFEST_COLUMNS = (
    "anonymous_id", "split", "SeriesInstanceUID", "shape", "dtype", "BitsStored",
    "PixelRepresentation", "min", "max", "spacing_median_mm", "spacing_bin", "manufacturer",
    "pixel_sha256", "status", "reason",
)


def _hash_memmap(array):
    digest = hashlib.sha256()
    flat = array.reshape(-1)
    step = max(1, 8 * 1024 * 1024 // array.dtype.itemsize)
    for start in range(0, flat.size, step):
        digest.update(np.asarray(flat[start:start + step]).tobytes())
    return digest.hexdigest()


def cache_cohort(run_dir, data_root):
    """Cache the frozen cohort, then verify every cache hash through np.load mmap."""
    run_dir = Path(run_dir)
    data_root = Path(data_root)
    cache_dir = data_root / "cache_ct"
    cache_dir.mkdir(parents=True, exist_ok=True)
    selection = read_csv(run_dir / "cohort_selection.csv")
    if not selection:
        raise ValueError("cohort_selection.csv is empty")
    if (run_dir / "cohort_manifest.csv").exists() or (run_dir / "id_map_PRIVATE.csv").exists():
        raise FileExistsError("cohort manifest already exists")
    rows = []
    private_rows = []
    for index, selected in enumerate(selection, 1):
        anonymous_id = f"CT{index:04d}"
        case_dir = data_root / "LIDC-IDRI" / selected["PatientID"]
        pixels, geometry, audit = read_ct(case_dir, selected["SeriesInstanceUID"])
        if pixels is None:
            raise RuntimeError(f"selected cohort case became invalid: {selected['PatientID']}")
        entry = next(item for item in audit["series"] if item["series_key"] == audit["selected_series"])
        source_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
        npy_path = cache_dir / f"{anonymous_id}.npy"
        json_path = cache_dir / f"{anonymous_id}.json"
        temp_path = cache_dir / f".{anonymous_id}.npy.tmp"
        with temp_path.open("wb") as handle:
            np.save(handle, pixels, allow_pickle=False)
        os.replace(temp_path, npy_path)
        metadata = {
            "anonymous_id": anonymous_id,
            "split": selected["split"],
            "SeriesInstanceUID": selected["SeriesInstanceUID"],
            "shape": list(pixels.shape),
            "dtype": pixels.dtype.str,
            "bits_stored": int(entry["bits_stored"]),
            "pixel_representation": int(entry["PixelRepresentation"]),
            "pixel_range": [int(pixels.min()), int(pixels.max())],
            "pixel_sha256": source_hash,
            "manufacturer": entry.get("manufacturer", ""),
            "spacing_median_mm": float(selected["spacing_median_mm"]),
            "spacing_bin": selected["spacing_bin"],
            "geometry": geometry,
        }
        json_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        mapped = np.load(npy_path, mmap_mode="r", allow_pickle=False)
        cached_hash = _hash_memmap(mapped)
        if cached_hash != source_hash or mapped.shape != pixels.shape or mapped.dtype != pixels.dtype:
            raise RuntimeError(f"cache hash mismatch for {anonymous_id}")
        rows.append({
            "anonymous_id": anonymous_id,
            "split": selected["split"],
            "SeriesInstanceUID": selected["SeriesInstanceUID"],
            "shape": "x".join(str(value) for value in pixels.shape),
            "dtype": pixels.dtype.str,
            "BitsStored": entry["bits_stored"],
            "PixelRepresentation": entry["PixelRepresentation"],
            "min": int(pixels.min()),
            "max": int(pixels.max()),
            "spacing_median_mm": selected["spacing_median_mm"],
            "spacing_bin": selected["spacing_bin"],
            "manufacturer": entry.get("manufacturer", ""),
            "pixel_sha256": cached_hash,
            "status": "included",
            "reason": "accepted audited series selected with seed 42",
        })
        private_rows.append({"anonymous_id": anonymous_id, "PatientID": selected["PatientID"],
                             "SeriesInstanceUID": selected["SeriesInstanceUID"]})
    with (run_dir / "cohort_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (run_dir / "id_map_PRIVATE.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("anonymous_id", "PatientID", "SeriesInstanceUID"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(private_rows)
    summary = {"cached_cases": len(rows), "cache_dir": str(cache_dir), "hash_verified": True}
    (run_dir / "cache_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(cache_cohort(args.run_dir, args.data_root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()