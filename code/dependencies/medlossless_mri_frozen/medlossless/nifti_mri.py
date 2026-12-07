"""BraTS MRI discovery, header audit, frozen split, and memmap caching.

The module deliberately keeps the test split out of pixel reads once the split
has been frozen.  Header-only discovery is safe for every case.  Pixel audits
and cache creation are restricted to train and validation IDs supplied by the
frozen CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import nibabel as nib
import numpy as np


SEQUENCES = ("t1", "t2", "flair")
ALL_SEQUENCES = ("t1", "t1ce", "t2", "flair", "seg")
EXPECTED_SHAPE = (240, 240, 155)


class MRIError(ValueError):
    """Invalid or unsafe MRI input."""


class NonIdentityScalingError(MRIError):
    """A NIfTI header has a non-identity storage scale."""


@dataclass(frozen=True)
class SequenceAudit:
    sequence: str
    path: str
    shape: tuple[int, ...]
    dtype: str
    slope: str
    intercept: str
    minimum: int | None
    maximum: int | None
    range_width: int | None
    affine_sha256: str
    pixel_sha256: str | None


@dataclass(frozen=True)
class CaseAudit:
    case_id: str
    split: str
    accepted: bool
    reasons: tuple[str, ...]
    sequences: tuple[SequenceAudit, ...]


def case_id_from_name(name: str) -> str:
    stem = Path(name).name
    if stem.endswith(".nii.gz"):
        stem = stem[:-7]
    for sequence in ALL_SEQUENCES:
        suffix = f"_{sequence}"
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    raise MRIError(f"cannot derive BraTS case ID from {name}")


def discover_cases(root: str | Path) -> dict[str, dict[str, Path]]:
    """Discover all cases and only expose the three task sequences."""
    root = Path(root)
    found: dict[str, dict[str, Path]] = {}
    for path in sorted(root.glob("*_*.nii.gz")):
        try:
            case_id = case_id_from_name(path.name)
        except MRIError:
            continue
        sequence = path.name[:-7].rsplit("_", 1)[-1]
        if sequence in SEQUENCES:
            found.setdefault(case_id, {})[sequence] = path
    return dict(sorted(found.items()))


def _scale_value(value: object, default: float) -> float:
    value = float(value)
    return default if not math.isfinite(value) else value


def _scale_strings(header) -> tuple[str, str, float, float]:
    slope = _scale_value(header["scl_slope"], 1.0)
    intercept = _scale_value(header["scl_inter"], 0.0)
    return repr(slope), repr(intercept), slope, intercept


def _unscaled_data(image: nib.Nifti1Image) -> np.ndarray:
    dataobj = image.dataobj
    if hasattr(dataobj, "get_unscaled"):
        values = dataobj.get_unscaled()
    else:
        values = np.asanyarray(dataobj)
    return np.asanyarray(values)


def _canonical_bytes(array: np.ndarray) -> bytes:
    value = np.asarray(array)
    little = value.astype(value.dtype.newbyteorder("<"), copy=False)
    return np.ascontiguousarray(little).tobytes()


def pixel_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(_canonical_bytes(array)).hexdigest()


def affine_sha256(affine: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(affine, dtype="<f8").tobytes()).hexdigest()


def read_sequence(path: str | Path, *, read_pixels: bool = True, enforce_integer: bool = True) -> tuple[nib.Nifti1Image, np.ndarray | None, SequenceAudit]:
    """Read one sequence and enforce integer storage with identity scaling."""
    image = nib.load(str(path), mmap="r")
    slope_text, intercept_text, slope, intercept = _scale_strings(image.header)
    if slope != 1.0 or intercept != 0.0:
        raise NonIdentityScalingError(
            f"{path} has non-identity scl_slope/scl_inter {slope_text}/{intercept_text}"
        )
    dtype = np.dtype(image.header.get_data_dtype())
    if enforce_integer and dtype.kind not in "iu":
        raise MRIError(f"{path} storage dtype {dtype} is not integer")
    values = _unscaled_data(image) if read_pixels else None
    minimum = maximum = None
    digest = None
    if values is not None:
        if enforce_integer and values.dtype.kind not in "iu":
            raise MRIError(f"{path} unscaled dtype {values.dtype} is not integer")
        if values.size:
            minimum, maximum = int(values.min()), int(values.max())
        digest = pixel_sha256(values)
    audit = SequenceAudit(
        sequence=Path(path).name[:-7].rsplit("_", 1)[-1],
        path=str(path), shape=tuple(int(x) for x in image.shape), dtype=dtype.str,
        slope=slope_text, intercept=intercept_text, minimum=minimum, maximum=maximum,
        range_width=None if minimum is None else maximum - minimum,
        affine_sha256=affine_sha256(image.affine), pixel_sha256=digest,
    )
    return image, values, audit


def audit_case(case_id: str, paths: Mapping[str, Path], split: str = "unknown", *, read_pixels: bool = True) -> CaseAudit:
    reasons: list[str] = []
    records: list[SequenceAudit] = []
    images = []
    for sequence in SEQUENCES:
        path = paths.get(sequence)
        if path is None:
            reasons.append(f"missing_{sequence}")
            continue
        try:
            image, _, record = read_sequence(path, read_pixels=read_pixels)
        except NonIdentityScalingError:
            raise
        except MRIError as exc:
            reasons.append(str(exc))
            continue
        records.append(record)
        images.append(image)
        if tuple(image.shape) != EXPECTED_SHAPE:
            reasons.append(f"shape_{sequence}_{tuple(image.shape)}")
    if len(images) == len(SEQUENCES):
        reference = images[0]
        for sequence, image in zip(SEQUENCES[1:], images[1:]):
            if image.shape != reference.shape:
                reasons.append(f"shape_mismatch_{sequence}")
            if not np.allclose(image.affine, reference.affine, rtol=0.0, atol=1e-5):
                reasons.append(f"affine_mismatch_{sequence}")
    return CaseAudit(case_id, split, not reasons, tuple(reasons), tuple(records))


def _bucket_edges(widths: Sequence[int]) -> tuple[float, float]:
    if not widths:
        raise MRIError("cannot build stratification buckets from an empty set")
    return tuple(float(x) for x in np.quantile(np.asarray(widths, dtype=np.float64), (1 / 3, 2 / 3)))


def _bucket(width: int, edges: tuple[float, float]) -> int:
    return int(width > edges[0]) + int(width > edges[1])


def _allocate_grouped(ids: Sequence[str], buckets: Mapping[str, int], target: int, rng: np.random.Generator) -> tuple[list[str], list[str]]:
    grouped: dict[int, list[str]] = {0: [], 1: [], 2: []}
    for case_id in ids:
        grouped[buckets[case_id]].append(case_id)
    for values in grouped.values():
        rng.shuffle(values)
    raw = {bucket: target * len(values) / max(1, len(ids)) for bucket, values in grouped.items()}
    take = {bucket: min(len(grouped[bucket]), int(math.floor(raw[bucket]))) for bucket in grouped}
    remaining = target - sum(take.values())
    order = sorted(grouped, key=lambda bucket: raw[bucket] - take[bucket], reverse=True)
    for bucket in order:
        if remaining and take[bucket] < len(grouped[bucket]):
            take[bucket] += 1
            remaining -= 1
    selected = [case_id for bucket in grouped for case_id in grouped[bucket][: take[bucket]]]
    rest = [case_id for bucket in grouped for case_id in grouped[bucket][take[bucket] :]]
    rng.shuffle(selected)
    rng.shuffle(rest)
    return selected, rest


def freeze_split(root: str | Path, output_csv: str | Path, *, seed: int = 42, test_ids: Iterable[str] = ()) -> list[dict[str, object]]:
    """Freeze a deterministic split without reading pixels from test IDs.

    Test IDs are selected by seeded ID shuffle before any pixel access.  T1
    range widths are then read only for train/validation candidates and used to
    stratify those two splits.
    """
    cases = discover_cases(root)
    if not cases:
        raise MRIError(f"no BraTS cases found below {root}")
    rng = np.random.default_rng(seed)
    all_ids = list(cases)
    requested_test = set(test_ids)
    unknown = requested_test - set(all_ids)
    if unknown:
        raise MRIError(f"unknown test IDs: {sorted(unknown)}")
    shuffled = all_ids.copy()
    rng.shuffle(shuffled)
    if requested_test:
        frozen_test = [case_id for case_id in shuffled if case_id in requested_test]
    else:
        frozen_test = shuffled[: max(1, int(round(len(shuffled) * 0.1)))]
    candidate_ids = [case_id for case_id in all_ids if case_id not in set(frozen_test)]
    widths: dict[str, int] = {}
    for case_id in candidate_ids:
        _, values, record = read_sequence(cases[case_id]["t1"], read_pixels=True, enforce_integer=False)
        if values is None or record.range_width is None:
            raise MRIError(f"missing T1 range width for {case_id}")
        widths[case_id] = record.range_width
    edges = _bucket_edges(list(widths.values()))
    buckets = {case_id: _bucket(width, edges) for case_id, width in widths.items()}
    train_target = int(round(len(all_ids) * 0.8))
    train_ids, validation_ids = _allocate_grouped(candidate_ids, buckets, min(train_target, len(candidate_ids)), rng)
    split_by_id = {case_id: "train" for case_id in train_ids}
    split_by_id.update({case_id: "val" for case_id in validation_ids})
    split_by_id.update({case_id: "test" for case_id in frozen_test})
    rows = []
    for case_id in all_ids:
        rows.append({
            "case_id": case_id, "split": split_by_id[case_id],
            "strat_bucket": "test" if case_id in set(frozen_test) else str(buckets[case_id]),
            "t1_range_width": "" if case_id in set(frozen_test) else str(widths[case_id]),
            "seed": seed, "test_pixels_read": "0",
        })
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def split_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_frozen_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def cache_case(case_id: str, paths: Mapping[str, Path], cache_root: str | Path) -> list[SequenceAudit]:
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    audits = []
    reference_affine = None
    for sequence in SEQUENCES:
        image, values, audit = read_sequence(paths[sequence], read_pixels=True)
        if values is None:
            raise MRIError(f"no pixels loaded for {case_id} {sequence}")
        if reference_affine is None:
            reference_affine = image.affine
        elif not np.allclose(reference_affine, image.affine, rtol=0.0, atol=1e-5):
            raise MRIError(f"affine mismatch while caching {case_id}")
        target = cache_root / f"{case_id}_{sequence}.npy"
        mapped = np.lib.format.open_memmap(target, mode="w+", dtype=values.dtype, shape=(values.shape[2], values.shape[1], values.shape[0]))
        mapped[:] = np.asarray(values).transpose(2, 1, 0)
        mapped.flush()
        del mapped
        meta = {
            "case_id": case_id, "sequence": sequence, "shape_zyx": list(values.transpose(2, 1, 0).shape),
            "source_shape_xyz": list(values.shape), "dtype": values.dtype.str,
            "affine": np.asarray(image.affine).tolist(), "header": {"scl_slope": audit.slope, "scl_inter": audit.intercept},
            "pixel_sha256": audit.pixel_sha256,
        }
        (cache_root / f"{case_id}_{sequence}.json").write_text(json.dumps(meta, sort_keys=True, indent=2), encoding="utf-8")
        check = np.load(target, mmap_mode="r")
        digest = pixel_sha256(np.asarray(check).transpose(2, 1, 0))
        if digest != audit.pixel_sha256:
            raise MRIError(f"memmap pixel hash mismatch for {case_id} {sequence}")
        audits.append(audit)
    return audits


def audit_rows(root: str | Path, rows: Sequence[Mapping[str, str]], *, allowed_splits: set[str] = {"train", "val"}) -> list[CaseAudit]:
    cases = discover_cases(root)
    result = []
    for row in rows:
        if row["split"] not in allowed_splits:
            continue
        case_id = row["case_id"]
        result.append(audit_case(case_id, cases[case_id], row["split"], read_pixels=True))
    return result


def _cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--split-csv", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-id", action="append", default=[])
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    args = parser.parse_args()
    split_csv = args.split_csv or args.root / "split_frozen_mri.csv"
    if not split_csv.exists():
        rows = freeze_split(args.root, split_csv, seed=args.seed, test_ids=args.test_id)
    else:
        rows = read_frozen_rows(split_csv)
    selected = [row for row in rows if row["split"] in {"train", "val"}]
    if args.limit_train or args.limit_val:
        selected = [row for row in selected if (row["split"] == "train" and args.limit_train and int(row["case_id"].split("_")[-1]) >= 0) or (row["split"] == "val" and args.limit_val)]
        selected = [row for row in selected if row["split"] == "train"][: args.limit_train] + [row for row in selected if row["split"] == "val"][: args.limit_val]
    audits = audit_rows(args.root, selected)
    rejected = [item for item in audits if not item.accepted]
    if rejected:
        raise SystemExit(json.dumps([asdict(item) for item in rejected[:3]], indent=2))
    if args.cache_root:
        cases = discover_cases(args.root)
        for item in selected:
            cache_case(item["case_id"], cases[item["case_id"]], args.cache_root)
    print(json.dumps({"cases": len(audits), "accepted": len(audits) - len(rejected), "split_sha256": split_sha256(split_csv)}, indent=2))


if __name__ == "__main__":
    _cli()
