"""Measure flat candidates and MED errors on the 12 frozen FLAIR validation cases."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from medlossless.flat_detector import is_flat_3d
from medlossless.polyphase import level_shapes, med_neighbors, neighbors, stage_positions
from medlossless.predictor import med_prediction


MAX_FALSE_POSITIVE_RATE = 0.0001
VALIDATION_COUNT = 12
GROUP = 8
LEVELS = 3


def validation_ids(split_path, cohort_path):
    with split_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ids = json.loads(cohort_path.read_text(encoding="utf-8"))["val_ids"]
    if len(ids) != VALIDATION_COUNT or len(set(ids)) != VALIDATION_COUNT:
        raise ValueError(f"expected {VALIDATION_COUNT} distinct validation IDs")
    for case_id in ids:
        labels = [row["split"] for row in rows if row["case_id"] == case_id]
        if labels != ["val"]:
            raise ValueError(f"{case_id} is not uniquely assigned to the frozen validation split")
    return ids


def analyze_volume(volume):
    """Count candidates in the non-anchor refinement stages of raw FLAIR."""
    layouts = [
        (level, stage, positions)
        for level, shape in reversed(list(enumerate(level_shapes(volume.shape[1:], LEVELS)[:-1])))
        for stage, positions in zip(("A", "B"), stage_positions(shape))
    ]
    counts = dict(
        voxels=int(volume.size), refinement_voxels=0,
        flat_2d=0, nonzero_med_2d=0, flat_3d=0, nonzero_med_3d=0,
    )
    for layer in range(len(volume)):
        if layer % GROUP == 0:
            continue
        current_slice, previous_slice = volume[layer], volume[layer - 1]
        for level, stage, positions in layouts:
            step = 1 << level
            current = current_slice[::step, ::step]
            previous = previous_slice[::step, ::step]
            values, valid = neighbors(current, positions, stage)
            prev_values, prev_valid = neighbors(previous, positions, stage)
            mask_2d = is_flat_3d(values, valid)
            mask_3d = is_flat_3d(values, valid, prev_values, prev_valid)

            # The source center is read only after the causal masks are built.
            # Computing MED for 2D candidates covers the 3D subset as well.
            candidates = positions[mask_2d]
            prediction = med_prediction(*med_neighbors(current, candidates, stage))
            nonzero = current[candidates[:, 0], candidates[:, 1]] != prediction

            counts["refinement_voxels"] += len(positions)
            counts["flat_2d"] += len(candidates)
            counts["nonzero_med_2d"] += int(np.count_nonzero(nonzero))
            counts["flat_3d"] += int(np.count_nonzero(mask_3d))
            counts["nonzero_med_3d"] += int(np.count_nonzero(nonzero & mask_3d[mask_2d]))
    return counts


def rates(counts):
    result = {}
    for mode in ("2d", "3d"):
        flat = counts[f"flat_{mode}"]
        nonzero = counts[f"nonzero_med_{mode}"]
        result[f"flat_{mode}_fraction_of_volume"] = flat / counts["voxels"]
        result[f"flat_{mode}_fraction_of_refinement"] = (
            flat / counts["refinement_voxels"] if counts["refinement_voxels"] else None
        )
        result[f"nonzero_med_{mode}_fraction_of_flat"] = nonzero / flat if flat else None
        result[f"zero_med_{mode}_fraction_of_flat"] = (flat - nonzero) / flat if flat else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    split_path = ROOT / "medlossless" / "split_frozen_mri.csv"
    cohort_path = ROOT / "medlossless" / "mri_train_ids.json"
    ids = validation_ids(split_path, cohort_path)
    cases = []
    for case_id in ids:
        path = args.cache_dir / f"{case_id}_flair.npy"
        volume = np.load(path, mmap_mode="r", allow_pickle=False)
        counts = analyze_volume(volume)
        case_rates = rates(counts)
        cases.append(dict(case_id=case_id, shape=list(volume.shape), **counts, **case_rates))
        print(
            f"{len(cases)}/{len(ids)} {case_id}: 3D candidates {counts['flat_3d']:,}, "
            f"nonzero MED {counts['nonzero_med_3d']:,}",
            flush=True,
        )

    totals = {key: sum(case[key] for case in cases) for key in counts}
    overall_rates = rates(totals)
    error = overall_rates["nonzero_med_3d_fraction_of_flat"]
    coverage = overall_rates["flat_3d_fraction_of_volume"]
    if error is not None and error > MAX_FALSE_POSITIVE_RATE:
        decision = "stop_false_positives"
    elif coverage < 0.35:
        decision = "reassess_coverage"
    else:
        decision = "proceed"

    result = dict(
        validation_case_ids=ids,
        split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest(),
        test_pixels_read=False,
        group=GROUP,
        levels=LEVELS,
        target="raw FLAIR; previous raw FLAIR used for the 3D mask only",
        max_nonzero_med_fraction_of_flat_3d=MAX_FALSE_POSITIVE_RATE,
        decision=decision,
        counts=totals,
        rates=overall_rates,
        cases=cases,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{decision}: 3D coverage {coverage:.6%}, nonzero MED fraction {error}")


if __name__ == "__main__":
    main()
