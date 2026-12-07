"""Audit a shared T1-derived mask on the frozen MRI validation cohort."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_flat_ratio import GROUP, LEVELS, ROOT, validation_ids
from medlossless.brain_mask import extract_brain_mask, rle_decode_mask, rle_encode_mask
from medlossless.flat_detector import is_flat_3d
from medlossless.polyphase import level_shapes, neighbors, stage_positions


SEQUENCES = ("t1", "t2", "flair")
MIN_BACKGROUND = 0.35
STOP_BACKGROUND = 0.30


def background_metrics(volume, background):
    pixels = volume[background]
    return dict(
        minimum=int(pixels.min()) if pixels.size else None,
        maximum=int(pixels.max()) if pixels.size else None,
        nonzero=int(np.count_nonzero(pixels)),
    )


def foreground_flat_counts(flair, foreground):
    layouts = [
        (1 << level, stage, positions)
        for level, shape in enumerate(level_shapes(flair.shape[1:], LEVELS)[:-1])
        for stage, positions in zip(("A", "B"), stage_positions(shape))
    ]
    eligible = flat = 0
    for layer in range(1, flair.shape[0]):
        if layer % GROUP == 0:
            continue
        for stride, stage, positions in layouts:
            mask = foreground[layer, ::stride, ::stride]
            inside = positions[mask[positions[:, 0], positions[:, 1]]]
            if not len(inside):
                continue
            current = flair[layer, ::stride, ::stride]
            previous = flair[layer - 1, ::stride, ::stride]
            values, valid = neighbors(current, inside, stage)
            prev_values, prev_valid = neighbors(previous, inside, stage)
            eligible += len(inside)
            flat += int(np.count_nonzero(is_flat_3d(values, valid, prev_values, prev_valid)))
    return eligible, flat


def summarize(cases):
    sequences = {}
    for sequence in SEQUENCES:
        metrics = [case["background_by_sequence"][sequence] for case in cases]
        sequences[sequence] = dict(
            minimum=min((value["minimum"] for value in metrics if value["minimum"] is not None), default=None),
            maximum=max((value["maximum"] for value in metrics if value["maximum"] is not None), default=None),
            nonzero=sum(value["nonzero"] for value in metrics),
        )
    totals = {
        field: sum(case[field] for case in cases)
        for field in ("voxels", "background_voxels", "foreground_voxels", "eligible_foreground_voxels",
                      "foreground_flair_flat_3d_voxels", "mask_rle_bytes")
    }
    flat = totals["foreground_flair_flat_3d_voxels"]
    eligible = totals["eligible_foreground_voxels"]
    foreground = totals["foreground_voxels"]
    return dict(
        **totals, background_by_sequence=sequences,
        background_fraction=totals["background_voxels"] / totals["voxels"],
        flat_3d_fraction_of_eligible_foreground=flat / eligible if eligible else None,
        flat_3d_fraction_of_all_foreground=flat / foreground if foreground else None,
    )


def audit_threshold(cache, ids, ratio):
    cases = []
    for case_id in ids:
        volumes = {
            seq: np.load(cache / f"{case_id}_{seq}.npy", mmap_mode="r", allow_pickle=False)
            for seq in SEQUENCES
        }
        t1 = volumes["t1"]
        if any(volume.shape != t1.shape or volume.dtype.kind not in "iu" for volume in volumes.values()):
            raise ValueError(f"{case_id}: expected registered integer volumes of matching shape")
        foreground = extract_brain_mask(t1, ratio)
        background = ~foreground
        rle = rle_encode_mask(foreground)
        if not np.array_equal(rle_decode_mask(rle, t1.shape), foreground):
            raise RuntimeError(f"{case_id}: mask RLE round trip changed a value")
        eligible, flat = foreground_flat_counts(volumes["flair"], foreground)
        case = dict(
            case_id=case_id, shape=list(t1.shape), t1_max=int(t1.max()), voxels=int(t1.size),
            background_voxels=int(background.sum()), foreground_voxels=int(foreground.sum()),
            eligible_foreground_voxels=eligible, foreground_flair_flat_3d_voxels=flat, mask_rle_bytes=len(rle),
            background_by_sequence={seq: background_metrics(volume, background) for seq, volume in volumes.items()},
        )
        cases.append(case)
        print(f"{ratio:.2%} {case_id}: background {case['background_voxels'] / t1.size:.2%}, "
              f"FLAIR nonzero background {case['background_by_sequence']['flair']['nonzero']:,}", flush=True)

    totals = summarize(cases)
    all_zero = all(value["nonzero"] == 0 for value in totals["background_by_sequence"].values())
    coverage = totals["background_fraction"]
    return dict(
        threshold_ratio=ratio, all_sequences_zero_in_background=all_zero,
        passes=all_zero and coverage >= MIN_BACKGROUND,
        triggers_coverage_stop=coverage < STOP_BACKGROUND, totals=totals, cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs_flat/mask_safety_analysis.json")
    args = parser.parse_args()

    split = ROOT / "medlossless/split_frozen_mri.csv"
    ids = validation_ids(split, ROOT / "medlossless/mri_train_ids.json")
    attempts = [audit_threshold(args.cache_dir, ids, 0.02)]
    if not attempts[-1]["passes"]:
        # For nonnegative ratios the background grows with the threshold.
        # Any nonzero pixel excluded at zero is also excluded at higher ratios.
        attempts.append(audit_threshold(args.cache_dir, ids, 0.0))
    last = attempts[-1]
    result = dict(
        validation_case_ids=ids, split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),
        test_pixels_read=False, min_background_fraction=MIN_BACKGROUND, stop_background_fraction=STOP_BACKGROUND,
        group=GROUP, levels=LEVELS, decision="proceed" if last["passes"] else "stop",
        selected_threshold_ratio=last["threshold_ratio"] if last["passes"] else None, attempts=attempts,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Mask safety decision: {result['decision']}", flush=True)


if __name__ == "__main__":
    main()
