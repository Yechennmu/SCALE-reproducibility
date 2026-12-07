"""Measure MED and causal local contrast residual variance on active pixels."""

import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np

from verify_zero_flag import GROUP, LEVELS, frozen_validation, inputs
from medlossless.brain_mask import extract_and_smooth_brain_mask
from medlossless.flat_detector import is_flat_3d
from medlossless.local_contrast import contrast_radius, local_contrast_predict
from medlossless.polyphase import level_shapes, med_neighbors, neighbors, stage_positions
from medlossless.predictor import med_prediction


MIN_REDUCTION = 0.15


def moments(flair, t1, t2, mask):
    count = 0
    sums = np.zeros(2, dtype=np.float64)
    squares = np.zeros(2, dtype=np.float64)
    layouts = [(level, stage, positions)
               for level, shape in enumerate(level_shapes(flair.shape[1:], LEVELS)[:-1])
               for stage, positions in zip(("A", "B"), stage_positions(shape))]
    for layer in range(flair.shape[0]):
        if layer % GROUP == 0:
            continue
        for level, stage, positions in layouts:
            stride = 1 << level
            work = flair[layer, ::stride, ::stride]
            foreground = mask[layer, ::stride, ::stride]
            p = positions[foreground[positions[:, 0], positions[:, 1]]]
            p = p[~is_flat_3d(*neighbors(work, p, stage))]
            if not len(p):
                continue
            r, c = p.T
            target = work[r, c].astype(np.int64)
            med = med_prediction(*med_neighbors(work, p, stage))
            lc = local_contrast_predict(
                work, p, stage, t1[layer, ::stride, ::stride], t2[layer, ::stride, ::stride],
                radius=contrast_radius(level),
            )
            count += len(p)
            residuals = np.array([target - med, target - lc], dtype=np.float64)
            sums += residuals.sum(axis=1)
            squares += (residuals * residuals).sum(axis=1)
    return dict(active=count, residual_sums=sums.tolist(), squared_residual_sums=squares.tolist())


def statistics(row):
    n = row["active"]
    if not n:
        raise ValueError("no active pixels for local contrast comparison")
    med, lc = (sqrt(max(0.0, q / n - (s / n) ** 2))
               for s, q in zip(row["residual_sums"], row["squared_residual_sums"]))
    return dict(sigma_med=med, sigma_lc=lc, reduction=(med - lc) / med if med else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids, split_hash = frozen_validation()
    cases = []
    for case_id in ids:
        t1, t2, flair = inputs(args.cache_dir, case_id)
        row = moments(flair, t1, t2, extract_and_smooth_brain_mask(t1))
        rates = statistics(row)
        cases.append(dict(case_id=case_id, **row, **rates))
        print(f"{case_id} sigma MED {rates['sigma_med']:.3f}, LC {rates['sigma_lc']:.3f}", flush=True)
    combined = dict(
        active=sum(row["active"] for row in cases),
        residual_sums=np.sum([row["residual_sums"] for row in cases], axis=0).tolist(),
        squared_residual_sums=np.sum([row["squared_residual_sums"] for row in cases], axis=0).tolist(),
    )
    combined.update(statistics(combined))
    decision = "use_local_contrast" if combined["reduction"] >= MIN_REDUCTION else "zero_flags_only"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        decision=decision, min_reduction=MIN_REDUCTION, split_sha256=split_hash, test_pixels_read=False,
        validation_case_ids=ids, combined=combined, cases=cases,
    ), indent=2) + "\n", encoding="utf-8")
    print(f"{decision} {combined['reduction']:.3%}", flush=True)


if __name__ == "__main__":
    main()
