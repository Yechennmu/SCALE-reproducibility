"""Sweep T1 Rice scales on a fixed three-volume subset of the validation cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_flat_ratio import ROOT, validation_ids
from medlossless.brain_mask import extract_and_smooth_brain_mask
from medlossless.codec_mri_flat import _foreground_positions, _layout, load_checkpoint, phase_context
from medlossless.codec_mri_flatfinal import _active_prediction
from medlossless.rice_codec import rice_k_from_mad, t1_local_mad


SCALES = np.arange(5, 20, dtype=np.float64) / 10
LEVELS = 3
GROUP = 24


def measure(case, *, cache_dir, checkpoint):
    import torch

    torch.set_num_threads(1)
    case_id = case["case_id"]
    t1, t2, flair = (np.load(cache_dir / f"{case_id}_{name}.npy", mmap_mode="r", allow_pickle=False)
                     for name in ("t1", "t2", "flair"))
    mask = extract_and_smooth_brain_mask(t1)
    model, _ = load_checkpoint(checkpoint)
    if model.flat_variant != "m2flat":
        raise ValueError("T1 Rice sweep requires the M2 Flat-Final checkpoint")
    _, stages = _layout(flair.shape[1:], LEVELS)
    padded = np.zeros(len(SCALES), dtype=np.int64)
    unpadded = np.zeros_like(padded)
    old_bytes = active_count = 0
    for z, image in enumerate(flair):
        if z % GROUP == 0 or not mask[z].any():
            continue
        for level, _, stage, positions in stages:
            stride = 1 << level
            work = image[::stride, ::stride]
            foreground = mask[z, ::stride, ::stride]
            positions = _foreground_positions(positions, [foreground], 0)
            if not len(positions):
                continue
            flat, med, values, valid = phase_context(work, positions, stage, None)
            active = ~flat
            if not active.any():
                continue
            targets = positions[active]
            rows, cols = targets.T
            refs = (t1[z, ::stride, ::stride], t2[z, ::stride, ::stride])
            predict, old_k = _active_prediction(
                work, targets, stage, refs, None, model, values[active], valid[active], med[active],
            )
            symbols = work[rows, cols].astype(np.int64) - predict
            zigzag = np.where(symbols >= 0, 2 * symbols, -2 * symbols - 1)
            active_count += len(zigzag)
            old_bits = ((zigzag >> old_k) + old_k + 1).sum()
            old_bytes += (int(old_bits) + 7) // 8

            mad = t1_local_mad(t1, z, targets * stride)
            k = rice_k_from_scales(mad)
            bits = ((zigzag[:, None] >> k) + k + 1).sum(axis=0)
            padded += (bits + 7) // 8
            unpadded += bits
    if old_bytes != case["rice_bytes"]:
        raise RuntimeError(f"{case_id}: sweep symbols did not reproduce the existing Rice payload size")
    return dict(case_id=case_id, voxels=int(flair.size), active_symbols=active_count,
                baseline_rice_bytes=old_bytes, rice_bytes=padded.tolist(), rice_bits=unpadded.tolist())


def rice_k_from_scales(mad):
    return np.column_stack([rice_k_from_mad(mad, scale) for scale in SCALES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    split = ROOT / "medlossless/split_frozen_mri.csv"
    ids = validation_ids(split, ROOT / "medlossless/mri_train_ids.json")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if (baseline["group"] != GROUP or baseline["checkpoint_sha256"] != digest
            or [row["case_id"] for row in baseline["cases"]] != ids):
        raise ValueError("expected frozen group-24 M2 results for the same checkpoint")

    ordered = sorted(baseline["cases"], key=lambda row: row["b0_flair_bpv"])
    tuning = [ordered[rank] for rank in (0, 5, 11)]
    with ProcessPoolExecutor(len(tuning)) as pool:
        measure_case = partial(measure, cache_dir=args.cache_dir, checkpoint=args.checkpoint)
        cases = list(pool.map(measure_case, tuning))
    voxels = sum(case["voxels"] for case in cases)
    symbols = sum(case["active_symbols"] for case in cases)
    totals = np.sum([case["rice_bytes"] for case in cases], axis=0)
    bit_totals = np.sum([case["rice_bits"] for case in cases], axis=0)
    rates = [
        dict(C=float(C), rice_bpv=8 * int(size) / voxels, bits_per_active_symbol=int(bits) / symbols)
        for C, size, bits in zip(SCALES, totals, bit_totals)
    ]
    best = min(rates, key=lambda row: row["rice_bpv"])
    result = dict(
        group=GROUP, checkpoint_sha256=digest, split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),
        test_pixels_read=False, selection="lowest, middle and highest B0 FLAIR rates",
        baseline_rice_bpv=8 * sum(case["baseline_rice_bytes"] for case in cases) / voxels,
        selected_C=best["C"], candidates=rates, cases=cases,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    main()
