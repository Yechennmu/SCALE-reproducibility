"""Compare Rice scale factors and matched rANS CDFs on Flat-Final residuals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_flat_ratio import ROOT, validation_ids
from medlossless.brain_mask import extract_and_smooth_brain_mask
from medlossless.codec_mri_flat import _layout, load_checkpoint, phase_context
from medlossless.codec_mri_flatfinal import _active_prediction, scaled_rice_k
from medlossless.codec_mri_v2 import _base_scale
from medlossless.flatfinal_rans import residual_rans


SCALES = np.arange(5, 20, dtype=np.float64) / 10
RANS_SHAPES = {"laplace_rans": 1.0, "ggd_rans": 0.7}
LEVELS = 3
GROUP = 24


def measure(case, *, cache_dir, checkpoint):
    import torch

    torch.set_num_threads(1)
    case_id = case["case_id"]
    t1, t2, flair = (
        np.load(cache_dir / f"{case_id}_{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ("t1", "t2", "flair")
    )
    mask = extract_and_smooth_brain_mask(t1)
    model, _ = load_checkpoint(checkpoint)
    if model.flat_variant != "m2flat":
        raise ValueError("entropy comparison requires M2 Flat-Final")
    _, stages = _layout(flair.shape[1:], LEVELS)
    coders = {name: residual_rans(beta) for name, beta in RANS_SHAPES.items()}
    rans_bytes = dict.fromkeys(coders, 0)
    sweep_bytes = np.zeros(len(SCALES), dtype=np.int64)
    old_bytes = active_count = 0
    for z, image in enumerate(flair):
        if z % GROUP == 0 or not mask[z].any():
            continue
        for level, _, stage, positions in stages:
            stride = 1 << level
            work = image[::stride, ::stride]
            foreground = mask[z, ::stride, ::stride]
            positions = positions[foreground[positions[:, 0], positions[:, 1]]]
            if not len(positions):
                continue
            flat, med, values, valid = phase_context(work, positions, stage, None)
            active = ~flat
            if not active.any():
                continue
            targets = positions[active]
            rows, cols = targets.T
            refs = (t1[z, ::stride, ::stride], t2[z, ::stride, ::stride])
            scales = _base_scale(values[active], valid[active])
            predict, old_k = _active_prediction(
                work, targets, stage, refs, None, model, values[active], valid[active], med[active],
            )
            symbols = work[rows, cols].astype(np.int64) - predict
            zigzag = np.where(symbols >= 0, 2 * symbols, -2 * symbols - 1)
            active_count += len(symbols)
            old_bytes += (int(((zigzag >> old_k) + old_k + 1).sum()) + 7) // 8
            # Match the existing nearest-integer log rounding and k limits.
            tuned_k = scaled_rice_k(scales[:, None], SCALES)
            bits = ((zigzag[:, None] >> tuned_k) + tuned_k + 1).sum(axis=0)
            sweep_bytes += (bits + 7) // 8
            for name, coder in coders.items():
                indexes = coder.build_indexes(scales)
                payload = coder.encode(symbols, indexes)
                if not np.array_equal(coder.decode(payload, indexes), symbols):
                    raise RuntimeError(f"{case_id}: {name} residual round trip failed")
                rans_bytes[name] += len(payload)
    if old_bytes != case["rice_bytes"]:
        raise RuntimeError(f"{case_id}: residuals did not reproduce the existing Rice bytes")
    return dict(case_id=case_id, voxels=int(flair.size), active_symbols=active_count,
                baseline_rice_bytes=old_bytes, baseline_total_bytes=case["bytes"],
                sweep_rice_bytes=sweep_bytes.tolist(), rans_bytes=rans_bytes)


def summarize(cases, selected):
    voxels = sum(case["voxels"] for case in cases)
    baseline = sum(case["baseline_rice_bytes"] for case in cases)
    overhead = sum(case["baseline_total_bytes"] for case in cases) - baseline
    payloads = {"baseline_rice": baseline,
                "scaled_rice": sum(case["sweep_rice_bytes"][selected] for case in cases)}
    payloads.update({name: sum(case["rans_bytes"][name] for case in cases) for name in RANS_SHAPES})
    return {name: dict(payload_bpv=8 * size / voxels, flair_bpv=8 * (size + overhead) / voxels)
            for name, size in payloads.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    split = ROOT / "medlossless/split_frozen_mri.csv"
    ids = validation_ids(split, ROOT / "medlossless/mri_train_ids.json")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if (baseline["group"] != GROUP or baseline["checkpoint_sha256"] != digest
            or baseline.get("t1_rice", False) or not baseline["all_lossless"]
            or [row["case_id"] for row in baseline["cases"]] != ids):
        raise ValueError("expected the paired group-24 M2 baseline")
    cases = []
    with ProcessPoolExecutor(args.jobs) as pool:
        measure_case = partial(measure, cache_dir=args.cache_dir, checkpoint=args.checkpoint)
        for case in pool.map(measure_case, baseline["cases"]):
            cases.append(case)
            print(case["case_id"], flush=True)
    ordered = sorted(baseline["cases"], key=lambda row: row["b0_flair_bpv"])
    tuning_ids = {ordered[rank]["case_id"] for rank in (0, 5, 11)}
    tuning = [case for case in cases if case["case_id"] in tuning_ids]
    held_out = [case for case in cases if case["case_id"] not in tuning_ids]
    selected = int(np.argmin(np.sum([case["sweep_rice_bytes"] for case in tuning], axis=0)))
    result = dict(
        group=GROUP, checkpoint_sha256=digest, split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),
        test_pixels_read=False, tuning_ids=sorted(tuning_ids), selected_C=float(SCALES[selected]),
        candidate_C=SCALES.tolist(), all_12=summarize(cases, selected),
        tuning_3=summarize(tuning, selected), held_out_9=summarize(held_out, selected),
        cases=cases,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    main()
