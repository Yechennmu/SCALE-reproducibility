"""Estimate which slices benefit from an anchor using held-out volumes."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import spearmanr

from analyze_flat_ratio import ROOT, validation_ids
from medlossless.bitstream_mri import FRAME
from medlossless.brain_mask import extract_and_smooth_brain_mask
from medlossless.codec_g0 import encode_image


def candidate_layers(cache_dir, evaluated):
    case_id = evaluated["case_id"]
    flair, t1 = (
        np.load(cache_dir / f"{case_id}_{sequence}.npy", mmap_mode="r", allow_pickle=False)
        for sequence in ("flair", "t1")
    )
    foreground = extract_and_smooth_brain_mask(t1)
    previous_deltas = np.abs(flair[1:].astype(np.int32) - flair[:-1]).mean(axis=(1, 2))
    forced = set(evaluated["anchor_layer_indices"])
    layer_bytes = evaluated["layer_bytes"]
    return [
        dict(layer=index, score=float(previous_deltas[index - 2]),
             anchor_saving_bytes=layer_bytes[index] - (FRAME.size + len(encode_image(image, 32768)[1])))
        for index, image in enumerate(flair)
        if index >= 2 and index not in forced and foreground[index].any()
    ]


def fit_threshold(candidates):
    ordered = sorted(candidates, key=lambda row: row["score"], reverse=True)
    threshold, best_saving, saving = None, 0, 0
    for score, tied in itertools.groupby(ordered, key=lambda row: row["score"]):
        saving += sum(row["anchor_saving_bytes"] for row in tied)
        if saving > best_saving:
            threshold, best_saving = score, saving
    return threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--group24", type=Path, required=True)
    parser.add_argument("--group8", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    group24, group8 = (
        json.loads(path.read_text(encoding="utf-8")) for path in (args.group24, args.group8)
    )
    ids = validation_ids(ROOT / "medlossless/split_frozen_mri.csv", ROOT / "medlossless/mri_train_ids.json")
    if (group24["group"] != 24 or group24["checkpoint_sha256"] != group8["checkpoint_sha256"]
            or [row["case_id"] for row in group24["cases"]] != ids
            or [row["case_id"] for row in group8["cases"]] != ids
            or not group24["all_lossless"] or not group8["all_lossless"]):
        raise ValueError("expected paired, lossless group-24 and group-8 validation results")

    candidates = [candidate_layers(args.cache_dir, case) for case in group24["cases"]]
    cases = []
    for index, (current, fixed) in enumerate(zip(group24["cases"], group8["cases"])):
        rows = candidates[index]
        reinsert_fixed_savings = sum(
            row["anchor_saving_bytes"] for row in rows if row["layer"] % 8 == 0
        )
        # The fixed group field '24' is one byte longer than '8'.
        if current["bytes"] - reinsert_fixed_savings - 1 != fixed["bytes"]:
            raise RuntimeError(f'{current["case_id"]}: layer costs did not reconstruct fixed group 8')
        training_rows = itertools.chain.from_iterable(
            volume for i, volume in enumerate(candidates) if i != index
        )
        threshold = fit_threshold(training_rows)
        selected = [row for row in rows if threshold is not None and row["score"] >= threshold]
        cv_saving = sum(row["anchor_saving_bytes"] for row in selected)
        oracle_saving = sum(max(0, row["anchor_saving_bytes"]) for row in rows)
        cases.append(dict(
            case_id=current["case_id"], voxels=current["voxels"], candidate_layers=len(rows),
            loo_threshold=threshold, loo_additional_anchors=len(selected), loo_saving_bytes=cv_saving,
            oracle_saving_bytes=oracle_saving, group24_bpv=current["flair_bpv"],
            loo_bpv=current["flair_bpv"] - 8 * cv_saving / current["voxels"],
            oracle_bpv=current["flair_bpv"] - 8 * oracle_saving / current["voxels"],
        ))
    rows = list(itertools.chain.from_iterable(candidates))
    correlation = spearmanr([row["score"] for row in rows], [row["anchor_saving_bytes"] for row in rows]).statistic
    result = dict(
        baseline_group=24, foreground_candidate_layers=len(rows), checkpoint_sha256=group24["checkpoint_sha256"],
        score="whole-slice mean absolute difference between FLAIR layers i-2 and i-1",
        rule="insert at i when score reaches the threshold fitted on the other 11 validation volumes",
        estimates_exclude_adaptive_header_bytes=True,
        spearman_score_vs_anchor_saving=float(correlation),
        mean_group24_bpv=group24["mean_flair_bpv"], b0_bpv=group24["b0_mean_flair_bpv"],
        mean_loo_bpv=mean(row["loo_bpv"] for row in cases),
        mean_oracle_bpv=mean(row["oracle_bpv"] for row in cases),
        mean_loo_anchors=mean(
            len(eval_case["anchor_layer_indices"]) + row["loo_additional_anchors"]
            for eval_case, row in zip(group24["cases"], cases)
        ),
        cases=cases,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for key, value in result.items():
        if key != "cases":
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
