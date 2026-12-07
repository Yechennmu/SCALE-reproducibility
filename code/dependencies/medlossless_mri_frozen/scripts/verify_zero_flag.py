"""Verify causal flat decisions using separately reconstructed FLAIR states."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_flat_ratio import GROUP, LEVELS, ROOT, validation_ids
from medlossless.brain_mask import extract_and_smooth_brain_mask, extract_brain_mask, rle_encode_mask
from medlossless.flat_detector import is_flat_3d
from medlossless.polyphase import level_shapes, med_neighbors, neighbors, stage_positions
from medlossless.predictor import med_prediction


def verify_volume(flair, mask):
    counts = dict(stages=0, positions=0, flat_2d=0, flat_3d=0, exceptions=0)
    shapes = level_shapes(flair.shape[1:], LEVELS)
    previous = None
    for layer, source in enumerate(flair):
        if layer % GROUP == 0:
            previous = source.copy()
            continue
        restored = source[::1 << LEVELS, ::1 << LEVELS].copy()
        for level in reversed(range(LEVELS)):
            stride = 1 << level
            truth = source[::stride, ::stride]
            encoder = np.zeros_like(truth)
            decoder = np.zeros_like(truth)
            encoder[::2, ::2] = truth[::2, ::2]
            decoder[::2, ::2] = restored
            previous_source = flair[layer - 1, ::stride, ::stride]
            previous_restored = previous[::stride, ::stride]
            foreground = mask[layer, ::stride, ::stride]
            for stage, positions in zip(("A", "B"), stage_positions(shapes[level])):
                positions = positions[foreground[positions[:, 0], positions[:, 1]]]
                if not len(positions):
                    continue
                rows, cols = positions.T
                encoder_values, encoder_valid = neighbors(encoder, positions, stage)
                decoder_values, decoder_valid = neighbors(decoder, positions, stage)
                enc_flat = is_flat_3d(encoder_values, encoder_valid)
                dec_flat = is_flat_3d(decoder_values, decoder_valid)
                enc_3d = is_flat_3d(encoder_values, encoder_valid, *neighbors(previous_source, positions, stage))
                dec_3d = is_flat_3d(decoder_values, decoder_valid, *neighbors(previous_restored, positions, stage))
                if not np.array_equal(enc_flat, dec_flat) or not np.array_equal(enc_3d, dec_3d):
                    raise RuntimeError(f"flat decisions diverged at layer {layer}, level {level}, stage {stage}")
                counts["stages"] += 1
                counts["positions"] += len(positions)
                counts["flat_2d"] += int(enc_flat.sum())
                counts["flat_3d"] += int(enc_3d.sum())

                target = truth[rows, cols]
                predicted = med_prediction(*med_neighbors(encoder, positions, stage))
                residual = target.astype(np.int64) - predicted
                exceptions = np.flatnonzero(enc_flat & (residual != 0))
                counts["exceptions"] += len(exceptions)
                decoded = med_prediction(*med_neighbors(decoder, positions, stage))
                decoded[exceptions] += residual[exceptions]
                decoded[~dec_flat] = target[~enc_flat]
                if not np.array_equal(decoded, target):
                    raise RuntimeError(f"phase reconstruction mismatch at layer {layer}, level {level}, stage {stage}")
                encoder[rows, cols] = target
                decoder[rows, cols] = decoded
            restored = decoder
        if not np.array_equal(restored, source):
            raise RuntimeError(f"full slice reconstruction mismatch at layer {layer}")
        previous = restored
    return counts


def inputs(cache, case_id):
    return tuple(
        np.load(cache / f"{case_id}_{sequence}.npy", mmap_mode="r", allow_pickle=False)
        for sequence in ("t1", "t2", "flair")
    )


def frozen_validation():
    split = ROOT / "medlossless/split_frozen_mri.csv"
    return validation_ids(split, ROOT / "medlossless/mri_train_ids.json"), hashlib.sha256(split.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids, split_hash = frozen_validation()
    cases = []
    for case_id in ids:
        t1, t2, flair = inputs(args.cache_dir, case_id)
        raw = extract_brain_mask(t1, 0.0)
        closed = extract_and_smooth_brain_mask(t1)
        if not closed[raw].all() or any(np.any(volume[~closed]) for volume in (t1, t2, flair)):
            raise RuntimeError(f"{case_id}: unsafe closed foreground mask")
        added = closed & ~raw
        case = dict(
            case_id=case_id, voxels=int(flair.size), added_foreground=int(added.sum()),
            added_nonzero_by_sequence={name: int(np.count_nonzero(volume[added]))
                                       for name, volume in zip(("t1", "t2", "flair"), (t1, t2, flair))},
            raw_mask_bytes=len(rle_encode_mask(raw)), closed_mask_bytes=len(rle_encode_mask(closed)),
            **verify_volume(flair, closed),
        )
        cases.append(case)
        print(f"{case_id} {case['positions']:,} positions, {case['exceptions']} exceptions", flush=True)
    totals = {key: sum(case[key] for case in cases) for key in (
        "voxels", "positions", "stages", "flat_2d", "flat_3d", "exceptions", "added_foreground",
        "raw_mask_bytes", "closed_mask_bytes",
    )}
    totals["added_nonzero_by_sequence"] = {
        sequence: sum(case["added_nonzero_by_sequence"][sequence] for case in cases)
        for sequence in ("t1", "t2", "flair")
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        decision="proceed", split_sha256=split_hash, test_pixels_read=False, validation_case_ids=ids,
        closing_radius=3, totals=totals, cases=cases,
    ), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
