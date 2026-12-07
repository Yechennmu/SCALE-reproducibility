"""Isolate one component of the frozen FLAIR codec in each evaluation process."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

import evaluate_frozen_m2_candidate as evaluator
from medlossless import codec_mri_flatfinal as codec
from medlossless.search_frozen_m2_training import TUNING, compute_bits, sample, write_json
from medlossless.search_frozen_m2_training_r2 import tuning_descriptors


MODE_ENV = "MEDLOSSLESS_FLAIR_ABLATION_MODE"
K_ENV = "MEDLOSSLESS_FLAIR_ABLATION_STATIC_K"
MODES = ("full", "static-k", "gate-one", "no-flat")


@torch.inference_mode()
def calibrate(checkpoint, cache, output):
    torch.set_num_threads(1)
    model, _ = codec.load_checkpoint(checkpoint)
    lengths = dict.fromkeys(range(3, 10), 0)
    for descriptor in tuning_descriptors(cache):
        item = sample(cache, descriptor, model.value_scale)
        if item is None:
            continue
        _, _, symbols, _ = compute_bits(model, item, "cpu")
        folded = torch.where(symbols >= 0, 2 * symbols, -2 * symbols - 1)
        for k in lengths:
            bits = int((folded >> k).sum().item()) + (k + 1) * folded.numel()
            lengths[k] += (bits + 7) // 8
    best = min(lengths, key=lengths.get)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(tuning_ids=TUNING, fixed_k=best, rice_bytes=lengths,
                            checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest()))
    print(f"Selected static k={best}: {lengths}", flush=True)


def configure(mode, static_k):
    if mode == "full":
        return
    codec.NO_ANCHOR_PROFILE = sha256(f"{codec.NO_ANCHOR_PROFILE}/ablation/{mode}/{static_k}".encode()).hexdigest()
    if mode == "static-k":
        codec.frozen_rice_k = lambda scales: np.full(scales.shape, static_k, dtype=np.int64)
    elif mode == "gate-one":
        load = codec.load_checkpoint

        def load_without_gate(path):
            model, metadata = load(path)
            model.gate_cross_head.register_forward_hook(lambda module, inputs, output: torch.zeros_like(output))
            return model, metadata

        codec.load_checkpoint = load_without_gate
    else:
        phase_context = codec.phase_context

        def all_active(*args, **kwargs):
            flat, median, values, valid = phase_context(*args, **kwargs)
            return np.zeros_like(flat), median, values, valid

        codec.phase_context = all_active


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ablation", choices=MODES)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibration-output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--action", choices=("encode", "decode"))
    args, _ = parser.parse_known_args()
    if args.calibration_output:
        calibrate(args.checkpoint, args.cache_dir, args.calibration_output)
        return
    if args.ablation:
        os.environ[MODE_ENV] = args.ablation
        if args.ablation == "static-k":
            calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
            if calibration["checkpoint_sha256"] != sha256(args.checkpoint.read_bytes()).hexdigest():
                raise ValueError("Static Rice calibration checkpoint differs from evaluator checkpoint")
            os.environ[K_ENV] = str(calibration["fixed_k"])
        else:
            os.environ.pop(K_ENV, None)
        # Remove the experiment-only arguments before invoking the standard evaluator.
        for flag in ("--ablation", "--calibration"):
            if flag in sys.argv:
                position = sys.argv.index(flag)
                del sys.argv[position:position + 2]
    mode = os.environ.get(MODE_ENV)
    if mode not in MODES:
        parser.error("select --ablation full, static-k, gate-one or no-flat")
    static_k = int(os.environ[K_ENV]) if mode == "static-k" else None
    configure(mode, static_k)
    evaluator.__file__ = __file__
    evaluator.main()
    if args.action is None:
        result = json.loads(args.output.read_text(encoding="utf-8"))
        result.update(ablation=mode, static_k=static_k, stream_profile_sha256=codec.NO_ANCHOR_PROFILE)
        write_json(args.output, result)


if __name__ == "__main__":
    main()
