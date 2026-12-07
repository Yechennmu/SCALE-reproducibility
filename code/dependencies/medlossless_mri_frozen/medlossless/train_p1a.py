"""Deterministic P1a C0/C1 training on cached integer CT volumes."""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from .codec_learned import _fine_to_coarse, build_features
from .entropy import GaussianRans
from .learned_model import CausalProbabilityModel, parameter_count
from .polyphase import neighbors, stage_positions
from .predictor import median_prediction, pairwise_variation, residuals
from .rans_rate import QuantizedRansRate

SEED = 42


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_manifest(run_dir, split):
    rows = []
    with (Path(run_dir) / "cohort_manifest.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == split and row["status"] == "included":
                rows.append(row)
    return rows


def load_case(row, cache_dir):
    return np.load(Path(cache_dir) / f"{row['anonymous_id']}.npy", mmap_mode="r", allow_pickle=False)


def make_schedule(rows, steps, seed=SEED):
    rng = np.random.default_rng(seed)
    schedule = []
    for _ in range(steps):
        row_index = int(rng.integers(0, len(rows)))
        volume = load_case(rows[row_index], Path(rows[row_index]["cache_dir"])) if "cache_dir" in rows[row_index] else None
        depth = int(rows[row_index]["shape"].split("x")[0])
        layer = int(rng.integers(1, depth))
        level = int(rng.integers(0, 3))
        stage = "A" if int(rng.integers(0, 2)) == 0 else "B"
        shape_h = (int(rows[row_index]["shape"].split("x")[1]) + (2 ** level) - 1) // (2 ** level)
        shape_w = (int(rows[row_index]["shape"].split("x")[2]) + (2 ** level) - 1) // (2 ** level)
        patch_h = max(1, min(256, shape_h))
        patch_w = max(1, min(256, shape_w))
        top = int(rng.integers(0, max(1, shape_h - patch_h + 1)))
        left = int(rng.integers(0, max(1, shape_w - patch_w + 1)))
        schedule.append({"case_index": row_index, "layer": layer, "level": level,
                         "stage": stage, "top": top, "left": left,
                         "patch_h": patch_h, "patch_w": patch_w})
    return schedule


def ensure_schedule(path, rows, steps):
    path = Path(path)
    if path.exists():
        schedule = json.loads(path.read_text(encoding="utf-8"))
        if len(schedule) < steps:
            raise ValueError("existing schedule is shorter than requested steps")
        return schedule
    for row in rows:
        row["cache_dir"] = str(Path(path).parent.parent / "data" / "cache_ct")
    schedule = make_schedule(rows, steps)
    path.write_text(json.dumps(schedule, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return schedule


def sample_from_descriptor(row, descriptor, cache_dir, variant, levels=3):
    volume = load_case(row, cache_dir)
    layer = descriptor["layer"]
    current = np.asarray(volume[layer])
    previous = np.asarray(volume[layer - 1])
    current_levels = _fine_to_coarse(current, levels)
    previous_levels = _fine_to_coarse(previous, levels)
    level = descriptor["level"]
    stage = descriptor["stage"]
    shape = current_levels[level].shape
    work = np.empty(shape, dtype=current.dtype)
    work[::2, ::2] = current_levels[level + 1]
    if stage == "B":
        phase_a = stage_positions(shape)[0]
        work[phase_a[:, 0], phase_a[:, 1]] = current_levels[level][phase_a[:, 0], phase_a[:, 1]]
    positions = stage_positions(shape)[0 if stage == "A" else 1]
    top, left = descriptor["top"], descriptor["left"]
    bottom = min(shape[0], top + descriptor["patch_h"])
    right = min(shape[1], left + descriptor["patch_w"])
    keep = (positions[:, 0] >= top) & (positions[:, 0] < bottom) & (positions[:, 1] >= left) & (positions[:, 1] < right)
    positions = positions[keep]
    values, valid = neighbors(work, positions, stage)
    prediction = median_prediction(values, valid)
    reference = None if variant in ("c0", "c0r") else previous_levels[level][positions[:, 0], positions[:, 1]]
    features = build_features(values, valid, prediction, reference, variant, 4096.0)
    target = current_levels[level][positions[:, 0], positions[:, 1]].astype(np.int64)
    variation, pairs = pairwise_variation(values, valid)
    base_scale = np.maximum(0.5, np.divide(variation, pairs)).astype(np.float32)
    return features, residuals(target, prediction), base_scale


def legacy_model_loss(model, features, residual):
    """Replay the P1a continuous Gaussian objective for diagnostic comparison."""
    mean, scale = model(features)
    delta = residual - mean
    return (0.5 * math.log2(2.0 * math.pi) + torch.log2(scale) + 0.5 * (delta / scale) ** 2).mean(), mean, scale


@lru_cache(maxsize=4)
def _rate_on(device):
    return QuantizedRansRate(GaussianRans.frozen_g0()).to(device)


def model_loss(model, features, residual, base_scale=None):
    """Return quantized CDF plus bypass bits per entropy-coded symbol."""
    mean, scale = model(features)
    if getattr(model, "variant", "c0").endswith("r"):
        if base_scale is None:
            raise ValueError("residual parameterization requires G0 base scales")
        scale = base_scale * torch.exp(torch.clamp(scale, -4.0, 4.0))
    return _rate_on(residual.device)(residual, mean, scale).mean(), mean, scale


def estimate_bits(model, rows, descriptors, cache_dir, device, variant):
    model.eval()
    losses = []
    with torch.no_grad():
        for descriptor in descriptors:
            row = rows[descriptor["case_index"]]
            features, residual, base_scale = sample_from_descriptor(row, descriptor, cache_dir, variant)
            tensor = torch.from_numpy(features).to(device)
            target = torch.from_numpy(residual).to(device)
            loss, _, _ = model_loss(model, tensor, target, torch.from_numpy(base_scale).to(device))
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


def train(args):
    seed_all(SEED)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(run_dir, "train")
    fixed_rows = read_manifest(run_dir, "val")
    cache_dir = Path(args.cache_dir)
    schedule_path = Path(args.schedule)
    schedule = ensure_schedule(schedule_path, rows, args.steps)
    device = torch.device(args.device)
    model = CausalProbabilityModel(args.variant, hidden=args.hidden, value_scale=4096.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    coder = GaussianRans.frozen_g0()
    log_path = run_dir / f"{args.variant}_{args.steps}steps.jsonl"
    config = {
        "variant": args.variant, "seed": SEED, "steps": args.steps, "patch": [256, 256],
        "batch_size": 2, "optimizer": "AdamW", "learning_rate": args.learning_rate,
        "dtype": "FP32 model, int64 residual targets", "levels": 3, "group": 8,
        "augmentation": "none", "device": str(device), "parameter_count": parameter_count(model),
        "schedule": str(schedule_path), "scale_hash": coder.fingerprint,
    }
    (run_dir / f"{args.variant}_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start_all = time.perf_counter()
    records = []
    with log_path.open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            model.train()
            batch_descriptors = schedule[(step - 1) * 2: (step - 1) * 2 + 2]
            if len(batch_descriptors) < 2:
                batch_descriptors = [schedule[(step - 1) % len(schedule)], schedule[(step * 17) % len(schedule)]]
            feature_parts, residual_parts, base_scale_parts = [], [], []
            for descriptor in batch_descriptors:
                feature, residual, base_scale = sample_from_descriptor(rows[descriptor["case_index"]], descriptor, cache_dir, args.variant)
                feature_parts.append(feature)
                residual_parts.append(residual)
                base_scale_parts.append(base_scale)
            features = torch.from_numpy(np.concatenate(feature_parts, axis=0)).to(device)
            residual = torch.from_numpy(np.concatenate(residual_parts, axis=0)).to(device)
            base_scale = torch.from_numpy(np.concatenate(base_scale_parts, axis=0)).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, mean, scale = model_loss(model, features, residual, base_scale)
            loss.backward()
            mean_grad = float(model.mean_head.weight.grad.detach().norm().item())
            scale_grad = float(model.scale_head.weight.grad.detach().norm().item())
            optimizer.step()
            if device.type == "cuda":
                peak_memory = int(torch.cuda.max_memory_allocated(device))
            else:
                peak_memory = 0
            record = {
                "step": step, "loss_bits": float(loss.item()), "mean_grad_norm": mean_grad,
                "scale_grad_norm": scale_grad, "seconds_per_step": (time.perf_counter() - start_all) / step,
                "peak_gpu_bytes": peak_memory,
            }
            if step % 2000 == 0 or step in (100, 5000, 10000):
                fixed = []
                for fixed_id in args.fixed_ids:
                    matches = [index for index, row in enumerate(fixed_rows) if row["anonymous_id"] == fixed_id]
                    if matches:
                        fixed.append({"case_index": matches[0], "layer": 1, "level": 0, "stage": "A", "top": 0, "left": 0, "patch_h": 256, "patch_w": 256})
                record["fixed_estimated_bits_per_symbol"] = estimate_bits(model, fixed_rows, fixed, cache_dir, device, args.variant)
                checkpoint = {
                    "variant": args.variant, "step": step, "seed": SEED, "config": {"hidden": args.hidden, "value_scale": 4096.0},
                    "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                }
                checkpoint_path = run_dir / f"{args.variant}_step{step:05d}.pt"
                torch.save(checkpoint, checkpoint_path)
                record["checkpoint"] = str(checkpoint_path)
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()
            records.append(record)
    final_path = run_dir / f"{args.variant}_step{args.steps:05d}.pt"
    if not final_path.exists():
        checkpoint = {"variant": args.variant, "step": args.steps, "seed": SEED,
                      "config": {"hidden": args.hidden, "value_scale": 4096.0},
                      "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()}}
        torch.save(checkpoint, final_path)
    summary = {"variant": args.variant, "steps": args.steps, "parameter_count": parameter_count(model),
               "seconds": time.perf_counter() - start_all, "log": str(log_path), "checkpoint": str(final_path),
               "last": records[-1] if records else {}}
    (run_dir / f"{args.variant}_training_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("c0", "c1", "c0r", "c1r"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fixed-ids", nargs="+", default=["CT0041", "CT0043", "CT0044", "CT0046", "CT0052"])
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

