"""Deterministic 10k-step M0/M1/M2 training on cached BraTS MRI volumes."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from .codec_mri import build_features, gate_features, inter_gate_features
from .entropy import GaussianRans
from .learned_model_mri import MriCausalProbabilityModel, parameter_count
from .polyphase import med_neighbors, neighbors, stage_positions
from .predictor import med_prediction, pairwise_variation, residuals
from .rans_rate import QuantizedRansRate


SEED = 42
LEVELS = 3
PATCH = 256


def seed_all(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fine_to_coarse(image, levels=LEVELS):
    result = [np.asarray(image)]
    for _ in range(levels):
        result.append(result[-1][::2, ::2])
    return result


def build_schedule(case_count: int, steps: int, seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    schedule = []
    for _ in range(steps):
        case_index = int(rng.integers(0, case_count))
        layer = int(rng.integers(1, 155))
        level = int(rng.integers(0, LEVELS))
        stage = "A" if int(rng.integers(0, 2)) == 0 else "B"
        height = (240 + (2 ** level) - 1) // (2 ** level)
        width = (240 + (2 ** level) - 1) // (2 ** level)
        patch_h = min(PATCH, height)
        patch_w = min(PATCH, width)
        top = int(rng.integers(0, max(1, height - patch_h + 1)))
        left = int(rng.integers(0, max(1, width - patch_w + 1)))
        schedule.append({"case_index": case_index, "layer": layer, "level": level, "stage": stage, "top": top, "left": left, "patch_h": patch_h, "patch_w": patch_w})
    return schedule


def load_case(cache_dir: Path, case_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = [cache_dir / f"{case_id}_{sequence}.npy" for sequence in ("t1", "t2", "flair")]
    if not all(path.exists() for path in paths):
        raise FileNotFoundError(f"missing MRI cache for {case_id}")
    return tuple(np.load(path, mmap_mode="r", allow_pickle=False) for path in paths)


def sample_from_descriptor(cache_dir: Path, case_id: str, descriptor: dict, variant: str):
    t1, t2, flair = load_case(cache_dir, case_id)
    layer = descriptor["layer"]
    current = np.asarray(flair[layer])
    refs = (np.asarray(t1[layer]), np.asarray(t2[layer]))
    current_levels = _fine_to_coarse(current)
    reference_levels = tuple(_fine_to_coarse(reference) for reference in refs)
    level, stage = descriptor["level"], descriptor["stage"]
    shape = current_levels[level].shape
    work = np.empty(shape, dtype=current.dtype)
    work[::2, ::2] = current_levels[level + 1]
    if stage == "B":
        phase_a = stage_positions(shape)[0]
        work[phase_a[:, 0], phase_a[:, 1]] = current_levels[level][phase_a[:, 0], phase_a[:, 1]]
    positions = stage_positions(shape)[0 if stage == "A" else 1]
    top, left = descriptor["top"], descriptor["left"]
    bottom, right = min(shape[0], top + descriptor["patch_h"]), min(shape[1], left + descriptor["patch_w"])
    keep = (positions[:, 0] >= top) & (positions[:, 0] < bottom) & (positions[:, 1] >= left) & (positions[:, 1] < right)
    positions = positions[keep]
    values, valid = neighbors(work, positions, stage)
    med_values, med_valid = med_neighbors(work, positions, stage)
    prediction = med_prediction(med_values, med_valid)
    ref_values = np.stack([reference_levels[index][level][positions[:, 0], positions[:, 1]] for index in range(2)], axis=1)
    feature_variant = "m0" if variant == "m0" else "m1"
    features = build_features(values, valid, prediction, None if variant == "m0" else ref_values, feature_variant, 4096.0)
    gate_signal = gate_features(work, positions, stage, tuple(reference_levels[index][level] for index in range(2)), 4096.0) if variant in ("m2", "m3") else None
    previous_values = None
    inter_signal = None
    if variant == "m3":
        previous_level = _fine_to_coarse(np.asarray(flair[layer - 1]))[level]
        previous_values = previous_level[positions[:, 0], positions[:, 1]].astype(np.float32)
        inter_signal = inter_gate_features(work, positions, stage, previous_level, 4096.0)
    target = current_levels[level][positions[:, 0], positions[:, 1]].astype(np.int64)
    variation, pairs = pairwise_variation(values, valid)
    base_scale = np.maximum(0.5, np.divide(variation, pairs)).astype(np.float32)
    return features, ref_values.astype(np.float32), gate_signal, previous_values, inter_signal, residuals(target, prediction), base_scale, prediction


def model_loss(model, coder, features, refs, gate_signal, previous_values, inter_signal, residual, base_scale, prediction, device):
    features_t = torch.from_numpy(features).to(device)
    if model.variant in ("m2", "m3"):
        gate = model.gate_cross(torch.from_numpy(gate_signal).to(device))
        prediction_t = torch.from_numpy(prediction.astype(np.float32)).to(device)
        refs_t = torch.from_numpy(refs).to(device)
        feature_ref = (refs_t - prediction_t[:, None]) / model.value_scale * gate[:, None]
        features_t = torch.cat((features_t[:, :9], feature_ref), dim=1)
        if model.variant == "m3":
            gate_inter = model.gate_inter(torch.from_numpy(inter_signal).to(device))
            previous_t = torch.from_numpy(previous_values).to(device)
            previous_feature = (previous_t - prediction_t) / model.value_scale * gate_inter
            features_t = torch.cat((features_t, previous_feature[:, None]), dim=1)
        else:
            gate_inter = None
    else:
        gate = None
        gate_inter = None
    mean, scale = model(features_t)
    residual_t = torch.from_numpy(residual).to(device)
    loss = QuantizedRansRate(coder).to(device)(residual_t, mean, scale).mean()
    return loss, gate, gate_inter


def estimate(model, coder, cache_dir, case_ids, descriptors, device):
    model.eval()
    losses, gates, inter_gates = [], [], []
    with torch.no_grad():
        for case_id, descriptor in zip(case_ids, descriptors):
            values = sample_from_descriptor(cache_dir, case_id, descriptor, model.variant)
            loss, gate, gate_inter = model_loss(model, coder, *values[:-1], values[-1], device)
            losses.append(float(loss.item()))
            if gate is not None:
                gates.append(float(gate.mean().item()))
            if gate_inter is not None:
                inter_gates.append(float(gate_inter.mean().item()))
    return float(np.mean(losses)), (float(np.mean(gates)) if gates else None), (float(np.mean(inter_gates)) if inter_gates else None)


def train(args) -> dict:
    seed_all(SEED)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ids = json.loads(Path(args.ids_json).read_text(encoding="utf-8"))
    train_ids, val_ids = ids["train_ids"], ids["val_ids"]
    if len(train_ids) != 40 or len(val_ids) != 12:
        raise ValueError("MRI training contract requires 40 train and 12 validation cases")
    schedule_path = run_dir / f"{args.variant}_schedule.json"
    schedule = build_schedule(len(train_ids), args.steps)
    schedule_path.write_text(json.dumps(schedule, sort_keys=True), encoding="utf-8")
    device = torch.device(args.device)
    model = MriCausalProbabilityModel(args.variant, hidden=args.hidden, value_scale=4096.0).to(device)
    if args.init_from:
        checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=True)
        source_state = checkpoint["state_dict"]
        if args.variant == "m3":
            if checkpoint.get("variant") != "m2":
                raise ValueError("M3 --init-from must point to an M2 checkpoint")
            state = model.state_dict()
            state["backbone.0.weight"][:, :11] = source_state["backbone.0.weight"]
            state["backbone.0.weight"][:, 11] = 0
            for key in ("backbone.0.bias", "mean_head.weight", "mean_head.bias", "scale_head.weight", "scale_head.bias"):
                state[key] = source_state[key]
            state["gate_cross_linear.weight"] = source_state["gate_linear.weight"]
            state["gate_cross_linear.bias"] = source_state["gate_linear.bias"]
            model.load_state_dict(state, strict=True)
        elif args.variant == "m1":
            if checkpoint.get("variant") != "m0":
                raise ValueError("M1 --init-from must point to an M0 checkpoint")
            # MED changes the residual and centered-feature distributions, so
            # the warm start still needs the full 10k-step cosine schedule.
            model.load_state_dict(source_state, strict=True)
        else:
            if checkpoint.get("variant") != "m1":
                raise ValueError("M2 --init-from must point to an M1 checkpoint")
            source = {key: value for key, value in source_state.items() if not key.startswith("gate_linear.")}
            missing, unexpected = model.load_state_dict(source, strict=False)
            if sorted(missing) != ["gate_linear.bias", "gate_linear.weight"] or unexpected:
                raise ValueError(f"unexpected M1 warm-start keys, missing={missing}, unexpected={unexpected}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)
    coder = GaussianRans.frozen_g0()
    rate_coder = coder
    fixed_descriptors = [{"case_index": 0, "layer": 1, "level": 0, "stage": "A", "top": 0, "left": 0, "patch_h": 240, "patch_w": 240} for _ in val_ids[:5]]
    log_path = run_dir / f"{args.variant}_training.jsonl"
    config = {"variant": args.variant, "seed": SEED, "steps": args.steps, "batch_size": 2, "optimizer": "AdamW", "learning_rate": 1e-4, "scheduler": "CosineAnnealingLR", "eta_min": 1e-5, "gradient_clip_norm": 1.0, "levels": LEVELS, "group": 8, "device": str(device), "parameter_count": parameter_count(model), "fixed_val_ids": val_ids[:5], "cache_dir": str(args.cache_dir), "init_from": str(args.init_from) if args.init_from else None}
    (run_dir / f"{args.variant}_config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    start = time.perf_counter()
    best_fixed_loss = float("inf")
    best_checkpoint_path = None
    with log_path.open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            model.train()
            batch = [schedule[(step - 1) * 2 % len(schedule)], schedule[((step - 1) * 2 + 1) % len(schedule)]]
            parts = [sample_from_descriptor(Path(args.cache_dir), train_ids[item["case_index"]], item, args.variant) for item in batch]
            features = np.concatenate([part[0] for part in parts], axis=0)
            refs = np.concatenate([part[1] for part in parts], axis=0)
            gate_signal = None if args.variant not in ("m2", "m3") else np.concatenate([part[2] for part in parts], axis=0)
            previous_values = None if args.variant != "m3" else np.concatenate([part[3] for part in parts], axis=0)
            inter_signal = None if args.variant != "m3" else np.concatenate([part[4] for part in parts], axis=0)
            residual = np.concatenate([part[5] for part in parts], axis=0)
            base_scale = np.concatenate([part[6] for part in parts], axis=0)
            prediction = np.concatenate([part[7] for part in parts], axis=0)
            optimizer.zero_grad(set_to_none=True)
            loss, gate, gate_inter = model_loss(model, rate_coder, features, refs, gate_signal, previous_values, inter_signal, residual, base_scale, prediction, device)
            loss.backward()
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()
            scheduler.step()
            record = {"step": step, "loss_bits": float(loss.item()), "gradient_norm_before_clip": gradient_norm, "learning_rate": float(scheduler.get_last_lr()[0]), "seconds_per_step": (time.perf_counter() - start) / step}
            if step % 2000 == 0 or step in (5000, 10000):
                fixed_loss, fixed_gate, fixed_gate_inter = estimate(model, coder, Path(args.cache_dir), val_ids[:5], fixed_descriptors, device)
                record["fixed_estimated_bits_per_symbol"] = fixed_loss
                if args.variant == "m2":
                    record["mean_g"] = fixed_gate
                if args.variant == "m3":
                    record["mean_g_cross"] = fixed_gate
                    record["mean_g_inter"] = fixed_gate_inter
                checkpoint = {"variant": args.variant, "step": step, "seed": SEED, "config": {"hidden": args.hidden, "value_scale": 4096.0}, "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()}}
                checkpoint_path = run_dir / f"{args.variant}_step{step:05d}.pt"
                torch.save(checkpoint, checkpoint_path)
                record["checkpoint"] = str(checkpoint_path)
                if fixed_loss < best_fixed_loss:
                    best_fixed_loss = fixed_loss
                    best_checkpoint_path = run_dir / f"{args.variant}_best.pt"
                    torch.save(checkpoint, best_checkpoint_path)
                    record["best_checkpoint"] = str(best_checkpoint_path)
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()
    final = run_dir / f"{args.variant}_step{args.steps:05d}.pt"
    summary = {"variant": args.variant, "steps": args.steps, "parameter_count": parameter_count(model), "seconds": time.perf_counter() - start, "checkpoint": str(final), "best_checkpoint": str(best_checkpoint_path) if best_checkpoint_path else None, "best_fixed_estimated_bits_per_symbol": best_fixed_loss, "log": str(log_path)}
    (run_dir / f"{args.variant}_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("m0", "m1", "m2", "m3"), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--ids-json", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--init-from", type=Path)
    args = parser.parse_args()
    print(json.dumps(train(args), sort_keys=True))


if __name__ == "__main__":
    main()
