"""Train MRI HP hyperprior-conditioned mean and scale predictors."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from .codec_mri_hp import VALUE_SCALE, _feature_map
from .laplace_rans import LaplaceRans
from .learned_model_mri_hp import MriHPModel, parameter_count
from .learned_model_mri_conv import causal_mask
from .polyphase import med_neighbors, neighbors, stage_positions
from .predictor import med_prediction, pairwise_variation, residuals
from .rans_rate import QuantizedRansRate


SEED = 42
LEVELS = 3
GROUP = 8


def seed_all(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_schedule(case_count: int, steps: int, seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    non_anchor_layers = np.asarray([layer for layer in range(1, 155) if layer % GROUP != 0])
    return [{
        "case_index": int(rng.integers(0, case_count)),
        "layer": int(rng.choice(non_anchor_layers)),
        "level": int(rng.integers(0, LEVELS)),
        "stage": "A" if int(rng.integers(0, 2)) == 0 else "B",
    } for _ in range(steps)]


def _fine_to_coarse(image, levels=LEVELS):
    result = [np.asarray(image)]
    for _ in range(levels):
        result.append(result[-1][::2, ::2])
    return result


def load_case(cache_dir: Path, case_id: str):
    paths = [cache_dir / f"{case_id}_{sequence}.npy" for sequence in ("t1", "t2", "flair")]
    if not all(path.exists() for path in paths):
        raise FileNotFoundError(f"missing MRI cache for {case_id}")
    return tuple(np.load(path, mmap_mode="r", allow_pickle=False) for path in paths)


def build_fixed_descriptors(val_ids, seed=42):
    rng = np.random.default_rng(seed)
    non_anchor = [layer for layer in range(20, 135) if layer % GROUP != 0]
    return [{
        "layer": int(rng.choice(non_anchor)),
        "level": int(rng.integers(0, 3)),
        "stage": "A" if int(rng.integers(0, 2)) == 0 else "B",
    } for _ in val_ids[:5]]


def sample_from_descriptor(cache_dir: Path, case_id: str, descriptor: dict, variant: str):
    t1, t2, flair = load_case(cache_dir, case_id)
    layer = descriptor["layer"]
    flair_slice = np.asarray(flair[layer])
    previous = np.asarray(flair[layer - 1]) if variant == "m3hp" else None
    target_slice = flair_slice.astype(np.int64) - previous.astype(np.int64) if previous is not None else flair_slice
    target_slice = target_slice.astype(flair_slice.dtype, copy=False)
    current_levels = _fine_to_coarse(target_slice)
    ref_levels = tuple(_fine_to_coarse(np.asarray(sequence[layer])) for sequence in (t1, t2))
    previous_levels = _fine_to_coarse(previous) if previous is not None else None
    level, stage = descriptor["level"], descriptor["stage"]
    current = current_levels[level]
    work = np.empty_like(current)
    work[::2, ::2] = current_levels[level + 1]
    phase_a = stage_positions(current.shape)[0]
    if stage == "B":
        work[phase_a[:, 0], phase_a[:, 1]] = current[phase_a[:, 0], phase_a[:, 1]]
    mask = causal_mask(current.shape, stage).cpu().numpy().astype(bool, copy=False)
    positions = stage_positions(current.shape)[0 if stage == "A" else 1]
    refs = tuple(ref_levels[index][level] for index in range(2))
    previous_level = None if previous_levels is None else previous_levels[level]
    feature_map = _feature_map(work, refs, previous_level, VALUE_SCALE, mask)
    med_values, med_valid = med_neighbors(work, positions, stage)
    prediction = med_prediction(med_values, med_valid)
    neighbor_values, neighbor_valid = neighbors(work, positions, stage)
    target = current[positions[:, 0], positions[:, 1]].astype(np.int64)
    variation, pairs = pairwise_variation(neighbor_values, neighbor_valid)
    base_scale = np.maximum(0.5, np.divide(variation, pairs)).astype(np.float32)
    return feature_map, mask, positions, residuals(target, prediction), base_scale


def model_loss(model, coder, feature_map, mask, positions, residual, base_scale, device):
    feature_tensor = torch.from_numpy(feature_map[None]).to(device)
    mask_tensor = torch.from_numpy(mask).to(device)
    outputs = model(feature_tensor, mask_tensor)
    rows, cols = positions[:, 0], positions[:, 1]
    row_tensor = torch.from_numpy(np.asarray(rows, dtype=np.int64).copy()).to(device)
    col_tensor = torch.from_numpy(np.asarray(cols, dtype=np.int64).copy()).to(device)
    mean = outputs[0][0, row_tensor, col_tensor]
    scale = outputs[1][0, row_tensor, col_tensor]
    residual_tensor = torch.from_numpy(residual.astype(np.int64)).to(device)
    return QuantizedRansRate(coder).to(device)(residual_tensor, mean, scale).mean()


def estimate(model, coder, cache_dir, case_ids, descriptors, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for case_id, descriptor in zip(case_ids, descriptors):
            sample = sample_from_descriptor(cache_dir, case_id, descriptor, model.variant)
            losses.append(float(model_loss(model, coder, *sample, device).item()))
    return float(np.mean(losses))


def _warm_start(model: MriHPModel, checkpoint: dict) -> None:
    source_variant = checkpoint.get("variant")
    source = checkpoint["state_dict"]
    if model.variant == "m2hp" and source_variant == "m1hp":
        state = model.state_dict()
        for key, value in source.items():
            if key in state and not key.startswith("gate_cross_head"):
                state[key] = value
        model.load_state_dict(state, strict=True)
        return
    if model.variant == "m3hp" and source_variant == "m2hp":
        state = model.state_dict()
        state["flair_encoder.0.weight"][:, :3] = source["flair_encoder.0.weight"]
        state["flair_encoder.0.weight"][:, 3] = 0
        state["hyperprior.encoder.0.weight"][:, :2] = source["hyperprior.encoder.0.weight"]
        state["hyperprior.encoder.0.weight"][:, 2] = 0
        for key, value in source.items():
            if key in state and key not in ("flair_encoder.0.weight", "hyperprior.encoder.0.weight") and not key.startswith("gate_inter_head"):
                state[key] = value
        model.load_state_dict(state, strict=True)
        return
    raise ValueError(f"{model.variant} --init-from requires its preceding Route HP checkpoint")


def train(args) -> dict:
    seed_all(SEED)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ids = json.loads(Path(args.ids_json).read_text(encoding="utf-8"))
    train_ids, val_ids = ids["train_ids"], ids["val_ids"]
    if len(train_ids) != 40 or len(val_ids) != 12:
        raise ValueError("MRI training contract requires 40 train and 12 validation cases")
    schedule = build_schedule(len(train_ids), args.steps)
    (run_dir / f"{args.variant}_schedule.json").write_text(json.dumps(schedule, sort_keys=True), encoding="utf-8")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA device is unavailable")
    model = MriHPModel(args.variant, hidden=args.hidden, value_scale=VALUE_SCALE).to(device)
    if args.init_from:
        _warm_start(model, torch.load(args.init_from, map_location="cpu", weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-6)
    coder = LaplaceRans.frozen_lap()
    fixed_descriptors = build_fixed_descriptors(val_ids)
    log_path = run_dir / f"{args.variant}_training.jsonl"
    config = {
        "variant": args.variant, "seed": SEED, "steps": args.steps, "batch_size": 1,
        "optimizer": "AdamW", "learning_rate": args.lr, "scheduler": "CosineAnnealingLR",
        "eta_min": 1e-6, "gradient_clip_norm": 1.0, "levels": LEVELS, "group": GROUP,
        "device": str(device), "parameter_count": parameter_count(model),
        "fixed_val_ids": val_ids[:5], "cache_dir": str(args.cache_dir),
        "init_from": str(args.init_from) if args.init_from else None,
    }
    (run_dir / f"{args.variant}_config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    start = time.perf_counter()
    best_fixed_loss = float("inf")
    best_checkpoint_path = None
    with log_path.open("w", encoding="utf-8") as log:
        for step, descriptor in enumerate(schedule, start=1):
            model.train()
            sample = sample_from_descriptor(Path(args.cache_dir), train_ids[descriptor["case_index"]], descriptor, args.variant)
            optimizer.zero_grad(set_to_none=True)
            loss = model_loss(model, coder, *sample, device)
            loss.backward()
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()
            scheduler.step()
            record = {
                "step": step, "loss_bits": float(loss.item()),
                "gradient_norm_before_clip": gradient_norm,
                "learning_rate": float(scheduler.get_last_lr()[0]),
                "seconds_per_step": (time.perf_counter() - start) / step,
            }
            if step % 2000 == 0 or step == args.steps:
                fixed_loss = estimate(model, coder, Path(args.cache_dir), val_ids[:5], fixed_descriptors, device)
                record["fixed_estimated_bits_per_symbol"] = fixed_loss
                checkpoint = {
                    "variant": args.variant, "step": step, "seed": SEED,
                    "config": {"hidden": args.hidden, "value_scale": VALUE_SCALE},
                    "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                }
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
    summary = {
        "variant": args.variant, "steps": args.steps, "parameter_count": parameter_count(model),
        "seconds": time.perf_counter() - start,
        "checkpoint": str(run_dir / f"{args.variant}_step{args.steps:05d}.pt"),
        "best_checkpoint": str(best_checkpoint_path) if best_checkpoint_path else None,
        "best_fixed_estimated_bits_per_symbol": best_fixed_loss, "log": str(log_path),
    }
    (run_dir / f"{args.variant}_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("m1hp", "m2hp", "m3hp"), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--ids-json", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--init-from", type=Path)
    args = parser.parse_args()
    print(json.dumps(train(args), sort_keys=True))


if __name__ == "__main__":
    main()
