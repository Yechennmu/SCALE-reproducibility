"""Warm-start and train the MRI flat models on active Rice symbols."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .codec_mri import _fine_to_coarse
from .codec_mri_flat import (
    BASE_VARIANT, MriFlatModel, phase_context, phase_features, quantized_mean,
    rice_log2_scale, rice_parameters,
)
from .codec_mri_v2 import VALUE_SCALE, _base_scale
from .learned_model_mri_v2 import parameter_count
from .polyphase import stage_positions
from .train_mri_v2 import (
    GROUP, LEVELS, SEED, _warm_start, build_fixed_descriptors, build_schedule,
    load_case, seed_all,
)


FROZEN_SPLIT = Path(__file__).with_name("split_frozen_mri.csv")
DEFAULT_IDS = Path(__file__).with_name("mri_train_ids.json")
PREDECESSOR = {"m1flat": "m1v2", "m2flat": "m1flat", "m3flat": "m2flat"}


def _rice_length(symbols, k):
    zigzag = torch.where(symbols >= 0, 2 * symbols, -2 * symbols - 1)
    return (zigzag >> k) + 1 + k


def rice_rate(residual, mean, base_scale, log_scale=None):
    """Use the exact Rice length forward and surrogate slopes backward."""
    continuous_k = rice_log2_scale(base_scale, log_scale)
    k = rice_parameters(continuous_k)
    symbols = residual.to(torch.int64) - quantized_mean(mean)
    bits = _rice_length(symbols, k).to(torch.float32)
    mean_slope = (_rice_length(symbols - 1, k) - _rice_length(symbols + 1, k)).to(torch.float32) * 0.5
    bits = bits + (mean - mean.detach()) * mean_slope
    if log_scale is not None:
        zigzag = torch.where(symbols >= 0, 2 * symbols, -2 * symbols - 1).to(torch.float32)
        smooth = zigzag * torch.exp2(-continuous_k) + continuous_k
        bits = bits + (smooth - smooth.detach())
    return bits


def _cohorts(ids_path):
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    with FROZEN_SPLIT.open(newline="", encoding="utf-8") as handle:
        split = {row["case_id"]: row["split"] for row in csv.DictReader(handle)}
    for label, expected in (("train", 40), ("val", 12)):
        cases = ids[f"{label}_ids"]
        if len(cases) != expected or len(set(cases)) != expected:
            raise ValueError(f"expected {expected} distinct {label} cases")
        if any(split.get(case) != label for case in cases):
            raise ValueError(f"case outside the frozen {label} split")
    return ids["train_ids"], ids["val_ids"]


def sample_from_descriptor(cache_dir, case_id, descriptor, variant, value_scale):
    t1, t2, flair = load_case(cache_dir, case_id)
    layer, level, stage = (descriptor[key] for key in ("layer", "level", "stage"))
    work = _fine_to_coarse(flair[layer], LEVELS)[level]
    refs = tuple(_fine_to_coarse(ref[layer], LEVELS)[level] for ref in (t1, t2))
    previous = _fine_to_coarse(flair[layer - 1], LEVELS)[level] if variant == "m3flat" else None
    positions = stage_positions(work.shape)[stage == "B"]
    candidates, prediction, values, valid = phase_context(work, positions, stage, previous)
    residual = work[positions[:, 0], positions[:, 1]].astype(np.int64) - prediction
    # Candidate exceptions are transmitted and contribute to the active loss.
    active = ~candidates | (residual != 0)
    features, mask = phase_features(work, stage, refs, previous, value_scale)
    return features, mask, positions[active], residual[active], _base_scale(values[active], valid[active])


def _sample_bits(model, sample, device):
    features, mask, positions, residual, scale = sample
    if not len(positions):
        return None
    mean, log_scale = model.flat_outputs(
        torch.from_numpy(features[None]).to(device), torch.from_numpy(mask).to(device), positions,
    )
    return rice_rate(torch.from_numpy(residual).to(device), mean, torch.from_numpy(scale).to(device), log_scale)


@torch.no_grad()
def estimate(model, samples, device):
    model.eval()
    bits, symbols = 0.0, 0
    for sample in samples:
        rates = _sample_bits(model, sample, device)
        if rates is not None:
            bits += rates.double().sum().item()
            symbols += rates.numel()
    if not symbols:
        raise ValueError("fixed descriptors contain no active Rice symbols")
    return bits / symbols


def _warm_model(variant, init_from):
    checkpoint = torch.load(init_from, map_location="cpu", weights_only=True)
    predecessor = checkpoint["variant"]
    if predecessor != PREDECESSOR[variant]:
        raise ValueError(f"{variant} requires a {PREDECESSOR[variant]} checkpoint")
    config = checkpoint.get("config", {})
    model = MriFlatModel(variant, int(config.get("hidden", 32)), float(config.get("value_scale", VALUE_SCALE)))
    if variant == "m1flat":
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    elif variant == "m2flat":
        _warm_start(model, dict(checkpoint, variant=BASE_VARIANT[predecessor]))
    else:
        missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
        prior_keys = {key for key in model.state_dict() if key.startswith("scale_prior.")}
        if set(missing) != prior_keys or unexpected:
            raise ValueError("M2_flat checkpoint does not match the M3_flat mean predictor")
    return model


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def train(args, *, sample=sample_from_descriptor, warm_model=_warm_model):
    if args.steps < 1:
        raise ValueError("steps must be positive")
    seed_all(SEED)
    train_ids, val_ids = _cohorts(args.ids_json)
    device = torch.device(args.device)
    model = warm_model(args.variant, args.init_from).to(device)
    schedule = build_schedule(len(train_ids), args.steps)
    descriptors = build_fixed_descriptors(val_ids)
    fixed_ids = val_ids[:len(descriptors)]
    fixed_samples = [
        sample(args.cache_dir, case, descriptor, args.variant, model.value_scale)
        for case, descriptor in zip(fixed_ids, descriptors)
    ]
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    prefix = run / args.variant
    config = dict(
        variant=args.variant, hidden=model.hidden, value_scale=model.value_scale, seed=SEED,
        steps=args.steps, device=str(device), group=GROUP, levels=LEVELS, learning_rate=5e-5,
        eta_min=1e-6, gradient_clip_norm=1.0, init_from=str(args.init_from),
        fixed_val_ids=fixed_ids, fixed_descriptors=descriptors, parameter_count=parameter_count(model),
    )
    _write_json(prefix.with_name(prefix.name + "_config.json"), config)
    _write_json(prefix.with_name(prefix.name + "_schedule.json"), schedule)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=config["eta_min"])
    best_rate, best_step = float("inf"), None
    best_path = prefix.with_name(prefix.name + "_best.pt")
    start = perf_counter()
    log_path = prefix.with_name(prefix.name + "_training.jsonl")
    with log_path.open("w", encoding="utf-8") as log:
        for step, descriptor in enumerate(schedule, start=1):
            model.train()
            case_id = train_ids[descriptor["case_index"]]
            training_sample = sample(args.cache_dir, case_id, descriptor, args.variant, model.value_scale)
            optimizer.zero_grad(set_to_none=True)
            rates = _sample_bits(model, training_sample, device)
            record = dict(step=step, active_symbols=0, learning_rate=scheduler.get_last_lr()[0])
            if rates is not None:
                loss = rates.mean()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
                record.update(loss_bits=loss.item(), active_symbols=rates.numel(), gradient_norm_before_clip=norm.item())
            optimizer.step()
            scheduler.step()
            if step % 2000 == 0 or step == args.steps:
                fixed_rate = estimate(model, fixed_samples, device)
                if not np.isfinite(fixed_rate):
                    raise RuntimeError("non-finite fixed Rice estimate")
                checkpoint = dict(
                    variant=args.variant, step=step, seed=SEED,
                    config=dict(hidden=model.hidden, value_scale=model.value_scale),
                    state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()},
                )
                path = prefix.with_name(f"{prefix.name}_step{step:05d}.pt")
                torch.save(checkpoint, path)
                record.update(checkpoint=str(path), fixed_estimated_bits_per_symbol=fixed_rate)
                if fixed_rate < best_rate:
                    best_rate, best_step = fixed_rate, step
                    torch.save(checkpoint, best_path)
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()
    summary = dict(
        variant=args.variant, steps=args.steps, best_step=best_step, seconds=perf_counter() - start,
        best_checkpoint=str(best_path), best_fixed_estimated_bits_per_symbol=best_rate,
        last_checkpoint=str(path), last_fixed_estimated_bits_per_symbol=fixed_rate,
    )
    _write_json(prefix.with_name(prefix.name + "_summary.json"), summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(BASE_VARIANT), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--ids-json", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--init-from", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--device", default="cuda:0")
    print(json.dumps(train(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
