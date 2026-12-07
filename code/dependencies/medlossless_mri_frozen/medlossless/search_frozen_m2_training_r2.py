"""Tune warm-start training from the frozen M2 round-one winner."""

import argparse
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .codec_mri_flat import load_checkpoint
from .codec_mri_flatfinal import FROZEN_M2_LEVELS
from .search_frozen_m2_training import (
    ROOT, TUNING, case_volumes, compute_bits, fixed_score, sample, write_json,
)
from .train_mri_flat import DEFAULT_IDS, _cohorts, _rice_length, seed_all


PINNED = ROOT / "runs_flat/frozen_m2_training_r1/m2flat_best.pt"
DESCRIPTORS = 400
CHECKPOINTS = (0, 12, 24, 48, 76, 100, 152, 200, 300, 400)
SEEDS = (42, 73, 109)
BASE = dict(lr=5e-5, eta_min=1e-6, grad_clip=0.3, weight_decay=0.01,
            schedule="cosine", accumulation=1, sampling="reference", loss="rice")
GRID = dict(lr=(2.5e-6, 1e-5, 2.5e-5), eta_min=(5e-6,), grad_clip=(0.1, 1.0),
            weight_decay=(0.0, 0.1), schedule=("constant", "warmup_cosine"),
            accumulation=(4,), sampling=("fine", "uniform"), loss=("smooth_rice",))
SCALE_PROBABILITIES = {
    "reference": (0.65, 0.20, 0.10, 0.05),
    "fine": (0.85, 0.10, 0.04, 0.01),
    "uniform": (0.25, 0.25, 0.25, 0.25),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=64)
def foreground_layers(cache, case):
    t1, _, _ = case_volumes(cache, case)
    return np.flatnonzero(np.any(t1 > 0, axis=(1, 2)))


def tuning_descriptors(cache):
    for case in TUNING:
        foreground = foreground_layers(cache, case)
        indexes = np.unique(np.rint(np.linspace(0, len(foreground) - 1, 15)).astype(int))
        for layer in foreground[indexes].tolist():
            for level in range(FROZEN_M2_LEVELS):
                for stage in ("A", "B"):
                    yield case, layer, level, stage


@lru_cache(maxsize=12)
def training_descriptors(cache, cases, seed, sampling, *, steps=DESCRIPTORS):
    rng = np.random.default_rng(seed)
    descriptors = []
    for _ in range(steps):
        case = cases[int(rng.integers(len(cases)))]
        layer = int(rng.choice(foreground_layers(cache, case)))
        level = int(rng.choice(FROZEN_M2_LEVELS, p=SCALE_PROBABILITIES[sampling]))
        stage = "B" if rng.random() < 2 / 3 else "A"
        descriptors.append((case, layer, level, stage))
    return tuple(descriptors)


def training_loss(model, current, device, loss):
    if loss == "smooth_rice":
        features, causal, targets, residual, k = current
        mean, _ = model.flat_outputs(torch.from_numpy(features[None]).to(device),
                                     torch.from_numpy(causal).to(device), targets)
        residual = torch.from_numpy(residual).to(device=device, dtype=mean.dtype)
        scale = torch.exp2(torch.from_numpy(k).to(device=device, dtype=mean.dtype))
        error = 2 * (residual - mean) / scale
        return (torch.sqrt(error.square() + 0.25) - 0.5).sum()
    bits, mean, symbols, k = compute_bits(model, current, device)
    slope = (_rice_length(symbols - 1, k) - _rice_length(symbols + 1, k)).float() * 0.5
    return (bits.float() + (mean - mean.detach()) * slope).sum()


def make_scheduler(optimizer, params):
    updates = DESCRIPTORS // params["accumulation"]
    if params["schedule"] == "constant":
        return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1, total_iters=updates)
    if params["schedule"] == "warmup_cosine":
        warmup = max(1, updates // 10)
        warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, updates - warmup, eta_min=params["eta_min"],
        )
        return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, decay], milestones=[warmup])
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=params["eta_min"])


def run_trial(name, params, seed, args, train_ids, fixed, initial):
    schedule = training_descriptors(args.cache, train_ids, seed, params["sampling"])
    if params["schedule"] != "constant" and params["eta_min"] > params["lr"]:
        raise ValueError("cosine minimum learning rate exceeds initial learning rate")
    directory = args.output / f"{name}_seed{seed}"
    directory.mkdir(exist_ok=True)
    record = directory / "result.json"
    identity = dict(params=params, seed=seed, descriptors=DESCRIPTORS, initial=initial,
                    schedule_sha256=sha256(json.dumps(schedule).encode()).hexdigest())
    if record.exists():
        existing = json.loads(record.read_text(encoding="utf-8"))
        if any(existing[key] != value for key, value in identity.items()):
            raise ValueError(f"existing results have a different configuration: {record}")
        if digest(Path(existing["checkpoint"])) != existing["checkpoint_sha256"]:
            raise ValueError(f"checkpoint does not match existing results: {record}")
        return existing

    start = perf_counter()
    seed_all(seed)
    model, _ = load_checkpoint(PINNED)
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    scheduler = make_scheduler(optimizer, params)
    accumulation = params["accumulation"]
    output = directory / "m2flat_best.pt"
    history = [dict(descriptors=0, updates=0, **initial)]
    best = history[0]
    for end in range(accumulation, DESCRIPTORS + 1, accumulation):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch = [current for descriptor in schedule[end - accumulation:end]
                 if (current := sample(args.cache, descriptor, model.value_scale)) is not None]
        count = sum(len(current[3]) for current in batch)
        for current in batch:
            (training_loss(model, current, args.device, params["loss"]) / count).backward()
        if count:
            torch.nn.utils.clip_grad_norm_(model.parameters(), params["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        if end in CHECKPOINTS:
            score = dict(descriptors=end, updates=end // accumulation,
                         **fixed_score(model, fixed, args.device))
            history.append(score)
            if score["bytes"] < best["bytes"]:
                best = score
                torch.save(dict(variant="m2flat", step=score["updates"], seed=seed,
                                config=dict(hidden=model.hidden, value_scale=model.value_scale),
                                state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()}),
                           output)
    checkpoint = output if best["descriptors"] else PINNED
    result = dict(identity, trial=name, best=best, measurements=history, checkpoint=str(checkpoint),
                  checkpoint_sha256=digest(checkpoint), elapsed_seconds=perf_counter() - start)
    write_json(record, result)
    print(f"{name} seed={seed}: {best['bytes']} Rice bytes, {best['updates']} updates", flush=True)
    return result


def rank(row):
    return row["best"]["bytes"], row["best"]["descriptors"], row["trial"]


def joint_parameters(single):
    baseline = single[0]
    axis_winners = []
    for axis in GRID:
        rows = [row for row in single if row["params"][axis] != BASE[axis]]
        top = min(rows, key=rank)
        if top["best"]["bytes"] < baseline["best"]["bytes"]:
            axis_winners.append((axis, top))
    axis_winners.sort(key=lambda item: rank(item[1]))
    primary = [(key, row["params"][key]) for key, row in axis_winners[:4]]
    proposals = [dict(BASE, **dict(pair)) for pair in combinations(primary, 2)]
    if len(primary) >= 3:
        proposals.append(dict(BASE, **dict(primary)))
    for lr in (5e-5, 1e-5):
        proposals.append(dict(BASE, lr=lr, eta_min=5e-6, grad_clip=0.1))
    unique = []
    for params in proposals:
        if params in unique or params["lr"] < params["eta_min"]:
            continue
        if params["schedule"] == "constant" and params["eta_min"] != BASE["eta_min"]:
            continue
        unique.append(params)
    return unique


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.cache = args.cache.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True

    profile = json.loads(PINNED.with_name("profile.json").read_text(encoding="utf-8"))
    initial_sha = digest(PINNED)
    if initial_sha != profile["sha256"][PINNED.name]:
        raise ValueError("round-one checkpoint does not match its frozen profile")
    train_ids, validation_ids = _cohorts(DEFAULT_IDS)
    if train_ids != tuple(profile["train_ids"]) and list(train_ids) != profile["train_ids"]:
        raise ValueError("training split differs from the frozen profile")
    if not set(TUNING) <= set(validation_ids):
        raise ValueError("tuning cases must be within the frozen validation split")
    descriptors = list(tuning_descriptors(args.cache))
    model, _ = load_checkpoint(PINNED)
    fixed = [current for descriptor in descriptors
             if (current := sample(args.cache, descriptor, model.value_scale)) is not None]
    initial = fixed_score(model.to(args.device), fixed, args.device)
    del model
    study = dict(initial_checkpoint=str(PINNED), initial_sha256=initial_sha, initial=initial,
                 descriptors_per_trial=DESCRIPTORS, checkpoint_intervals=CHECKPOINTS, seeds=SEEDS,
                 device=args.device, tuning_descriptors=descriptors, training_ids=train_ids,
                 tuning_ids=TUNING, held_out_ids=[case for case in validation_ids if case not in TUNING],
                 grid=GRID, baseline_params=BASE, scale_probabilities=SCALE_PROBABILITIES,
                 single=[], joint=[], confirmation=[])
    study_path = args.output / "study.json"

    def run(name, params, phase, seed=SEEDS[0]):
        result = run_trial(name, params, seed, args, tuple(train_ids), fixed, initial)
        study[phase].append(result)
        write_json(study_path, study)
        return result

    run("continuation", BASE, "single")
    for axis, values in GRID.items():
        for index, value in enumerate(values):
            run(f"{axis}_{index}", dict(BASE, **{axis: value}), "single")
    for index, params in enumerate(joint_parameters(study["single"])):
        run(f"joint_{index}", params, "joint")

    finalists = [min(study[stage], key=rank) for stage in ("single", "joint")]
    for row in finalists:
        checks = [row]
        for seed in SEEDS[1:]:
            checks.append(run(row["trial"], row["params"], "confirmation", seed))
        row["three_seed_bytes"] = [check["best"]["bytes"] for check in checks]
        row["median_bytes"] = median(row["three_seed_bytes"])
    study["finalists"] = finalists
    study["selected_on_tuning_samples"] = min(finalists, key=lambda row: (row["median_bytes"], rank(row)))["trial"]
    write_json(study_path, study)
    print(f"Search complete: {study['selected_on_tuning_samples']}", flush=True)


if __name__ == "__main__":
    main()
