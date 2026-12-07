"""Screen M2 training settings using the frozen anchor-free Rice objective."""

import argparse
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .codec_mri_flat import load_checkpoint, phase_context, phase_features, quantized_mean
from .codec_mri_flatfinal import FROZEN_M2_CHECKPOINT_SHA256, FROZEN_M2_LEVELS
from .no_anchor_rice import frozen_rice_k, neighborhood_scale
from .polyphase import stage_positions
from .train_mri_flat import DEFAULT_IDS, _cohorts, _rice_length, load_case, seed_all


ROOT = Path(__file__).resolve().parents[1]
PINNED = ROOT / "runs_flat/frozen_m2/m2flat_best.pt"
TUNING = ("BraTS2021_00036", "BraTS2021_00104", "BraTS2021_00140")
DEFAULTS = {"lr": 5e-5, "eta_min": 1e-6, "grad_clip": 1.0}
GRID = {"lr": (1e-5, 2.5e-5, 5e-5, 1e-4), "eta_min": (1e-7, 1e-6, 5e-6),
        "grad_clip": (0.3, 1.0, 3.0)}
SCREEN_STEPS = 1000
JOINT_STEPS = 1600
FINAL_STEPS = 5000


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


@lru_cache(maxsize=55)
def case_volumes(cache, case):
    return load_case(cache, case)


@lru_cache(maxsize=96)
def sample(cache, descriptor, value_scale):
    case, layer, level, stage = descriptor
    t1, t2, flair = case_volumes(cache, case)
    stride = 1 << level
    raw = flair[layer, ::stride, ::stride]
    first = t1[layer, ::stride, ::stride]
    second = t2[layer, ::stride, ::stride]
    foreground = first > 0 if t1.max() >= 1 else np.ones(first.shape, dtype=bool)
    previous = np.where(t1[layer - 1] > 0, flair[layer - 1], 0) if layer else None
    return phase_sample(raw, foreground, (first, second), previous, level, stage, value_scale)


def phase_sample(raw, foreground, refs, previous, level, stage, value_scale):
    work = np.where(foreground, raw, 0)
    positions = stage_positions(work.shape)[stage == "B"]
    rows, cols = positions.T
    positions = positions[foreground[rows, cols]]
    flat, med, _, _ = phase_context(work, positions, stage, None)
    active = ~flat
    targets = positions[active]
    if not len(targets):
        return None
    rows, cols = targets.T
    k = frozen_rice_k(neighborhood_scale(work, previous, targets, stage, level))
    features, causal = phase_features(work, stage, refs, None, value_scale)
    residual = work[rows, cols].astype(np.int64) - med[active]
    return features, causal, targets, residual, k


def fixed_descriptors(cache, cases):
    descriptors = []
    for case in cases:
        t1, _, _ = case_volumes(cache, case)
        foreground = np.flatnonzero(np.any(t1 > 0, axis=(1, 2)))
        for index in np.rint(np.linspace(0, len(foreground) - 1, 7)).astype(int):
            layer = int(foreground[index])
            descriptors.extend((case, layer, level, stage)
                               for level in range(FROZEN_M2_LEVELS) for stage in ("A", "B"))
    return descriptors


def training_schedule(cache, cases):
    rng = np.random.default_rng(42)
    layers = {case: np.flatnonzero(np.any(case_volumes(cache, case)[0] > 0, axis=(1, 2))) for case in cases}
    schedule = []
    for _ in range(FINAL_STEPS):
        case = cases[int(rng.integers(len(cases)))]
        layer = int(rng.choice(layers[case]))
        level = int(rng.choice(FROZEN_M2_LEVELS, p=(0.65, 0.20, 0.10, 0.05)))
        stage = "B" if rng.random() < 2 / 3 else "A"
        schedule.append((case, layer, level, stage))
    return schedule


def compute_bits(model, current, device):
    features, causal, targets, residual, k = current
    mean, _ = model.flat_outputs(torch.from_numpy(features[None]).to(device),
                                 torch.from_numpy(causal).to(device), targets)
    k = torch.from_numpy(k).to(device)
    symbols = torch.from_numpy(residual).to(device) - quantized_mean(mean)
    return _rice_length(symbols, k), mean, symbols, k


@torch.no_grad()
def fixed_score(model, samples, device):
    model.eval()
    size = count = 0
    for current in samples:
        bits, _, _, _ = compute_bits(model, current, device)
        size += (int(bits.sum().item()) + 7) // 8
        count += bits.numel()
    return dict(bytes=size, symbols=count, bits_per_symbol=8 * size / count)


def trial(name, params, steps, args, starting_state, value_scale, schedule, fixed):
    seed_all(42)
    model, _ = load_checkpoint(PINNED)
    model.load_state_dict(starting_state)
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=params["eta_min"])
    directory = args.output / name
    directory.mkdir(exist_ok=True)
    log_path = directory / "result.json"
    if log_path.exists():
        prior = json.loads(log_path.read_text())
        if prior["params"] != params or prior["steps"] != steps:
            raise ValueError(f"existing trial has a different configuration: {name}")
        return prior
    start = perf_counter()
    measurements = [dict(step=0, **fixed_score(model, fixed, args.device))]
    best = measurements[0]
    out = directory / "m2flat_best.pt"
    for step, descriptor in enumerate(schedule[:steps], 1):
        current = sample(args.cache, descriptor, value_scale)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if current is not None:
            bits, mean, symbols, k = compute_bits(model, current, args.device)
            slope = (_rice_length(symbols - 1, k) - _rice_length(symbols + 1, k)).float() * 0.5
            loss = (bits.float() + (mean - mean.detach()) * slope).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params["grad_clip"], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % 200 == 0 or step == steps:
            score = dict(step=step, **fixed_score(model, fixed, args.device))
            measurements.append(score)
            if score["bytes"] < best["bytes"]:
                best = score
                torch.save(dict(variant="m2flat", step=step, seed=42,
                                config=dict(hidden=model.hidden, value_scale=model.value_scale),
                                state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()}), out)
    result = dict(trial=name, params=params, steps=steps, best=best, fixed_estimates=measurements,
                  checkpoint=str(out if best["step"] else PINNED), elapsed_seconds=perf_counter() - start)
    write_json(log_path, result)
    print(json.dumps(result, ensure_ascii=True), flush=True)
    return result


def score_key(row):
    return row["best"]["bytes"], row["best"]["step"] == 0, row["trial"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    assert sha256(PINNED.read_bytes()).hexdigest() == FROZEN_M2_CHECKPOINT_SHA256
    train_ids, val_ids = _cohorts(DEFAULT_IDS)
    assert set(TUNING) <= set(val_ids)
    model, _ = load_checkpoint(PINNED)
    starting_state, value_scale = model.state_dict(), model.value_scale
    descriptors = fixed_descriptors(args.cache, TUNING)
    fixed = [value for descriptor in descriptors if (value := sample(args.cache, descriptor, value_scale)) is not None]
    schedule = training_schedule(args.cache, train_ids)
    study = dict(seed=42, initial_sha256=FROZEN_M2_CHECKPOINT_SHA256, fixed_descriptors=descriptors,
                 training_ids=train_ids, tuning_ids=TUNING, held_out_ids=[case for case in val_ids if case not in TUNING],
                 single=[], joint=[], final=[], screen_steps=SCREEN_STEPS, joint_steps=JOINT_STEPS,
                 final_steps=FINAL_STEPS, fixed_estimate_interval=200,
                 schedule_sha256=sha256(json.dumps(schedule).encode()).hexdigest())
    outfile = args.output / "study.json"

    def run(name, params, steps, phase):
        result = trial(name, params, steps, args, starting_state, value_scale, schedule, fixed)
        study[phase].append(result)
        write_json(outfile, study)
        return result

    reference = run("single_baseline", DEFAULTS, SCREEN_STEPS, "single")
    candidates = {}
    for field, values in GRID.items():
        rows = [reference]
        for index, value in enumerate(values):
            if value != DEFAULTS[field]:
                rows.append(run(f"single_{field}_{index}", dict(DEFAULTS, **{field: value}), SCREEN_STEPS, "single"))
        candidates[field] = [row["params"][field] for row in sorted(rows, key=score_key)[:2]]
    study["single_axis_promoted_values"] = candidates
    write_json(outfile, study)

    for index, values in enumerate(product(*candidates.values())):
        run(f"joint_{index}", dict(zip(candidates, values)), JOINT_STEPS, "joint")
    top = sorted(study["joint"], key=score_key)[:2]
    for index, row in enumerate(top):
        run(f"final_{index}", row["params"], FINAL_STEPS, "final")
    study["selected"] = min(study["joint"] + study["final"], key=score_key)
    study["initial_fixed_estimate"] = reference["fixed_estimates"][0]
    write_json(outfile, study)
    print("Search complete:", study["selected"]["trial"], flush=True)


if __name__ == "__main__":
    main()
