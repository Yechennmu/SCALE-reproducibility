"""Fit the Flat-Final M2 mean predictor to T1 or T2."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from .brain_mask import extract_and_smooth_brain_mask
from .codec_mri_flat import load_checkpoint
from .codec_mri_flatfinal import FROZEN_M2_CLOSING_RADIUS, FROZEN_M2_LEVELS, MASK_THRESHOLD_RATIO
from .search_frozen_m2_training import ROOT, TUNING, fixed_score, phase_sample, write_json
from .search_frozen_m2_training_r2 import SCALE_PROBABILITIES, training_loss
from .train_mri_flat import DEFAULT_IDS, _cohorts, seed_all


INITIAL = ROOT / "runs_flat/frozen_m2_training_r2/m2flat_best.pt"
MODES = ("t1", "mask-only")
SEED = 42
STEPS = 1600
CHECKPOINTS = (0, 48, 100, 200, 400, 800, 1200, STEPS)
LR = 5e-5
ETA_MIN = 1e-6
GRAD_CLIP = 0.3


@lru_cache(maxsize=52)
def volumes(cache, case, sequence):
    t1 = np.load(cache / f"{case}_t1.npy", mmap_mode="r", allow_pickle=False)
    target = t1 if sequence == "T1" else np.load(cache / f"{case}_t2.npy", mmap_mode="r", allow_pickle=False)
    return t1, target


@lru_cache(maxsize=52)
def mask(cache, case, sequence):
    t1, _ = volumes(cache, case, sequence)
    if sequence == "T1":
        return t1 != 0
    return extract_and_smooth_brain_mask(t1, MASK_THRESHOLD_RATIO, FROZEN_M2_CLOSING_RADIUS)


@lru_cache(maxsize=96)
def training_sample(cache, descriptor, value_scale, sequence, use_t1):
    case, layer, level, stage = descriptor
    t1, target = volumes(cache, case, sequence)
    foreground = mask(cache, case, sequence)
    stride = 1 << level
    raw = target[layer, ::stride, ::stride]
    zero = np.zeros_like(raw)
    reference = t1[layer, ::stride, ::stride] if use_t1 else zero
    previous = np.where(foreground[layer - 1], target[layer - 1], 0) if layer else None
    return phase_sample(raw, foreground[layer, ::stride, ::stride], (reference, zero),
                        previous, level, stage, value_scale)


def descriptors(cache, training_ids, sequence):
    rng = np.random.default_rng(SEED)
    layers = {case: np.flatnonzero(np.any(mask(cache, case, sequence), axis=(1, 2)))
              for case in (*training_ids, *TUNING)}
    fixed = []
    for case in TUNING:
        foreground = layers[case]
        chosen = np.unique(np.rint(np.linspace(0, len(foreground) - 1, 15)).astype(int))
        fixed.extend((case, int(layer), level, stage)
                     for layer in foreground[chosen]
                     for level in range(FROZEN_M2_LEVELS) for stage in ("A", "B"))
    schedule = []
    for _ in range(STEPS):
        case = training_ids[int(rng.integers(len(training_ids)))]
        layer = int(rng.choice(layers[case]))
        level = int(rng.choice(FROZEN_M2_LEVELS, p=SCALE_PROBABILITIES["reference"]))
        stage = "B" if rng.random() < 2 / 3 else "A"
        schedule.append((case, layer, level, stage))
    return fixed, schedule


def train(args, mode, fixed_descriptors, schedule):
    seed_all(SEED)
    model, _ = load_checkpoint(INITIAL)
    model.to(args.device)
    use_t1 = mode == "t1"
    fixed = [current for descriptor in fixed_descriptors
             if (current := training_sample(args.cache, descriptor, model.value_scale, args.sequence, use_t1)) is not None]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=ETA_MIN)
    output = args.output / f"{mode}.pt"

    def evaluate(step):
        return dict(step=step, **fixed_score(model, fixed, args.device))

    def save(step):
        torch.save(dict(variant="m2flat", step=step, seed=SEED,
                        config=dict(hidden=model.hidden, value_scale=model.value_scale),
                        state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()}),
                   output)

    best = evaluate(0)
    estimates = [best]
    save(0)
    for step, descriptor in enumerate(schedule, 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        current = training_sample(args.cache, descriptor, model.value_scale, args.sequence, use_t1)
        if current is not None:
            loss = training_loss(model, current, args.device, "smooth_rice") / len(current[3])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        if step in CHECKPOINTS:
            estimate = evaluate(step)
            estimates.append(estimate)
            if estimate["bytes"] < best["bytes"]:
                best = estimate
                save(step)
            print(f"{mode} step={step} Rice bytes={estimate['bytes']}", flush=True)

    return dict(mode=mode, best=best, estimates=estimates, checkpoint=str(output),
                checkpoint_sha256=sha256(output.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", choices=("T1", "T2"), default="T2")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.cache, args.output = args.cache.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    initial_sha = sha256(INITIAL.read_bytes()).hexdigest()
    profile = json.loads(INITIAL.with_name("profile.json").read_text(encoding="utf-8"))
    if initial_sha != profile["sha256"][INITIAL.name]:
        raise ValueError("FLAIR initialization checkpoint differs from the frozen profile")
    train_ids, val_ids = _cohorts(DEFAULT_IDS)
    if not set(TUNING) <= set(val_ids):
        raise ValueError("tuning cases must be within the frozen validation split")
    fixed, schedule = descriptors(args.cache, train_ids, args.sequence)
    study = dict(
        sequence=args.sequence, initial_sha256=initial_sha, seed=SEED, training_ids=train_ids, tuning_ids=TUNING,
        validation_ids=val_ids, fixed_descriptors=fixed, checkpoints=CHECKPOINTS,
        schedule_sha256=sha256(json.dumps(schedule).encode()).hexdigest(),
        params=dict(lr=LR, eta_min=ETA_MIN, grad_clip=GRAD_CLIP, weight_decay=0.01,
                    optimizer="AdamW", schedule="cosine", loss="smooth_rice"),
        trials=[],
    )
    for mode in ("self-mask",) if args.sequence == "T1" else MODES:
        study["trials"].append(train(args, mode, fixed, schedule))
        write_json(args.output / "training.json", study)


if __name__ == "__main__":
    main()
