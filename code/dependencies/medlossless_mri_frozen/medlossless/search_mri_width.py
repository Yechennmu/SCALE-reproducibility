"""Compare M2 network widths on FLAIR with the frozen codec."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from .codec_mri_flat import MriFlatModel, load_checkpoint
from .search_frozen_m2_training import ROOT, TUNING, fixed_score, sample, write_json
from .search_frozen_m2_training_r2 import training_descriptors, training_loss, tuning_descriptors
from .train_mri_flat import DEFAULT_IDS, _cohorts, seed_all


WIDTHS = (16, 32, 48)
CHECKPOINTS = (0, 200, 400, 800, 1600, 2400, 3200, 4000)
SEED = 42
VALUE_SCALE = 4096.0
PINNED = ROOT / "runs_flat/frozen_m2_training_r2/m2flat_best.pt"
WARM_CHECKPOINTS = (0, 24, 48, 100, 200, 300, 400)


def widen_from_checkpoint(model):
    reference, _ = load_checkpoint(PINNED)
    source = reference.state_dict()
    target = model.state_dict()
    for name, old in source.items():
        new = target[name]
        if new.ndim == 4 and new.shape[1] > old.shape[1]:
            # Existing output channels initially ignore the extra input channels.
            new[:old.shape[0], old.shape[1]:] = 0
        original_channels = tuple(slice(size) for size in old.shape)
        new[original_channels] = old
    model.load_state_dict(target)


def train(width, args, schedule, descriptors, identity):
    path = args.output / f"width-{width}-training.json"
    checkpoint = args.output / f"width-{width}.pt"
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["protocol"] != identity or result["width"] != width:
            raise ValueError(f"Training configuration differs from {path}")
        if sha256(checkpoint.read_bytes()).hexdigest() != result["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash differs from {path}")
        return result

    start = perf_counter()
    seed_all(SEED)
    model = MriFlatModel("m2flat", hidden=width, value_scale=VALUE_SCALE)
    if args.warm_start:
        widen_from_checkpoint(model)
    model.to(args.device)
    fixed = [current for descriptor in descriptors
             if (current := sample(args.cache, descriptor, VALUE_SCALE)) is not None]
    settings = identity["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(schedule), eta_min=settings["eta_min"])
    history = []
    best = None

    def measure(step):
        nonlocal best
        score = dict(step=step, **fixed_score(model, fixed, args.device))
        history.append(score)
        if best is None or score["bytes"] < best["bytes"]:
            best = score
            torch.save(dict(variant="m2flat", step=step, seed=SEED,
                            config=dict(hidden=width, value_scale=VALUE_SCALE),
                            state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()}),
                       checkpoint)
        print(f"width={width} step={step} fixed Rice bytes={score['bytes']}", flush=True)

    measure(0)
    for step, descriptor in enumerate(schedule, 1):
        model.train()
        current = sample(args.cache, descriptor, VALUE_SCALE)
        if current is not None:
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, current, args.device, "smooth_rice") / len(current[3])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        if step in identity["candidate_steps"]:
            measure(step)

    result = dict(width=width, protocol=identity, parameters=sum(p.numel() for p in model.parameters()),
                  checkpoint_file=checkpoint.name, checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                  checkpoint_bytes=checkpoint.stat().st_size, seconds=perf_counter() - start,
                  best=best, measurements=history)
    write_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warm-start", action="store_true", help="continue 32 and widen to 48 from frozen weights")
    args = parser.parse_args()
    args.cache, args.output = args.cache.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True

    train_ids, val_ids = _cohorts(DEFAULT_IDS)
    if not set(TUNING) <= set(val_ids):
        raise ValueError("Tuning cases must be within the frozen validation cohort")
    widths = (32, 48) if args.warm_start else WIDTHS
    checkpoints = WARM_CHECKPOINTS if args.warm_start else CHECKPOINTS
    schedule = training_descriptors(args.cache, tuple(train_ids), SEED, "reference", steps=checkpoints[-1])
    descriptors = tuple(tuning_descriptors(args.cache))
    profile = json.loads(PINNED.with_name("profile.json").read_text(encoding="utf-8"))
    settings = {key: profile["params"][key] for key in ("lr", "eta_min", "grad_clip", "weight_decay")}
    initialization = ("frozen M2 weights, zero connections from new inputs to existing outputs"
                      if args.warm_start else "from scratch with M2 defaults and zero-initialized mean head")
    identity = dict(widths=list(widths), candidate_steps=list(checkpoints), seed=SEED, device=args.device,
                    initialization=initialization,
                    train_ids=train_ids, validation_ids=val_ids, tuning_ids=list(TUNING),
                    split_sha256=profile["split_sha256"], optimizer=settings, loss="smooth_rice",
                    schedule_sha256=sha256(json.dumps(schedule).encode()).hexdigest(),
                    schedule_descriptors=len(schedule), torch_version=str(torch.__version__))
    if args.warm_start:
        initial_sha = sha256(PINNED.read_bytes()).hexdigest()
        if initial_sha != profile["sha256"][PINNED.name]:
            raise ValueError("Frozen weight hash differs from the profile")
        identity["initial_sha256"] = initial_sha
    trials = []
    for width in widths:
        trials.append(train(width, args, schedule, descriptors, identity))
        write_json(args.output / "study.json", dict(protocol=identity, trials=trials))


if __name__ == "__main__":
    main()
