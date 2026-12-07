"""Fit the existing M2 Flat-Final network to single-sequence TRABIT MRI."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from prepare_trabit import save_json


SEED = 42
VALUE_SCALE = 4096.0
LEVELS = 5
SCALE_WEIGHTS = (0.62, 0.20, 0.10, 0.05, 0.03)


@lru_cache(maxsize=64)
def volume(cache, case):
    return np.load(cache / f'{case:08d}.npy', mmap_mode='r', allow_pickle=False)


@lru_cache(maxsize=32)
def positions_for(shape, stage):
    from medlossless.polyphase import stage_positions

    return stage_positions(shape)[stage == 'B']


def phase_sample(cache, descriptor, *, components=False):
    from medlossless.codec_mri_flat import phase_features
    from medlossless.no_anchor_rice import neighborhood_components, profile_rice_k
    from medlossless.polyphase import med_neighbors
    from medlossless.predictor import med_prediction

    case, layer, level, stage = descriptor
    values = volume(cache, case)
    stride = 1 << level
    image = values[layer, ::stride, ::stride]
    positions = positions_for(image.shape, stage)
    rows, cols = positions.T
    positions = positions[image[rows, cols] != 0]
    if not len(positions):
        return None
    rows, cols = positions.T
    zero = np.zeros_like(image)
    features, causal = phase_features(image, stage, (zero, zero), None, VALUE_SCALE)
    known = np.where(causal, image, 0)
    med = med_prediction(*med_neighbors(known, positions, stage))
    residual = image[rows, cols].astype(np.int64) - med
    previous = values[layer - 1] if layer else None
    scales = (neighborhood_components(known, previous, positions, stage, level) if components
              else profile_rice_k(known, previous, positions, stage, level, None))
    return features, causal, positions, residual, scales


def active_layers(cache, case):
    return np.flatnonzero(np.any(volume(cache, case) != 0, axis=(1, 2)))


def fixed_descriptors(cache, cases, layers=5):
    for case in cases:
        active = active_layers(cache, case)
        for layer in active[np.linspace(0, len(active) - 1, layers).astype(int)]:
            for level in range(LEVELS):
                for stage in ('A', 'B'):
                    yield case, int(layer), level, stage


def make_schedule(cache, cases, steps):
    rng = np.random.default_rng(SEED)
    layers = {case: active_layers(cache, case) for case in cases}
    mandatory = list(rng.permutation(cases))
    order = mandatory + list(rng.choice(cases, size=max(0, steps - len(cases))))
    return [(int(case), int(rng.choice(layers[case])), int(rng.choice(LEVELS, p=SCALE_WEIGHTS)),
             'B' if rng.random() < 2 / 3 else 'A') for case in order[:steps]]


def run_prediction(model, sample, device):
    features, causal, positions, residual, scales = sample
    mean, _ = model.flat_outputs(torch.from_numpy(features[None]).to(device),
                                 torch.from_numpy(causal).to(device), positions)
    return mean, torch.from_numpy(residual).to(device), scales


@torch.inference_mode()
def score(model, validation, device):
    from medlossless.codec_mri_flat import quantized_mean

    model.eval()
    total = torch.zeros((), dtype=torch.int64, device=device)
    for sample in validation:
        mean, residual, indexes = run_prediction(model, sample, device)
        k = torch.from_numpy(indexes).to(device)
        symbols = residual - quantized_mean(mean)
        zigzag = torch.where(symbols >= 0, 2 * symbols, -2 * symbols - 1)
        total += ((1 + k + (zigzag >> k)).sum() + 7) // 8
    return int(total)


def fit(cache, run, schedule, validation, width, lr, name, device):
    from medlossless.codec_mri_flat import MriFlatModel

    path = run / f'{name}.pt'
    log = path.with_suffix('.json')
    steps = len(schedule)
    schedule_hash = hashlib.sha256(json.dumps(schedule).encode()).hexdigest()
    settings = dict(width=width, lr=lr, steps=steps, schedule_sha256=schedule_hash)
    if log.exists():
        record = json.loads(log.read_text(encoding='utf-8'))
        if (record['settings'] != settings
                or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']):
            raise ValueError(f'Existing trial or checkpoint mismatch: {log}')
        return record

    torch.manual_seed(SEED)
    model = MriFlatModel('m2flat', width, VALUE_SCALE).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-6)
    measure_every = max(1, steps // 4)
    measurements = []
    best = None
    updates = 0
    start = perf_counter()
    for step in range(steps + 1):
        if step:
            sample = phase_sample(cache, schedule[step - 1])
            if sample is not None:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                mean, residual, indexes = run_prediction(model, sample, device)
                scale = torch.from_numpy(indexes).to(device, dtype=mean.dtype).exp2()
                error = 2 * (residual - mean) / scale
                loss = (torch.sqrt(error.square() + 0.25) - 0.5).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
            scheduler.step()
        if step % measure_every == 0 or step == steps:
            row = dict(step=step, updates=updates, validation_rice_bytes=score(model, validation, device))
            measurements.append(row)
            if best is None or row['validation_rice_bytes'] < best['validation_rice_bytes']:
                best = row
                checkpoint = dict(variant='m2flat', seed=SEED, step=step, config=dict(
                    hidden=width, value_scale=VALUE_SCALE), state_dict={
                    key: tensor.detach().cpu() for key, tensor in model.state_dict().items()})
                temporary = path.with_suffix('.tmp')
                torch.save(checkpoint, temporary)
                temporary.replace(path)
            print(f'{name} {step}/{steps}: {row["validation_rice_bytes"]:,} validation Rice bytes', flush=True)
    record = dict(name=name, settings=settings, best=best, measurements=measurements,
                  checkpoint=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  seconds=perf_counter() - start)
    save_json(log, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--screen', type=int, default=800)
    parser.add_argument('--steps', type=int, default=3200)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if not 60 <= args.screen <= args.steps:
        parser.error('require 60 <= --screen <= --steps')
    args.run.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.codec_root.resolve()))
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    split = json.loads((args.cache / 'split.json').read_text(encoding='utf-8'))
    schedule = make_schedule(args.cache, split['train'], args.steps)
    fixed = [sample for descriptor in fixed_descriptors(args.cache, split['validation'])
             if (sample := phase_sample(args.cache, descriptor)) is not None]
    study = dict(seed=SEED, split=split, init='random', device=str(args.device),
                 torch_version=torch.__version__, validation_frames=len(fixed), training_levels=LEVELS,
                 optimizer='AdamW', weight_decay=0.01, schedule='cosine', eta_min=1e-6,
                 gradient_clip=0.3, loss='smooth Rice', trials=[])

    def run_trial(width, lr, steps, name):
        result = fit(args.cache, args.run, schedule[:steps], fixed, width, lr, name, args.device)
        study['trials'].append(result)
        save_json(args.run / 'training.json', study)
        return result

    def score_key(result):
        return result['best']['validation_rice_bytes']

    width_trials = [run_trial(width, 3e-4, args.screen, f'width{width}-lr3e-4') for width in (16, 32)]
    first = min(width_trials, key=score_key)
    width = first['settings']['width']
    rate_trials = [first] + [run_trial(width, lr, args.screen, f'width{width}-lr{lr:.0e}')
                             for lr in (1e-4, 1e-3)]
    lr = min(rate_trials, key=score_key)['settings']['lr']
    run_trial(width, lr, args.steps, 'extended')
    study['selected'] = min(study['trials'], key=score_key)
    save_json(args.run / 'training.json', study)


if __name__ == '__main__':
    main()
