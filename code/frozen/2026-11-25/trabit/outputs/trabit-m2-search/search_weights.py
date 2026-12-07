"""Search training schedules on the fixed TRABIT validation split."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'trabit-m2'))
from prepare_trabit import save_json
from train_trabit import (SEED, VALUE_SCALE, active_layers, make_schedule, phase_sample,
                          run_prediction, score)


def indexes(sample, parameters, independent):
    from medlossless.no_anchor_rice import mix_scale, quantize_scale

    same, last = sample[-1]
    weight, factor, k_min, k_max = parameters
    k = quantize_scale(mix_scale(same, None if independent else last, weight), factor, k_min, k_max)
    return (*sample[:-1], k)


def fixed_samples(cache, cases, rice):
    common, independent = [], []
    for case in cases:
        active = active_layers(cache, case)
        for layer in active[np.linspace(0.06 * (len(active) - 1), 0.94 * (len(active) - 1), 8).astype(int)]:
            for level, phases in enumerate(rice):
                for stage, params in zip(('A', 'B'), phases):
                    raw = phase_sample(cache, (case, int(layer), level, stage), components=True)
                    if raw is not None:
                        common.append(indexes(raw, params, False))
                        independent.append(indexes(raw, params, True))
    return common, independent


def trial(run, name, settings, initial, schedule, samples, validation, device):
    from medlossless.codec_mri_flat import MriFlatModel, load_checkpoint

    path = run / f'{name}.pt'
    log = path.with_suffix('.json')
    if log.exists():
        record = json.loads(log.read_text())
        if record['settings'] != settings or record['sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f'Invalid cached search trial: {name}')
        return record
    torch.manual_seed(SEED)
    model = (load_checkpoint(initial)[0] if initial is not None else
             MriFlatModel('m2flat', settings['width'], VALUE_SCALE)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(schedule), eta_min=1e-6)
    measurements = []
    best = None
    started = perf_counter()
    updates = 0
    for step in range(len(schedule) + 1):
        if step:
            sample = samples(schedule[step - 1], step % 4 == 0)
            if sample is not None:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                mean, target, k = run_prediction(model, sample, device)
                scale = torch.from_numpy(k).to(device, dtype=mean.dtype).exp2()
                error = 2 * (target - mean) / scale
                loss = (torch.sqrt(error.square() + settings['smoothness'] ** 2) - settings['smoothness']).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                scheduler.step()
        if step % max(1, len(schedule) // 5) == 0 or step == len(schedule):
            mixed, independent = (score(model, fixed, device) for fixed in validation)
            row = dict(step=step, updates=updates, mixed_bytes=mixed, independent_bytes=independent,
                       objective=3 * mixed + independent)
            measurements.append(row)
            if best is None or row['objective'] < best['objective']:
                best = row
                temp = path.with_suffix('.tmp')
                torch.save(dict(variant='m2flat', config=dict(hidden=model.hidden, value_scale=model.value_scale),
                                step=step, seed=SEED, state_dict={key: value.detach().cpu()
                                for key, value in model.state_dict().items()}), temp)
                temp.replace(path)
            print(f'{name} {step}/{len(schedule)} mixed={mixed:,} independent={independent:,}', flush=True)
    record = dict(name=name, settings=settings, best=best, measurements=measurements, checkpoint=path.name,
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seconds=perf_counter()-started)
    save_json(log, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--screen', type=int, default=1400)
    parser.add_argument('--final-steps', type=int, default=8000)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    sys.path.insert(0, str(args.codec_root.resolve()))
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    from medlossless.codec_mri_flat import load_checkpoint

    baseline_dir = HERE.parent / 'trabit-m2'
    profile = json.loads((baseline_dir / 'profile.json').read_text())
    baseline = baseline_dir / profile['checkpoint']
    split = json.loads((args.cache / 'split.json').read_text())
    rice = profile['rice']['phases']
    validation = fixed_samples(args.cache, split['validation'], rice)
    steps = max(args.screen, args.final_steps)
    schedule = [(case, layer, min(level, len(rice)-1), stage)
                for case, layer, level, stage in make_schedule(args.cache, split['train'], steps)]
    args.run.mkdir(parents=True, exist_ok=True)

    @lru_cache(maxsize=512)
    def sample(descriptor, independent):
        raw = phase_sample(args.cache, descriptor, components=True)
        if raw is None:
            return None
        _, _, level, stage = descriptor
        return indexes(raw, rice[level][stage == 'B'], independent)

    baseline_model, _ = load_checkpoint(baseline)
    mixed, independent = (score(baseline_model.to(args.device), fixed, args.device) for fixed in validation)
    study = dict(seed=SEED, split=split, baseline=dict(mixed_bytes=mixed, independent_bytes=independent,
                 objective=3*mixed+independent, sha256=profile['checkpoint_sha256']),
                 validation_frames=len(validation[0]), objective='3 x mixed Rice bytes + independent Rice bytes',
                 independent_training_share=0.25, trials=[])
    print(f'Baseline mixed={mixed:,} independent={independent:,}', flush=True)

    def run(name, width, lr, count, smoothness, initial=None):
        chosen = schedule[:count]
        settings = dict(width=width, lr=lr, steps=count, smoothness=smoothness,
                        initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest() if initial else None,
                        schedule_sha256=hashlib.sha256(json.dumps(chosen).encode()).hexdigest())
        result = trial(args.run, name, settings, initial, chosen, sample, validation, args.device)
        study['trials'].append(result)
        save_json(args.run / 'weight-search.json', study)
        return result

    warm = [run(f'warm32-{lr:g}-s{smooth:g}', 32, lr, args.screen, smooth, baseline)
            for lr, smooth in ((3e-5, 0.5), (1e-4, 0.5), (3e-4, 0.5), (1e-4, 0.15))]
    widths = [run(f'scratch{width}', width, 1e-3, args.screen, 0.5) for width in (16, 24, 32, 48, 64)]
    key = lambda row: row['best']['objective']
    for name, row in [('warm-final', min(warm, key=key)),
                      *[(f'width-final-{index}', row) for index, row in enumerate(sorted(widths, key=key)[:2], 1)]]:
        cfg = row['settings']
        run(name, cfg['width'], min(cfg['lr'], 3e-4), args.final_steps, cfg['smoothness'], args.run / row['checkpoint'])
    best = min(study['trials'], key=key)
    if key(best) < study['baseline']['objective']:
        study['selected'] = best
        shutil.copyfile(args.run / best['checkpoint'], args.run / 'selected.pt')
    else:
        study['selected'] = None
        shutil.copyfile(baseline, args.run / 'selected.pt')
    save_json(args.run / 'weight-search.json', study)
    print('Selected:', best['name'] if study['selected'] else 'baseline', flush=True)


if __name__ == '__main__':
    main()
