"""Jointly screen trained weights, pyramid depth, and separate Rice tables for resets."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from search_weights import HERE, active_layers, phase_sample, run_prediction, save_json
from train_trabit import volume
from tune_trabit import frame_bytes


DEPTHS = (2, 3, 4, 5, 6)
RICE_BASE = (0.55, 0.60, 3, 9)


def optimum(frames, independent, reference):
    lengths = np.asarray([len(frame[0]) for frame in frames])
    offsets = np.r_[0, np.cumsum(lengths)[:-1]]
    arrays = [np.concatenate(data) for data in zip(*frames)]
    is_set = np.zeros(arrays[-1].shape, dtype=bool) if independent else arrays[-1]
    inputs = (*arrays[:3], is_set)
    weights = (0.0,) if independent else (0.0, 0.25, 0.45, 0.55, 0.7, 0.85, 1.0)
    candidates = set(product(weights, (0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20, 1.40),
                             (0, 2, 3), (6, 8, 10))) | {RICE_BASE, tuple(reference)}

    def rank(parameters):
        return frame_bytes(*inputs, parameters, offsets), parameters

    _, center = min(map(rank, candidates))
    weight, factor, k_min, k_max = center
    local = set(product((0.0,) if independent else (max(0.0, weight-0.08), weight, min(weight+0.08, 1.0)),
                        (max(0.15, factor-0.075), factor, factor+0.075),
                        range(max(0, k_min-1), k_min+2), range(k_max-1, min(10, k_max+1)+1)))
    best, parameters = min(map(rank, candidates | local))
    return dict(bytes=best, parameters=list(parameters), reference_bytes=rank(tuple(reference))[0],
                frames=len(lengths), symbols=int(lengths.sum()), examined=len(candidates | local))


@torch.inference_mode()
def sampled_phases(cache, cases, model, device):
    from medlossless.bitstream_mri import FRAME
    from medlossless.codec_g0 import encode_image
    from medlossless.codec_mri_flat import quantized_mean

    phases = {(level, stage): [] for level in range(max(DEPTHS)) for stage in ('A', 'B')}
    coarse = dict.fromkeys(DEPTHS, 0)
    descriptors = []
    for case in cases:
        active = active_layers(cache, case)
        for layer in active[np.linspace(0, len(active)-1, 10).astype(int)]:
            layer = int(layer)
            descriptors.append((case, layer))
            image = volume(cache, case)[layer]
            for levels in DEPTHS:
                _, raw = encode_image(image[::1 << levels, ::1 << levels], offset=32768)
                coarse[levels] += len(raw) + FRAME.size
            for level, stage in phases:
                current = phase_sample(cache, (case, layer, level, stage), components=True)
                if current is None:
                    continue
                mean, target, (same, last) = run_prediction(model, current, device)
                symbols = (target - quantized_mean(mean)).cpu().numpy()
                zigzag = np.where(symbols >= 0, 2*symbols, -2*symbols-1)
                phases[level, stage].append((zigzag, same, same if last is None else last,
                                             np.full(len(same), last is not None)))
    return phases, coarse, descriptors


def tune(cache, cases, model, device, references):
    from medlossless.bitstream_mri import FRAME
    from medlossless.codec_mri_flat import COUNT

    phases, coarse, descriptors = sampled_phases(cache, cases, model, device)
    rows = []
    for (level, stage), frames in phases.items():
        reference = references[level][stage == 'B'] if level < len(references) else RICE_BASE
        mixed, reset = (optimum(frames, independent, reference) for independent in (False, True))
        rows.append(dict(level=level, stage=stage, mixed=mixed, reset=reset,
                         framing=(FRAME.size+COUNT.size)*len(frames)))
        print(f'level {level} phase {stage}: mixed {mixed["bytes"]:,} reset {reset["bytes"]:,}', flush=True)
    trial_depths = []
    for levels in DEPTHS:
        active = [r for r in rows if r['level'] < levels]
        overhead = coarse[levels] + sum(r['framing'] for r in active)
        mixed = overhead + sum(r['mixed']['bytes'] for r in active)
        reset = overhead + sum(r['reset']['bytes'] for r in active)
        trial_depths.append(dict(levels=levels, mixed_bytes=mixed, reset_bytes=reset, objective=3*mixed+reset,
                                 mixed_reference_bytes=overhead+sum(r['mixed']['reference_bytes'] for r in active)))
    winner = min(trial_depths, key=lambda trial: trial['objective'])
    levels = winner['levels']
    tables = {name:{'phases':[[rows[2*level+stage][name]['parameters'] for stage in range(2)]
                              for level in range(levels)]} for name in ('mixed','reset')}
    return dict(winner=winner, tables=tables, depth_trials=trial_depths, rows=rows, descriptors=descriptors)


def profile_for(row, mask_mode):
    return dict(checkpoint='trabit-m2-indexed.pt', checkpoint_sha256=row['sha256'], width=row['width'],
                training_trial=row['name'], levels=row['winner']['levels'], mask_mode=mask_mode,
                rice_mixed=row['tables']['mixed'], rice_reset=row['tables']['reset'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--mask-search', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    sys.path.insert(0, str(args.codec_root.resolve()))
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    from medlossless.codec_mri_flat import load_checkpoint
    from slice_codec import MASK_MODES

    study = json.loads((args.weights / 'weight-search.json').read_text())
    baseline_dir = HERE.parent / 'trabit-m2'
    old = json.loads((baseline_dir / 'profile.json').read_text())
    models = [('baseline', baseline_dir / old['checkpoint'])]
    ranked = sorted(study['trials'], key=lambda item: item['best']['objective'])
    best_32 = next(row for row in ranked if row['settings']['width'] == 32)
    models.append((best_32['name'], args.weights / best_32['checkpoint']))
    chosen_widths = set()
    for row in ranked:
        if row['settings']['width'] != 32 and row['settings']['width'] not in chosen_widths:
            models.append((row['name'], args.weights / row['checkpoint']))
            chosen_widths.add(row['settings']['width'])
        if len(chosen_widths) == 2:
            break
    args.output.mkdir(parents=True, exist_ok=True)
    mask_runs = json.loads(args.mask_search.read_text())
    masks = {mode:sum(row[mode]['bytes'] for row in mask_runs) for mode in MASK_MODES}
    masks['original_volume_rle'] = sum(row['original_rle_bytes'] for row in mask_runs)
    mask_mode = min(MASK_MODES, key=masks.get)
    results = []
    for name, checkpoint in models:
        print(f'Tuning {name}...', flush=True)
        digest = sha256(checkpoint.read_bytes()).hexdigest()
        cached = args.weights / f'{name}-profile-trial.json'
        if cached.exists():
            row = json.loads(cached.read_text())
            if row['sha256'] != digest:
                raise ValueError(f'Profile trial checksum changed for {name}')
        else:
            model, _ = load_checkpoint(checkpoint)
            row = tune(args.cache, study['split']['validation'], model.to(args.device), args.device, old['rice']['phases'])
            row.update(name=name, width=model.hidden, sha256=digest)
            save_json(cached, row)
        results.append(row)
        save_json(args.output / 'entropy-search.json', dict(models=results, masks=masks, mask_mode=mask_mode))
    best_index = min(range(len(results)), key=lambda index:results[index]['winner']['objective'])
    best = results[best_index]
    shutil.copyfile(models[best_index][1], args.output / 'trabit-m2-indexed.pt')
    profile = profile_for(best, mask_mode)
    save_json(args.output / 'entropy-search.json', dict(models=results, masks=masks, mask_mode=mask_mode,
              best_objective=best['winner']['objective'],
              selected_model=best['name']))
    save_json(args.output / 'codec-profile.json', profile)
    print(f'Selected {best["name"]}, {profile["levels"]} levels, {mask_mode}', flush=True)


if __name__ == '__main__':
    main()
