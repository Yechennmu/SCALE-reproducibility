"""Select Rice parameters and pyramid depth on the held-out TRABIT validation cases."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from prepare_trabit import save_json
from train_trabit import LEVELS, active_layers, phase_sample, run_prediction, volume


DEFAULT_RICE = (0.55, 0.60, 3, 9)
GRID = sorted(set(product((0.25, 0.45, 0.55, 0.7, 0.85), (0.45, 0.60, 0.75, 0.90, 1.05),
                          (0, 1, 2, 3), (7, 8, 9, 10))) | {DEFAULT_RICE})


def frame_bytes(zigzag, same, last, has_previous, parameters, offsets):
    from medlossless.no_anchor_rice import mix_scale, quantize_scale

    weight, factor, k_min, k_max = parameters
    scales = np.where(has_previous, mix_scale(same, last, weight), same)
    k = quantize_scale(scales, factor, k_min, k_max)
    bits = 1 + k + (zigzag >> k)
    return int(((np.add.reduceat(bits, offsets) + 7) // 8).sum())


@torch.inference_mode()
def select_profile(cache, cases, model, device):
    from medlossless.bitstream_mri import FRAME, pack_frame
    from medlossless.codec_g0 import encode_image
    from medlossless.codec_mri_flat import COUNT, quantized_mean

    phases = {(level, stage): [] for level in range(LEVELS) for stage in ('A', 'B')}
    coarse_bytes = {level: 0 for level in range(3, LEVELS + 1)}
    descriptors = []
    for case in cases:
        active = active_layers(cache, case)
        for layer in active[np.linspace(0, len(active) - 1, 6).astype(int)]:
            layer = int(layer)
            descriptors.append((case, layer))
            image = volume(cache, case)[layer]
            for levels in coarse_bytes:
                _, payload = encode_image(image[::1 << levels, ::1 << levels], offset=32768)
                coarse_bytes[levels] += len(pack_frame(payload))
            for level, stage in phases:
                sample = phase_sample(cache, (case, layer, level, stage), components=True)
                if sample is None:
                    continue
                mean, residual, (same, last) = run_prediction(model, sample, device)
                symbols = (residual - quantized_mean(mean)).cpu().numpy()
                zigzag = np.where(symbols >= 0, 2 * symbols, -2 * symbols - 1)
                phases[level, stage].append((zigzag, same, same if last is None else last,
                                             np.full(len(same), last is not None)))

    rows = []
    selected_phases = [[] for _ in range(LEVELS)]
    for (level, stage), frames in phases.items():
        counts = [len(frame[0]) for frame in frames]
        arrays = [np.concatenate(items) for items in zip(*frames)]
        offsets = np.r_[0, np.cumsum(counts)[:-1]]
        candidates = [(frame_bytes(*arrays, params, offsets), params) for params in GRID]
        best, params = min(candidates, key=lambda item: (item[0], item[1] != DEFAULT_RICE, item[1]))
        baseline = next(size for size, candidate in candidates if candidate == DEFAULT_RICE)
        selected_phases[level].append(params)
        rows.append(dict(level=level, stage=stage, frames=len(counts), symbols=sum(counts),
                         best_rice_bytes=best, default_rice_bytes=baseline, parameters=params,
                         framing_bytes=len(counts) * (FRAME.size + COUNT.size)))
        print(f'Rice level {level} phase {stage}: {best:,} bytes {params}', flush=True)

    depth_trials = []
    for levels, coarse in coarse_bytes.items():
        included = [row for row in rows if row['level'] < levels]
        overhead = coarse + sum(row['framing_bytes'] for row in included)
        depth_trials.append(dict(levels=levels, coarse_bytes=coarse,
                                 default_frame_bytes=overhead + sum(row['default_rice_bytes'] for row in included),
                                 tuned_frame_bytes=overhead + sum(row['best_rice_bytes'] for row in included)))
    winner = min(depth_trials, key=lambda row: (row['tuned_frame_bytes'], row['levels']))
    return winner['levels'], {'phases': selected_phases[:winner['levels']]}, dict(
        sampled_slices=descriptors, phases=rows, depth_trials=depth_trials, grid_size=len(GRID),
        selection_metric='exact coarse and refinement frame bytes on fixed validation slices')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    sys.path.insert(0, str(args.codec_root.resolve()))
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    from medlossless.codec_mri_flat import load_checkpoint

    training = json.loads((args.run / 'training.json').read_text(encoding='utf-8'))
    checkpoint = training['selected']
    source = args.run / checkpoint['checkpoint']
    if hashlib.sha256(source.read_bytes()).hexdigest() != checkpoint['sha256']:
        raise ValueError('Training checkpoint checksum mismatch')
    model, _ = load_checkpoint(source)
    levels, rice, tuning = select_profile(args.cache, training['split']['validation'], model.to(args.device), args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / 'trabit-m2flat.pt'
    shutil.copyfile(source, destination)
    profile = dict(variant='m2flat', group=0, levels=levels, uniform_rice=True, bits_stored=16,
                   checkpoint=destination.name, checkpoint_sha256=checkpoint['sha256'],
                   rice=rice, mask='nonzero support stored in the stream', reference_channels='both zero',
                   sequence_id='T1', source_sequence='TRABIT single MRI', tuning=tuning)
    save_json(args.output / 'profile.json', profile)
    save_json(args.output / 'training.json', training)
    print(f'Selected {levels} levels with checkpoint {checkpoint["name"]} step {checkpoint["best"]["step"]}', flush=True)


if __name__ == '__main__':
    main()
