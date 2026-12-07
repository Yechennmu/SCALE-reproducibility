"""Find lower-rate causal entropy neighborhoods and coarse-frame settings."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

from search_weights import HERE, save_json, active_layers, phase_sample, run_prediction
from train_trabit import volume
from tune_trabit import frame_bytes


def assemble_samples(cache, cases, model, device):
    from medlossless.codec_mri_flat import quantized_mean

    frames = {(level, stage): [] for level in range(6) for stage in ('A','B')}
    slices = []
    with torch.inference_mode():
        for case in cases:
            active = active_layers(cache, case)
            for layer in active[np.linspace(0.06*(len(active)-1), 0.94*(len(active)-1), 7).astype(int)]:
                image = volume(cache, case)[layer]
                previous = volume(cache, case)[layer-1] if layer else None
                slices.append((case, int(layer), image))
                for level, stage in frames:
                    sample = phase_sample(cache, (case, int(layer), level, stage), components=True)
                    if sample is None:
                        continue
                    mean, residual, _ = run_prediction(model, sample, device)
                    symbols = (residual-quantized_mean(mean)).cpu().numpy()
                    zigzag = np.where(symbols >= 0, 2*symbols, -2*symbols-1)
                    step = 1 << level
                    known = np.where(sample[1], image[::step, ::step], 0)
                    frames[level, stage].append((zigzag, known, previous, sample[2]))
    return slices, frames


def screen_geometry(frames, stage, level, reference_mixed, reference_reset):
    from entropy_geometry import DEFAULT, GEOMETRIES, components

    offsets = np.r_[0, np.cumsum([len(item[0]) for item in frames])[:-1]]
    zigzag = np.concatenate([item[0] for item in frames])
    rows = []
    for geometry in GEOMETRIES:
        scale = [components(image, previous, positions, stage, level, geometry)
                 for _, image, previous, positions in frames]
        same = np.concatenate([item[0] for item in scale])
        prior = np.concatenate([item[0] if item[1] is None else item[1] for item in scale])
        valid = np.concatenate([np.full(len(item[0]), item[1] is not None) for item in scale])
        measured = []
        for independent, reference in ((False, reference_mixed), (True, reference_reset)):
            actual = np.zeros_like(valid) if independent else valid
            weights = (0.0,) if independent or geometry[2] == 0 else (0.25, 0.55, 0.8, 1.0)
            grid = set(product(weights, (0.28,0.45,0.62,0.8,1.05,1.35,1.7), (0,2,3), (7,10)))
            if geometry == DEFAULT:
                grid.add(tuple(reference))

            def evaluate(params):
                return frame_bytes(zigzag, same, prior, actual, params, offsets), params

            _, (weight, factor, lo, hi) = min(map(evaluate, grid))
            local = set(product((weight,) if independent or geometry[2] == 0 else
                                (max(0.,weight-.12),weight,min(1.,weight+.12)),
                                (factor*.85,factor,factor*1.15), range(max(0,lo-1), lo+2),
                                range(hi-1, min(10, hi+1)+1)))
            size, params = min(map(evaluate, grid | local))
            measured.append(dict(bytes=size, params=params, combinations=len(grid | local)))
        rows.append(dict(geometry=geometry, mixed=measured[0], reset=measured[1]))
    return rows


def search(cache, cases, model, device, tables):
    from medlossless.bitstream_mri import FRAME
    from medlossless.codec_mri_flat import COUNT
    from slice_codec import COARSE_MODES, encode_coarse

    slices, frames = assemble_samples(cache, cases, model, device)
    coarse = {}
    for levels in range(2,7):
        images = [image[::1 << levels, ::1 << levels] for _, _, image in slices]
        coarse[levels] = {mode:sum(FRAME.size+len(encode_coarse(image,32768,mode)[1]) for image in images)
                          for mode in COARSE_MODES}
    results = []
    for (level,stage), data in frames.items():
        if not data:
            raise ValueError(f'empty validation phase: {level} {stage}')
        references = [tables[key]['phases'][level][stage=='B'] if level < len(tables[key]['phases'])
                      else (0.55,0.60,3,9) for key in ('mixed','reset')]
        rows = screen_geometry(data, stage, level, *references)
        winner = {key:min(rows,key=lambda row:row[key]['bytes']) for key in ('mixed','reset')}
        results.append(dict(level=level,stage=stage,framing=(FRAME.size+COUNT.size)*len(data),
                            candidates=rows,winner=winner))
        print(f'geometry level {level} {stage}: mixed {winner["mixed"]["geometry"]}, '
              f'reset {winner["reset"]["geometry"]}', flush=True)
    choices = []
    for depth, sizes in coarse.items():
        active = [row for row in results if row['level'] < depth]
        mode = min(sizes,key=sizes.get)
        overhead = sizes[mode]+sum(row['framing'] for row in active)
        mixed, reset = [overhead+sum(row['winner'][key][key]['bytes'] for row in active)
                        for key in ('mixed','reset')]
        default = overhead+sum(row['candidates'][0]['mixed']['bytes'] for row in active)
        choices.append(dict(levels=depth,coarse_mode=mode,mixed_bytes=mixed,reset_bytes=reset,
                            default_geometry_mixed_bytes=default,coarse_bytes=sizes))
    best = min(choices,key=lambda row:row['mixed_bytes'])
    active = results[:2*best['levels']]
    geometry = {key:[[active[2*level+stage]['winner'][key]['geometry'] for stage in range(2)]
                     for level in range(best['levels'])] for key in ('mixed','reset')}
    rice = {key:{'phases':[[active[2*level+stage]['winner'][key][key]['params'] for stage in range(2)]
                           for level in range(best['levels'])]} for key in ('mixed','reset')}
    return dict(choices=choices,best=best,geometry=geometry,rice=rice,phases=results,
                slices=[(case,layer) for case,layer,_ in slices])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    sys.path.insert(0,str(args.codec_root.resolve()))
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    from medlossless.codec_mri_flat import load_checkpoint

    study = json.loads((args.weights/'weight-search.json').read_text())
    champion = study['selected']
    profile = json.loads((args.weights/f'{champion["name"]}-profile-trial.json').read_text())
    model,_ = load_checkpoint(args.weights/champion['checkpoint'])
    output = search(args.cache,study['split']['validation'],model.to('cuda:0'),'cuda:0',profile['tables'])
    output['initial'] = champion
    save_json(args.output,output)
    print(output['best'],flush=True)


if __name__ == '__main__':
    main()
