"""Fit fixed-point cross-modality residual coefficients on training volumes."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import zstandard as zstd

from codec_a6 import atomic_data, digest, impl, initialize, write
from reference_gate import MODES, MSD, profile
from reference_residual import RESULT, SHAPE, STEP, coordinates, current_pos, features, location
from train_reference_gate import SEED, training_bank

DATASETS = (MSD, 'brats')
SUBJECTS = 6
SLICES = 32


def sample_case(dataset, case, volumes):
    preset = profile(dataset)
    settings = preset['settings']
    support = np.any(volumes != 0, axis=0)
    layout = coordinates(support, settings['levels'])
    refs = []
    gathered = defaultdict(list)
    rng = np.random.default_rng(SEED)
    for slot, (mode, volume) in enumerate(zip(MODES[dataset], volumes, strict=True)):
        net = impl.Predictor(preset['config'], mode, 'cuda', {}, support, preset)
        _, entries, _ = impl.extract(volume, net)
        coeff = impl.vc.fit(entries, settings)
        have_refs = bool(refs)
        residual = np.zeros_like(volume)
        for p, design, _, detail, symbols, k, phase, _, _, level, stage, z, _ in entries:
            idx = impl.vc.groups(p, phase, detail, settings)
            fitted = impl.corrected(p, design.astype('i4', copy=False), idx, coeff)
            y = (symbols+p-fitted).astype('<i2')
            pos = current_pos(layout, support, z, level, stage)
            at = location(z, level, pos)
            residual[at] = y
            if not have_refs:
                continue
            for group in range(2):
                sample = np.flatnonzero((k >= 4) == bool(group))
                if len(sample) > 160:
                    sample = rng.choice(sample, 160, replace=False)
                prior = [ref[at][sample] for ref in refs]
                x = features(prior).reshape(len(sample), 3*slot)
                gathered[slot-1, level, int(stage == 'B'), group].append((x, y[sample]))
        refs.append(residual)
        print('sampled', dataset, case, mode, flush=True)
    return {key: (np.concatenate([x for x, _ in batch]), np.concatenate([y for _, y in batch]))
            for key, batch in gathered.items()}


def fit(x, y):
    x = x.astype('f8')
    target = y.astype('f8')
    coeff = np.zeros(x.shape[1])
    # Iteratively reweighted regression emphasizes the small residuals that dominate coded rate.
    for _ in range(12):
        error = np.abs(target-x@coeff)
        weight = 1. / ((error+4.)*(error+8.))
        a = x.T*weight
        coeff = np.linalg.solve(a@x+np.eye(x.shape[1])*4., a@target)
    return np.rint(coeff.clip(-2., 2.)*STEP).astype('<i2')


def train(dataset):
    path = RESULT / f'{dataset}.weights.zst'
    if path.exists() and path.with_suffix('.json').exists():
        return
    cases, data = training_bank(dataset, np.random.default_rng(SEED))
    collected = defaultdict(list)
    with ProcessPoolExecutor(2, initializer=initialize) as workers:
        jobs = []
        for case, volume in zip(cases[:SUBJECTS], data[:SUBJECTS], strict=True):
            start = (volume.shape[1]-SLICES)//2
            crop = np.ascontiguousarray(volume[:, start:start+SLICES])
            jobs.append(workers.submit(sample_case, dataset, case, crop))
        del data
        for job in jobs:
            for key, batch in job.result().items():
                collected[key].append(batch)
    weights = np.zeros(SHAPE, '<i2')
    sample_count = 0
    for key, pieces in collected.items():
        x = np.concatenate([a for a, _ in pieces])
        y = np.concatenate([b for _, b in pieces])
        sample_count += len(y)
        slot = key[0]+1
        if len(y):
            weights[key][:slot] = fit(x, y).reshape(slot, 3)
    blob = zstd.ZstdCompressor(level=19).compress(weights.tobytes())
    atomic_data(path, blob)
    write(path.with_suffix('.json'), dict(dataset=dataset, train_cases=list(cases[:SUBJECTS]),
          seed=SEED, slices_per_subject=SLICES, sample_voxels=sample_count, sha256=digest(path),
          stored_parameters=int(weights.size), nonzero_parameters=int(np.count_nonzero(weights)),
          bytes=len(blob), script_sha256=digest(Path(__file__))))
    print('trained', dataset, sample_count, 'samples', len(blob), 'bytes', flush=True)


if __name__ == '__main__':
    for dataset in DATASETS:
        train(dataset)
