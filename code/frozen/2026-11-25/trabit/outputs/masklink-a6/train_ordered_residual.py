"""Train the ordered fixed-point residual models on existing training splits."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import zstandard as zstd

from codec_a6 import atomic_data, digest, impl, initialize, write
from ordered_residual import ORDER, RESULT, load_weights, private_module
from reference_gate import MODES, MSD
from reference_residual import SHAPE
from train_reference_residual import SEED, SUBJECTS, SLICES, fit, training_bank

TRAINER = private_module('train_reference_residual')


def worker(dataset, case, crop):
    return TRAINER.sample_case(dataset, case, crop)


def train(dataset):
    path = RESULT / f'{dataset}.weights.zst'
    if path.exists() and path.with_suffix('.json').exists():
        load_weights(dataset)
        return
    rng = np.random.default_rng(SEED)
    if dataset == 'ixi':
        split = impl.domain.partitions()[dataset]['train']
        cases = rng.choice(split, 16, replace=False)[:SUBJECTS].tolist()
        data = [np.stack([impl.domain.proxy(impl.domain.load_volume(dataset, case, mode))
                          for mode in ORDER[dataset]]) for case in cases]
    else:
        cases, data = training_bank(dataset, rng)
        cases = list(cases[:SUBJECTS])
        indices = [MODES[dataset].index(mode) for mode in ORDER[dataset]]
        data = [volume[indices] for volume in data[:SUBJECTS]]
    collected = defaultdict(list)
    with ProcessPoolExecutor(2, initializer=initialize) as workers:
        jobs = []
        for case, volume in zip(cases, data, strict=True):
            start = (volume.shape[1]-SLICES)//2
            crop = np.ascontiguousarray(volume[:, start:start+SLICES])
            jobs.append(workers.submit(worker, dataset, case, crop))
        del data
        for job in jobs:
            for key, batch in job.result().items():
                collected[key].append(batch)
    weights = np.zeros(SHAPE, '<i2')
    samples = 0
    for key, pieces in collected.items():
        x = np.concatenate([a for a, _ in pieces])
        y = np.concatenate([b for _, b in pieces])
        samples += len(y)
        slot = key[0]+1
        if len(y):
            weights[key][:slot] = fit(x, y).reshape(slot, 3)
    blob = zstd.ZstdCompressor(level=19).compress(weights.tobytes())
    atomic_data(path, blob)
    write(path.with_suffix('.json'), dict(dataset=dataset, train_cases=cases, modalities=list(ORDER[dataset]),
          seed=SEED, slices_per_subject=SLICES, sample_voxels=samples, sha256=digest(path),
          stored_parameters=int(weights.size), nonzero_parameters=int(np.count_nonzero(weights)),
          bytes=len(blob), source_sha256=digest(Path(__file__))))
    print('trained', dataset, samples, 'samples', len(blob), 'bytes', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=('ixi', MSD))
    for ds in parser.parse_args().datasets:
        train(ds)
