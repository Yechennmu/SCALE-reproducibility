"""Run the frozen A6 codec on official MSD Task01 test volumes."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
import csv
from functools import lru_cache
import io
from pathlib import Path
from time import monotonic, perf_counter, sleep

import nibabel as nib
import numpy as np

from codec_a6 import HERE, ROOT, RELEASE, atomic_data, digest, impl, initialize, presets, read, write
from fetch_msd_test266 import ETAG, ROOT as DATA, URL

OUT = HERE / 'msd-test266'
WORK = ROOT / 'work/masklink-a6/msd-test266'
DATASET = 'msd-task01'
MODES = ('flair', 't1', 't1ce', 't2')
SHAPE = (240, 240, 155, 4)


@lru_cache(maxsize=1)
def model():
    preset = deepcopy(presets()['brats'])
    trabit = presets()['trabit']
    preset['config'].update(dataset=DATASET, references=False)
    preset['assets']['calibrator'] = trabit['assets']['calibrator']
    preset['settings'].update(calibrator=trabit['settings']['calibrator'],
                              calibrator_sha256=trabit['settings']['calibrator_sha256'])
    preset['modalities'] = list(MODES)
    return preset


def lock():
    metadata = DATA / 'dataset.json'
    timeout = monotonic() + 300
    while not metadata.is_file():
        if monotonic() > timeout:
            raise TimeoutError('Official Task01 manifest was not staged')
        sleep(2)
    official = read(metadata)
    cases = [Path(name).name.removesuffix('.nii.gz') for name in official['test']]
    train = {Path(item['image']).name.removesuffix('.nii.gz') for item in official['training']}
    expected_modes = ['FLAIR', 'T1w', 't1gd', 'T2w']
    if (len(cases) != 266 or len(set(cases)) != 266 or len(train) != 484
            or set(cases) & train or list(official['modality'].values()) != expected_modes
            or any(Path(name).parent.name != 'imagesTs' for name in official['test'])):
        raise ValueError('MSD Task01 split or channel order differs')
    release = read(RELEASE)
    origin = release['datasets']['trabit']
    protocol = dict(dataset='Medical Segmentation Decathlon Task01 BrainTumour', split='imagesTs',
                    cases=cases, modalities=list(MODES), official_modality_order=expected_modes,
                    source_url=URL, source_etag=ETAG, dataset_manifest_sha256=digest(metadata),
                    shape=list(SHAPE), codec_source_sha256=digest(Path(__file__)), release_sha256=digest(RELEASE),
                    config=model()['config'], settings=model()['settings'], calibrator=origin['assets']['calibrator'],
                    parameters=origin['parameters'], libraries=release['libraries'],
                    accounting='Complete physical A6 streams. Canonical uint16 scalar denominator. '
                               'Model and native library allocations also reported once per cohort.',
                    representation='Unscaled integer-valued NIfTI samples with identity scaling, checked to be '
                                   'exactly representable as uint16. A6 uses reversible signed word views in ZYX order.')
    write(OUT / 'protocol.json', protocol, immutable=True)
    return protocol


@lru_cache(maxsize=1)
def load_case(case):
    path = DATA / 'imagesTs' / f'{case}.nii.gz'
    image = nib.load(path)
    proxy = image.dataobj
    if image.shape != SHAPE or proxy.slope != 1.0 or proxy.inter != 0.0:
        raise ValueError(f'Noncanonical Task01 grid or scaling for {case}')
    array = np.asanyarray(proxy.get_unscaled())
    if (not np.all(np.isfinite(array)) or array.min() < 0 or array.max() > 65535
            or (array.dtype.kind == 'f' and not np.array_equal(array, np.rint(array)))):
        raise ValueError(f'{case} contains values outside the canonical uint16 domain')
    return np.ascontiguousarray(array, dtype='<u2'), str(array.dtype)


def path_for(case, mode):
    return WORK / case / f'{mode}.stream'


def encode(case, mode):
    canonical, nifti_dtype = load_case(case)
    target = np.ascontiguousarray(canonical[..., MODES.index(mode)].T)
    source = target.view('<i2')
    preset = model()
    start = perf_counter()
    net = impl.Predictor(preset['config'], mode, 'cuda', {}, target != 0, preset=preset)
    stream, ledger, _, _ = impl.encode(source, net, mode)
    impl.torch.cuda.synchronize()
    elapsed = perf_counter() - start
    atomic_data(path_for(case, mode), stream)
    return dict(bytes=len(stream), stream_sha256=impl.sha_bytes(stream),
                source_sha256=impl.sha_bytes(target), voxels=target.size, shape=list(target.shape),
                source_max=int(target.max()), nifti_dtype=nifti_dtype,
                encode_seconds=elapsed, ledger=ledger)


def decode(case, mode, encoded, protocol_sha):
    path = path_for(case, mode)
    stream = path.read_bytes()
    if len(stream) != encoded['bytes'] or impl.sha_bytes(stream) != encoded['stream_sha256']:
        raise ValueError(f'Stream changed for {case}/{mode}')
    start = perf_counter()
    restored, _ = impl.decode(stream, 'cuda', {}, presets={DATASET: model()}, expected_stream=(DATASET, mode))
    impl.torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if (restored.dtype.str != '<i2' or list(restored.shape) != encoded['shape']
            or impl.sha_bytes(restored.view('<u2')) != encoded['source_sha256']):
        raise ValueError(f'Independent reconstruction differs for {case}/{mode}')
    row = dict(case=case, modality=mode, protocol_sha256=protocol_sha, exact=True,
               decode_seconds=elapsed, **encoded)
    write(path.with_suffix('.json'), row)
    return row


def read_proof(case, mode, protocol_sha, audit=False):
    path = path_for(case, mode)
    row = read(path.with_suffix('.json'))
    if (row['case'] != case or row['modality'] != mode or row['protocol_sha256'] != protocol_sha
            or not row['exact'] or path.stat().st_size != row['bytes']
            or (audit and digest(path) != row['stream_sha256'])):
        raise ValueError(f'Invalid cached proof for {case}/{mode}')
    return row


def run(protocol, protocol_sha, workers):
    jobs = [(case, mode) for case in protocol['cases'] for mode in MODES]
    cached = [job for job in jobs if path_for(*job).with_suffix('.json').exists()]
    for job in cached:
        read_proof(*job, protocol_sha)
    todo = iter(job for job in jobs if not path_for(*job).with_suffix('.json').exists())
    count = len(cached)
    pending = {}
    with (ProcessPoolExecutor(workers, initializer=initialize) as enc,
          ProcessPoolExecutor(workers, initializer=initialize) as dec):
        def submit(job):
            pending[enc.submit(encode, *job)] = (job, False)

        next_job = next(todo, None)
        waiting_since = monotonic()
        while next_job or pending:
            while next_job and len(pending) < 2 * workers:
                case = next_job[0]
                if not (DATA / 'imagesTs' / f'{case}.nii.gz').is_file():
                    if monotonic() - waiting_since > 900:
                        raise TimeoutError(f'Download did not make {case} available')
                    break
                submit(next_job)
                next_job = next(todo, None)
                waiting_since = monotonic()
            if not pending:
                sleep(3)
                continue
            finished, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in finished:
                job, decoded = pending.pop(future)
                row = future.result()
                if decoded:
                    count += 1
                    print('verified', count, *job, f"{8*row['bytes']/row['voxels']:.6f} bpv", flush=True)
                else:
                    pending[dec.submit(decode, *job, row, protocol_sha)] = (job, True)


def summarize(protocol, protocol_sha):
    rows = [read_proof(case, mode, protocol_sha, audit=True) for case in protocol['cases'] for mode in MODES]
    voxels = sum(row['voxels'] for row in rows)
    if len(rows) != 1064 or voxels != 266 * int(np.prod(SHAPE)):
        raise ValueError('Incomplete TEST266 reconstruction ledger')
    size = sum(row['bytes'] for row in rows)
    weights = protocol['calibrator']['bytes']
    libraries = sum(item['bytes'] for item in protocol['libraries'].values())
    by_mode = {}
    for mode in MODES:
        group = [row for row in rows if row['modality'] == mode]
        by_mode[mode] = 8 * sum(row['bytes'] for row in group) / sum(row['voxels'] for row in group)
    compact = [{k: v for k, v in row.items() if k != 'ledger'} for row in rows]
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(compact[0]))
    writer.writeheader()
    writer.writerows(compact)
    atomic_data(OUT / 'volumes.csv', buffer.getvalue().encode('utf-8'))
    metrics = dict(subjects=len(protocol['cases']), volumes=len(rows), exact=len(rows), voxels=voxels,
                   protocol_sha256=protocol_sha, stream_bytes=size, weights_bytes=weights,
                   decoder_libraries_bytes=libraries, parameters=protocol['parameters'],
                   bits_per_scalar=8 * size / voxels,
                   bits_per_scalar_with_weights=8 * (size + weights) / voxels,
                   bits_per_scalar_with_weights_and_libraries=8 * (size + weights + libraries) / voxels,
                   modality_bpv=by_mode,
                   encode_seconds_per_volume=sum(row['encode_seconds'] for row in rows)/len(rows),
                   decode_seconds_per_volume=sum(row['decode_seconds'] for row in rows)/len(rows))
    write(OUT / 'summary.json', metrics)
    print(metrics, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    protocol = lock()
    protocol_sha = digest(OUT / 'protocol.json')
    print('official MSD test cases', len(protocol['cases']), 'volumes', len(protocol['cases']) * len(MODES), flush=True)
    run(protocol, protocol_sha, args.workers)
    summarize(protocol, protocol_sha)
