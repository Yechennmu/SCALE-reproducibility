"""Run a small development-set transfer of the frozen MRNet raster-anchor codec."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from struct import Struct
import sys
from time import perf_counter

EXTERNAL = Path(__file__).resolve().parents[4] / '2026-12-02' / 'yo'
sys.path.insert(0, str(EXTERNAL / 'work'))
from mrnet_final_tuning import BASE, a6, frozen, initialize, np, tag, tuned_encode

OUT = a6.HERE / 'raster-anchor-transfer'
STATE = a6.ROOT / 'work/masklink-a6/raster-anchor-transfer'
HEADER = Struct('<8sB3H')
MAGIC = b'MLR16A01'
JPEG_FLOAT_MAGIC = b'JXLF32V1'
WINDOW = 8
GRID = (BASE, (1.5, 36), (6.0, 36), (3.0, 128))
DATASETS = ('trabit', 'brats', 'ixi')
TYPES = ('<i2', '<f4')
codec = a6.impl
pilot = codec.vc.pilot


def load_window(job):
    dataset, case, mode = (job[key] for key in ('dataset', 'case', 'mode'))
    if dataset == 'trabit':
        source = np.load(codec.CACHE / f'{case:08d}.npy', allow_pickle=False, mmap_mode='r')
    else:
        source = codec.domain.load_volume(dataset, case, mode)
    start = (len(source) - WINDOW) // 2
    return np.ascontiguousarray(source[start:start + WINDOW]), start, list(source.shape)


def plan():
    reference = a6.read(EXTERNAL / 'outputs/mrnet-anchor/selection.json')
    for name, sha in reference['source_hashes'].items():
        path = frozen.STATE / name if name.endswith('.dll') else EXTERNAL / 'work' / name
        if a6.digest(path) != sha:
            raise ValueError(f'Frozen MRNet dependency changed: {name}')
    paths = (
        Path(__file__), EXTERNAL / 'work/mrnet_final_tuning.py',
        EXTERNAL / 'work/mrnet_lattice.py', EXTERNAL / 'work/mrnet_uint8.py',
        EXTERNAL / 'work/mrnet_refinement.py', EXTERNAL / 'work/mrnet_texture_scale.py',
        EXTERNAL / 'work/mrnet_cdf_fit.py', EXTERNAL / 'work/mrnet_mask_order.py',
        EXTERNAL / 'work/mrnet-lattice/mrnet_lattice.dll',
        EXTERNAL / 'work/mrnet-uint8/mrnet_ans.dll',
    )
    tr = a6.read(codec.TRABIT / 'protocol.json')
    domains = a6.read(codec.DOMAINS / 'development-plan.json')
    subject_sets = {}
    for split, tr_key in (('selection', 'selection_cases'), ('confirmation', 'protected_validation')):
        subject_sets[split] = dict(trabit=tr[tr_key][0],
                                   **{ds: domains[split][ds][0] for ds in ('brats', 'ixi')})
    for ds in DATASETS:
        subjects = {group[ds] for group in subject_sets.values()}
        if len(subjects) != 2:
            raise ValueError(f'Selection and confirmation overlap for {ds}')
        if ds == 'trabit':
            valid = set(tr['selection_cases']) | set(tr['protected_validation'])
            test = tr['official']
        else:
            partitions = codec.domain.partitions()[ds]
            valid, test = set(partitions['validation']), partitions['test']
        if not subjects <= valid or subjects.intersection(test):
            raise ValueError(f'Invalid development subjects for {ds}')
    jobs = []
    for split, subjects in subject_sets.items():
        for ds, case in subjects.items():
            for mode in codec.domain.MODES.get(ds, ['T1']):
                job = dict(split=split, dataset=ds, case=case, mode=mode)
                source, start, shape = load_window(job)
                if (source.dtype.str not in TYPES or source.shape[0] != WINDOW
                        or max(source.shape[1:]) > 256):
                    raise ValueError(f'Unsupported development volume: {job}')
                jobs.append(dict(**job, start=start, volume_shape=shape,
                                 shape=list(source.shape), dtype=source.dtype.str,
                                 voxels=source.size, source_sha256=codec.sha_bytes(source)))
    result = dict(grid=[list(params) for params in GRID], jobs=jobs,
                  source_hashes={**reference['source_hashes'],
                                 **{path.name: a6.digest(path) for path in paths}},
                  measurement='Physical stream bytes over the original voxels in eight centered slices.',
                  representation='Unsigned low and high bytes of the int16 proxy, zero padded to 256x256. '
                                 'Float32 uses the existing bit-exact XOR restoration packet.',
                  selection='Minimum pooled physical bytes per dataset, with baseline first on ties.',
                  confirmation='Compare the selected configuration with the original on a separate subject.')
    a6.write(OUT / 'protocol.json', result, immutable=True)
    return result


def encode(source, params):
    q = codec.domain.proxy(source)
    words = q.view('<u2')
    depth, height, width = source.shape
    components = [(words & 255).astype('u1'), (words >> 8).astype('u1')]
    payloads = []
    for component in components:
        if component.any():
            padded = np.pad(component, ((0, 0), (0, 256-height), (0, 256-width)))
            payloads.append(frozen.encode(padded, 'raster') if params == BASE
                            else tuned_encode(padded, params))
        else:
            payloads.append(b'')
    extra = codec.domain_codec.float_extra(source, q)
    return (HEADER.pack(MAGIC, TYPES.index(source.dtype.str), depth, height, width)
            + b''.join(codec.PACK(part) for part in (*payloads, extra)))


def decode(payload):
    magic, value_type, depth, height, width = HEADER.unpack_from(payload)
    if magic != MAGIC or value_type >= len(TYPES) or not (depth and 0 < height <= 256 and 0 < width <= 256):
        raise ValueError('Invalid raster-anchor transfer stream header')
    reader = codec.Reader(payload[HEADER.size:])
    words = np.zeros((depth, height, width), dtype='<u2')
    for shift in (0, 8):
        component = bytes(reader.packet())
        if component:
            plane = frozen.decode(component)
            if plane.shape != (depth, 256, 256) or plane.dtype != np.uint8:
                raise ValueError('Unexpected byte-plane dimensions or dtype')
            words |= plane[:, :height, :width].astype('<u2') << shift
    extra = bytes(reader.packet())
    if reader.at != len(reader.b):
        raise ValueError('Unexpected trailing raster-anchor stream bytes')
    return codec.domain_codec.restore(words.view('<i2'), TYPES[value_type], extra)


def jpeg_encode(source):
    q = codec.domain.proxy(source)
    data = pilot.jpegxl_encode(q)
    if source.dtype.str == '<f4':
        return JPEG_FLOAT_MAGIC + codec.PACK(codec.domain_codec.float_extra(source, q)) + data
    return data


def jpeg_decode(data):
    if data.startswith(JPEG_FLOAT_MAGIC):
        reader = codec.Reader(data[len(JPEG_FLOAT_MAGIC):])
        extra = bytes(reader.packet())
        return codec.domain_codec.restore(pilot.jpegxl_decode(bytes(reader.b[reader.at:])), '<f4', extra)
    return pilot.jpegxl_decode(data)


def path_for(job, params):
    dataset, case, mode = (str(job[key]) for key in ('dataset', 'case', 'mode'))
    name = tag(params) if params is not None else 'jpegxl'
    return STATE / job['split'] / dataset / case / f'{mode}-{name}.stream'


def encode_job(job, params):
    source, _, _ = load_window(job)
    if codec.sha_bytes(source) != job['source_sha256']:
        raise ValueError(f'Input bytes changed: {job}')
    path = path_for(job, params)
    started = perf_counter()
    data = jpeg_encode(source) if params is None else encode(source, params)
    elapsed = perf_counter() - started
    a6.atomic_data(path, data)
    return dict(bytes=len(data), stream_sha256=a6.digest(path), encode_seconds=elapsed)


def verify_job(job, params, record):
    path = path_for(job, params)
    data = path.read_bytes()
    if len(data) != record['bytes'] or codec.sha_bytes(data) != record['stream_sha256']:
        raise ValueError(f'Stream bytes changed: {path}')
    started = perf_counter()
    source = jpeg_decode(data) if params is None else decode(data)
    elapsed = perf_counter() - started
    if (source.dtype.str != job['dtype'] or list(source.shape) != job['shape']
            or codec.sha_bytes(source) != job['source_sha256']):
        raise ValueError(f'Lossless reconstruction failed: {path}')
    result = dict(job=job, params=None if params is None else list(params), exact=True,
                  decode_seconds=elapsed, **record)
    a6.write(path.with_suffix('.json'), result)
    print('verified', job['split'], job['dataset'], job['mode'],
          tag(params) if params is not None else 'jpegxl', result['bytes'], flush=True)
    return result


def evaluate(jobs, workers):
    results = []
    configurations = []
    for job, params in jobs:
        path = path_for(job, params)
        proof = path.with_suffix('.json')
        if proof.exists():
            row = a6.read(proof)
            if (row['job'] != job or not row['exact']
                    or row['params'] != (list(params) if params is not None else None)
                    or row['bytes'] != path.stat().st_size or row['stream_sha256'] != a6.digest(path)):
                raise ValueError(f'Invalid cached proof: {proof}')
            results.append(row)
        else:
            configurations.append((job, params))
    if configurations:
        with (ProcessPoolExecutor(workers, initializer=initialize) as enc,
              ProcessPoolExecutor(1, initializer=initialize) as dec):
            verified = []
            futures = {enc.submit(encode_job, j, p): (j, p) for j, p in configurations}
            for future in as_completed(futures):
                job, params = futures[future]
                verified.append(dec.submit(verify_job, job, params, future.result()))
            for future in as_completed(verified):
                results.append(future.result())
    return sorted(results, key=lambda r: (DATASETS.index(r['job']['dataset']),
                                         r['job']['mode'], r['params'] or []))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        group = row['job']['dataset']
        name = 'jpegxl' if row['params'] is None else tag(row['params'])
        groups[group, name].append(row)
    scores = {ds: {} for ds in DATASETS}
    for (ds, name), group in groups.items():
        size = sum(row['bytes'] for row in group)
        voxels = sum(row['job']['voxels'] for row in group)
        scores[ds][name] = dict(bytes=size, voxels=voxels, bpv=8*size/voxels, exact=len(group))
    return scores


def run(protocol, workers):
    jobs = protocol['jobs']
    selection_jobs = [(j, p) for j in jobs if j['split'] == 'selection' for p in (*GRID, None)]
    selection = evaluate(selection_jobs, workers)
    selection_scores = summarize(selection)
    winners = {ds: min(GRID, key=lambda p: selection_scores[ds][tag(p)]['bytes']) for ds in DATASETS}
    a6.write(OUT / 'selection.json', dict(winners={ds: list(p) for ds, p in winners.items()},
                                         scores=selection_scores), immutable=True)
    print('selection', {ds: tag(p) for ds, p in winners.items()}, flush=True)
    confirmation_jobs = [(j, p) for j in jobs if j['split'] == 'confirmation'
                         for p in dict.fromkeys((BASE, winners[j['dataset']], None))]
    confirmation = evaluate(confirmation_jobs, workers)
    confirmation_scores = summarize(confirmation)
    for scores, expected in ((selection_scores, selection_jobs), (confirmation_scores, confirmation_jobs)):
        if sum(m['exact'] for ds in scores.values() for m in ds.values()) != len(expected):
            raise ValueError('Incomplete verified sweep')
    a6.write(OUT / 'summary.json', dict(selection=selection_scores, confirmation=confirmation_scores,
                                       winners={ds: list(p) for ds, p in winners.items()},
                                       volumes=selection + confirmation))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    protocol = plan()
    print(f'Frozen {len(protocol["jobs"])} development windows', flush=True)
    if not args.prepare_only:
        run(protocol, args.workers)
