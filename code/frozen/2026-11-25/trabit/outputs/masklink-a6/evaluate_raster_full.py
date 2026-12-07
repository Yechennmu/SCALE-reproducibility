"""Compare the fixed native raster-anchor transfer with frozen A6 complete volumes."""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
import csv
from itertools import zip_longest
import io
from pathlib import Path
from runpy import run_path
from time import perf_counter

from codec_a6 import HERE, ROOT, RELEASE, atomic_data, digest, impl, read, write
from evaluate_pilot import load, proof_path

NATIVE_PATH = HERE / 'raster-anchor-native.py'
NATIVE = run_path(str(NATIVE_PATH))
OUT = HERE / 'raster-anchor-native-full'
STATE = ROOT / 'work/masklink-a6/raster-anchor-native-full'
FLOAT_MAGIC = b'MLNF3201'
COUNTS = {'trabit': 30, 'brats': 500, 'ixi': 234}


def slot(row):
    return row['dataset'], str(row['case']), row['modality']


def lock():
    dev = read(NATIVE['OUT'] / 'protocol.json')
    origin = {
        NATIVE_PATH.name: NATIVE_PATH,
        'raster-anchor-native.c': HERE / 'raster-anchor-native.c',
        'raster-anchor-native.dll': NATIVE['OUT'] / 'raster-anchor-native.dll',
        'range.dll': NATIVE['RANGE'],
    }
    for name, path in origin.items():
        if digest(path) != dev['sources'][name]:
            raise ValueError(f'Native development dependency changed: {name}')
    if dev['entropy'] != impl.SETTINGS['entropy']:
        raise ValueError('Native development entropy settings changed')
    weights = read(NATIVE['OUT'] / 'summary.json')['winners']
    if set(weights) != set(COUNTS) or any(v not in NATIVE['WEIGHTS'] for v in weights.values()):
        raise ValueError('Missing development-selected configuration')

    release_sha = digest(RELEASE)
    old = read(HERE / 'full-manifest.json')
    ixi = read(HERE / 'ixi-full-manifest.json')
    if {old['release_sha256'], ixi['release_sha256']} != {release_sha}:
        raise ValueError('A6 manifests do not match the frozen release')
    old_rows = {}
    for name in ('full-volumes.csv', 'ixi-full-volumes.csv'):
        with (HERE / name).open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                key = slot(row)
                if key in old_rows:
                    raise ValueError(f'Duplicate A6 CSV record for {key}')
                old_rows[key] = row
    tasks = defaultdict(list)
    orders = defaultdict(list)
    for job in old['volumes'] + ixi['volumes']:
        key = slot(job)
        row = old_rows.pop(key)
        path = proof_path(job)
        record = read(path)
        decoded = record['decode']
        if (row['exact'] != 'True' or row['sha256'] != job['sha256']
                or int(row['voxels']) != job['voxels'] or record['job'] != job
                or int(row['jpegxl_bytes']) != job['jpegxl_bytes']
                or record['release_sha256'] != release_sha or not record['exact']
                or decoded['sha256'] != job['sha256'] or decoded['shape'] != record['shape']
                or decoded['dtype'] != row['dtype'] or record['dtype'] != row['dtype']
                or decoded['stream_sha256'] != row['stream_sha256']
                or record['stream_sha256'] != row['stream_sha256']
                or record['bytes'] != int(row['bytes'])
                or path.with_name(job['modality'] + '.stream').stat().st_size != record['bytes']):
            raise ValueError(f'A6 pairing proof differs for {key}')
        dataset = job['dataset']
        weight = weights[dataset]
        tasks[dataset].append(dict(dataset=dataset, case=job['case'], modality=job['modality'],
                                   sha256=job['sha256'], voxels=job['voxels'], dtype=row['dtype'],
                                   shape=record['shape'], weight=weight, a6_bytes=record['bytes'],
                                   jpegxl_bytes=job['jpegxl_bytes'], a6_sha256=row['stream_sha256'],
                                   a6_encode_seconds=record['encode_seconds'],
                                   a6_decode_seconds=decoded['decode_seconds']))
    if old_rows or {k: len(v) for k, v in tasks.items()} != COUNTS:
        raise ValueError('Full volume comparison coverage differs')
    baselines = read(HERE / 'full-summary.json')
    baselines['ixi'] = read(HERE / 'ixi-full-summary.json')['summary']
    shared = {}
    for dataset, jobs in tasks.items():
        expected = baselines[dataset]
        totals = tuple(sum(job[key] for job in jobs) for key in ('a6_bytes', 'voxels', 'jpegxl_bytes'))
        if totals != tuple(expected[key] for key in ('bytes', 'voxels', 'jpegxl_bytes')):
            raise ValueError(f'Frozen A6 aggregate counts differ for {dataset}')
        shared[dataset] = (expected['shared_bytes'] if dataset == 'ixi'
                           else expected['resources'] + expected['libraries'])
        for job in jobs:
            if job['dtype'] not in ('<i2', '<f4'):
                raise ValueError(f'Unexpected source dtype: {slot(job)}')
            orders[dataset].append(job)
    interleaved = [job for triplet in zip_longest(*(orders[ds] for ds in COUNTS))
                   for job in triplet if job is not None]
    if len({slot(job) for job in interleaved}) != sum(COUNTS.values()):
        raise ValueError('Duplicate complete-volume slot')

    resources = {name: origin[name].stat().st_size for name in ('raster-anchor-native.dll', 'range.dll')}
    protocol = dict(a6_release_sha256=release_sha, weights=weights,
                    resources=resources, a6_shared_bytes=shared,
                    ixi_standalone_cases=ixi['standalone_cases'],
                    sources={**dev['sources'], Path(__file__).name: digest(Path(__file__))},
                    float32='Existing A6 integer proxy and bit-exact XOR restoration in a counted packet.',
                    jobs=interleaved)
    write(OUT / 'protocol.json', protocol, immutable=True)
    return protocol


def encode(source, weight):
    q = impl.domain.proxy(source)
    raster = NATIVE['encode'](q, weight)
    if source.dtype.str == '<f4':
        extra = impl.domain_codec.float_extra(source, q)
        return FLOAT_MAGIC + impl.PACK(extra) + raster
    return raster


def decode(stream):
    if not stream.startswith(FLOAT_MAGIC):
        return NATIVE['decode'](stream)
    reader = impl.Reader(stream[len(FLOAT_MAGIC):])
    extra = bytes(reader.packet())
    q = NATIVE['decode'](reader.b[reader.at:])
    return impl.domain_codec.restore(q, '<f4', extra)


def stream_path(job):
    dataset, case, modality = slot(job)
    return STATE / dataset / case / (modality + '.stream')


def encode_one(job):
    source = impl.np.ascontiguousarray(load(job))
    if (source.dtype.str != job['dtype'] or list(source.shape) != job['shape']
            or source.size != job['voxels'] or impl.sha_bytes(source) != job['sha256']):
        raise ValueError(f'Input differs from frozen A6 volume {slot(job)}')
    started = perf_counter()
    stream = encode(source, job['weight'])
    seconds = perf_counter() - started
    path = stream_path(job)
    atomic_data(path, stream)
    return dict(bytes=len(stream), sha256=impl.sha_bytes(stream), seconds=seconds)


def decode_one(job, encoded):
    path = stream_path(job)
    data = path.read_bytes()
    stream_sha = impl.sha_bytes(data)
    if len(data) != encoded['bytes'] or stream_sha != encoded['sha256']:
        raise ValueError(f'Physical stream differs for {slot(job)}')
    started = perf_counter()
    source = decode(data)
    seconds = perf_counter() - started
    source_sha = impl.sha_bytes(source)
    if (source_sha != job['sha256'] or source.dtype.str != job['dtype']
            or list(source.shape) != job['shape']):
        raise ValueError(f'Independent lossless decode failed for {slot(job)}')
    result = dict(job=job, bytes=len(data), stream_sha256=stream_sha, decoded_sha256=source_sha,
                  exact=True, encode_seconds=encoded['seconds'], decode_seconds=seconds)
    write(path.with_suffix('.json'), result)
    return result


def run(protocol, workers, decode_workers):
    def remaining():
        for job in protocol['jobs']:
            if not stream_path(job).with_suffix('.json').exists():
                yield job

    todo = iter(remaining())
    pending = {}
    count = 0
    with ThreadPoolExecutor(workers) as enc, ProcessPoolExecutor(decode_workers) as dec:
        def submit():
            job = next(todo, None)
            if job is not None:
                pending[enc.submit(encode_one, job)] = (job, False)

        for _ in range(workers + decode_workers):
            submit()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                job, decoded = pending.pop(future)
                result = future.result()
                if decoded:
                    count += 1
                    print('verified', count, *slot(job), job['dtype'], result['bytes'],
                          f"{result['encode_seconds']:.2f}s/{result['decode_seconds']:.2f}s", flush=True)
                    submit()
                else:
                    pending[dec.submit(decode_one, job, result)] = (job, True)


def group_metrics(rows, resources, a6_shared, paired=False):
    voxels = sum(r['voxels'] for r in rows)
    methods = {key: sum(r[key] for r in rows) for key in ('bytes', 'a6_bytes', 'jpegxl_bytes')}
    archive = dict(bytes=methods['bytes'] + resources, a6_bytes=methods['a6_bytes'] + a6_shared,
                   jpegxl_bytes=methods['jpegxl_bytes'])
    counts = defaultdict(list)
    for row in rows:
        counts[row['case']].append(row)
    if paired and any(len(group) != 2 or group[0]['voxels'] != group[1]['voxels']
                      for group in counts.values()):
        raise ValueError('IXI paired joint denominator differs')
    return dict(volumes=len(rows), cases=len(counts), exact=len(rows),
                float32_volumes=sum(r['dtype'] == '<f4' for r in rows), voxels=voxels,
                streams=methods, archives=archive,
                stream_bpv={key: 8 * value / voxels for key, value in methods.items()},
                archive_bpv={key: 8 * value / voxels for key, value in archive.items()},
                joint_stream_bpv={key: 16 * value / voxels for key, value in methods.items()} if paired else None,
                joint_archive_bpv={key: 16 * value / voxels for key, value in archive.items()} if paired else None,
                archive_difference_vs_a6=archive['bytes'] - archive['a6_bytes'],
                archive_difference_pct_vs_a6=100 * (archive['bytes'] / archive['a6_bytes'] - 1),
                stream_difference_pct_vs_a6=100 * (methods['bytes'] / methods['a6_bytes'] - 1),
                cases_smaller_than_a6=sum(sum(r['bytes'] - r['a6_bytes'] for r in group) < 0
                                          for group in counts.values()),
                average_seconds={key: sum(r[key] for r in rows) / len(rows)
                                 for key in ('encode_seconds', 'decode_seconds',
                                             'a6_encode_seconds', 'a6_decode_seconds')})


def summarize(protocol):
    rows = []
    for job in protocol['jobs']:
        path = stream_path(job)
        record = read(path.with_suffix('.json'))
        if (record['job'] != job or not record['exact'] or record['decoded_sha256'] != job['sha256']
                or record['bytes'] != path.stat().st_size or digest(path) != record['stream_sha256']):
            raise ValueError(f'Invalid final verification for {slot(job)}')
        rows.append({**job, **{key: value for key, value in record.items() if key != 'job'}})
    groups = {ds: [r for r in rows if r['dataset'] == ds] for ds in COUNTS}
    supplement = set(protocol['ixi_standalone_cases'])
    groups['ixi_paired'] = [r for r in groups['ixi'] if r['case'] not in supplement]
    groups['ixi_standalone'] = [r for r in groups['ixi'] if r['case'] in supplement]
    shared = protocol['a6_shared_bytes']
    native_resources = sum(protocol['resources'].values())
    overview = {ds: group_metrics(group, native_resources, shared[ds.split('_')[0]], ds == 'ixi_paired')
                for ds, group in groups.items()}
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_data(OUT / 'volumes.csv', buffer.getvalue().encode('utf-8'))
    write(OUT / 'summary.json', dict(a6_release_sha256=protocol['a6_release_sha256'], exact=len(rows),
                                    native_parameters=0, native_resources=protocol['resources'],
                                    a6_shared_bytes=shared, weights=protocol['weights'], cohorts=overview))
    print(f'Complete: {len(rows)} lossless volumes', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--decode-workers', type=int, default=2)
    args = parser.parse_args()
    protocol = lock()
    print('Frozen complete-volume comparison', COUNTS, flush=True)
    run(protocol, args.workers, args.decode_workers)
    summarize(protocol)
