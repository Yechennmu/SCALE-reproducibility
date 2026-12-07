"""Measure the detail gate on the same paired MSD and BraTS whole volumes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np

from codec_a6 import HERE, RELEASE, ROOT, atomic_data, digest, impl, initialize, read, write
from evaluate_reference_gate import identity, read_bundle, sources_for
from reference_detail import RESULT, Predictor, codec, encode, profile
from reference_gate import MODES, MSD, RESULT as PREV
from run_study import BUNDLE

DATASETS = (MSD, 'brats')
WORK = ROOT / 'work/masklink-a6/reference-detail'
DEVICE = 'cuda'


def lock():
    baseline = PREV / 'protocol.json'
    cases = {ds: read(baseline)['cases'][ds] for ds in DATASETS}
    models = {ds: read(RESULT / f'{ds}.json') for ds in DATASETS}
    for ds in DATASETS:
        if set(cases[ds]) & set(models[ds]['train_cases']):
            raise ValueError(f'Training and evaluation subjects overlap for {ds}')
        profile(ds, active=True)
    files = ['reference_detail.py', 'train_reference_detail.py', 'evaluate_reference_detail.py']
    protocol = dict(cases=cases, baseline_sha256=digest(baseline), release_sha256=digest(RELEASE),
                    checkpoints={ds: models[ds]['sha256'] for ds in DATASETS},
                    code={name: digest(HERE / name) for name in files},
                    scope='Paired pilot on the previously measured subjects. One architecture and '
                          'training schedule, fixed without fitting or selecting on these subjects.')
    write(RESULT / 'protocol.json', protocol, immutable=True)
    return protocol


def encode_volume(dataset, mode, source, support, references):
    preset = profile(dataset, active=bool(references), shared=support is not None)
    mask = impl.domain.proxy(source) != 0 if support is None else support
    predictor = Predictor(preset['config'], mode, DEVICE, references, mask, preset)
    return encode(source, predictor, mode)


def decode_volume(dataset, mode, stream, support, references):
    preset = profile(dataset, active=bool(references), shared=support is not None)
    return codec().decode(stream, DEVICE, references, shared_mask=support, presets={dataset: preset},
                          expected_stream=(dataset, mode))


def encode_case(dataset, case):
    previous_file = PREV / dataset / f'{case}.json'
    previous = read(previous_file)
    stream_path = Path(previous['shared']['path'])
    archive, reader, shape, packet = read_bundle(stream_path)
    if (impl.sha_bytes(archive) != previous['shared']['sha256'] or len(archive) != previous['shared']['bytes']
            or previous['protocol_sha256'] != digest(PREV / 'protocol.json')):
        raise ValueError(f'Prior A6 baseline differs for {case}')
    support = impl.mask_unpack(packet, shape)
    sources = sources_for(dataset, case)
    for source, proof in zip(sources, previous['independent'], strict=True):
        if any(proof[k] != v for k, v in identity(source).items()):
            raise ValueError(f'Source differs from prior round for {case}')
    if not np.array_equal(support, np.logical_or.reduce([impl.domain.proxy(a) != 0 for a in sources])):
        raise ValueError(f'Shared mask differs for {case}')
    modes = MODES[dataset]
    root_header = archive[:len(BUNDLE)+reader.at]
    first = bytes(reader.packet())
    first_proof = previous['shared']['volumes'][0]
    if impl.sha_bytes(first) != first_proof['sha256']:
        raise ValueError(f'First member differs for {case}')
    parts = [root_header, impl.PACK(first)]
    rows = [dict(mode=modes[0], bytes=len(first), sha256=first_proof['sha256'],
                 active=False, ledger=first_proof['ledger'])]
    references = {modes[0]: impl.domain.proxy(sources[0])}
    start = perf_counter()
    for mode, source in zip(modes[1:], sources[1:], strict=True):
        payload, ledger = encode_volume(dataset, mode, source, support, references)
        parts.append(impl.PACK(payload))
        rows.append(dict(mode=mode, bytes=len(payload), sha256=impl.sha_bytes(payload), active=True, ledger=ledger))
        references[mode] = impl.domain.proxy(source)
        print('encoded', dataset, case, mode, len(payload), flush=True)
    impl.torch.cuda.synchronize()
    elapsed = perf_counter() - start
    folder = WORK / dataset / case
    path = folder / 'detail.stream'
    atomic_data(path, b''.join(parts))
    baseline = {tag: dict(bytes=previous[tag]['bytes'], sha256=previous[tag]['sha256'])
                for tag in ('shared', 'reference')}
    baseline['independent'] = dict(bytes=sum(x['bytes'] for x in previous['independent']))
    return dict(dataset=dataset, case=case, path=str(path), sha256=digest(path), bytes=path.stat().st_size,
                baseline=baseline, baseline_proof_sha256=digest(previous_file), volumes=rows,
                source=previous['independent'], mask_bytes=len(packet), encode_seconds_excluding_reused_first=elapsed)


def verify_case(row):
    dataset, case = row['dataset'], row['case']
    archive, reader, shape, packet = read_bundle(Path(row['path']))
    if len(archive) != row['bytes'] or impl.sha_bytes(archive) != row['sha256'] or len(packet) != row['mask_bytes']:
        raise ValueError(f'Case stream differs for {case}')
    support = impl.mask_unpack(packet, shape)
    all_support = np.zeros_like(support)
    references = {}
    start = perf_counter()
    for mode, volume, proof in zip(MODES[dataset], row['volumes'], row['source'], strict=True):
        data = bytes(reader.packet())
        header = impl.Reader(data[len(impl.MAGIC):])
        if (not data.startswith(impl.MAGIC) or header.packet() or volume['active'] != bool(references)
                or len(data) != volume['bytes'] or impl.sha_bytes(data) != volume['sha256']):
            raise ValueError(f'Unexpected packets or repeated mask for {case}/{mode}')
        restored, q = decode_volume(dataset, mode, data, support, references)
        observed = identity(restored)
        if any(proof[k] != v for k, v in observed.items()):
            raise ValueError(f'Independent lossless check failed for {case}/{mode}')
        references[mode] = q
        all_support |= q != 0
        volume['decoded'] = observed
    if reader.at != len(reader.b) or not np.array_equal(support, all_support):
        raise ValueError(f'Unexpected mask or case tail for {case}')
    impl.torch.cuda.synchronize()
    row.update(decode_seconds=perf_counter()-start, protocol_sha256=digest(RESULT / 'protocol.json'))
    write(RESULT / dataset / f'{case}.json', row)
    print('verified', dataset, case, 'delta to off', row['bytes']-row['baseline']['shared']['bytes'], flush=True)
    return row


def check_single(dataset):
    mode = MODES[dataset][-1]
    rng = np.random.default_rng(42)
    source = rng.integers(0, 1000, size=(4, 32, 32), dtype='<i2')
    current, _ = encode_volume(dataset, mode, source, None, {})
    preset = profile(dataset, shared=False)
    old = impl.Predictor(preset['config'], mode, DEVICE, {}, source != 0, preset)
    expected = impl.encode(source, old, mode)[0]
    decoded, _ = decode_volume(dataset, mode, current, None, {})
    if expected != current or identity(decoded) != identity(source):
        raise ValueError(f'Standalone behavior changed for {dataset}')
    return dict(byte_identical=True, exact=True, mode=mode)


def summarize(dataset, rows, standalone):
    meta = read(RESULT / f'{dataset}.json')
    base = read(PREV / dataset / 'summary.json')
    byte_totals = {tag: sum(r['baseline'][tag]['bytes'] for r in rows)
                   for tag in ('independent', 'shared', 'reference')}
    byte_totals['detail'] = sum(r['bytes'] for r in rows)
    voxels = sum(v['voxels'] for r in rows for v in r['source'])
    if any(base['bytes'][tag] != byte_totals[tag] for tag in ('independent', 'shared', 'reference')):
        raise ValueError(f'Historical totals differ for {dataset}')
    delta = byte_totals['detail'] - byte_totals['shared']
    summary = dict(dataset=dataset, cases=[r['case'] for r in rows], voxels=voxels,
                   bytes=byte_totals, bpv={tag: 8*size/voxels for tag, size in byte_totals.items()},
                   archive_delta_to_shared=delta+meta['bytes'], delta_to_shared=delta,
                   percent_to_shared=100*delta/byte_totals['shared'],
                   archive_bpv_detail=8*(byte_totals['detail']+base['base_resources']+meta['bytes'])/voxels,
                   parameters_added=meta['parameters'], weights_added_bytes=meta['bytes'],
                   exactly_decoded_volumes=sum(len(r['volumes']) for r in rows), standalone_check=standalone,
                   case_deltas={r['case']: r['bytes']-r['baseline']['shared']['bytes'] for r in rows})
    write(RESULT / dataset / 'summary.json', summary)
    print('summary', summary, flush=True)


def run(encoders):
    protocol = lock()
    rows = {ds: [] for ds in DATASETS}
    with (ProcessPoolExecutor(encoders, initializer=initialize) as coding,
          ProcessPoolExecutor(1, initializer=initialize) as decoding):
        single = {ds: decoding.submit(check_single, ds) for ds in DATASETS}
        pending = []
        for cases in zip(*(protocol['cases'][ds] for ds in DATASETS), strict=True):
            for ds, case in zip(DATASETS, cases, strict=True):
                path = RESULT / ds / f'{case}.json'
                if path.exists():
                    row = read(path)
                    if (row['protocol_sha256'] != digest(RESULT / 'protocol.json')
                            or row['baseline_proof_sha256'] != digest(PREV / ds / path.name)
                            or row['sha256'] != digest(Path(row['path']))):
                        raise ValueError(f'Cached proof differs for {case}')
                    rows[ds].append(row)
                else:
                    pending.append(coding.submit(encode_case, ds, case))
        verification = [decoding.submit(verify_case, task.result()) for task in as_completed(pending)]
        for task in as_completed(verification):
            row = task.result()
            rows[row['dataset']].append(row)
        for ds in DATASETS:
            summarize(ds, rows[ds], single[ds].result())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoders', type=int, default=2)
    args = parser.parse_args()
    run(args.encoders)
