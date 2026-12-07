"""Compare cross-modality residual coding on the same complete A6 pilot cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from codec_a6 import HERE, RELEASE, ROOT, atomic_data, digest, impl, initialize, read, write
from evaluate_reference_gate import identity, read_bundle
from reference_gate import MODES, MSD, RESULT as A6, profile
from reference_residual import FLAG, RESULT, ResidualCodec, unpack_member
from run_study import BUNDLE

DATASETS = (MSD, 'brats')
WORK = ROOT / 'work/masklink-a6/reference-residual'


def lock():
    baseline = A6 / 'protocol.json'
    cases = {ds: read(baseline)['cases'][ds] for ds in DATASETS}
    assets = {}
    for ds in DATASETS:
        path = RESULT / f'{ds}.weights.zst'
        meta = read(path.with_suffix('.json'))
        if digest(path) != meta['sha256'] or set(cases[ds]) & set(meta['train_cases']):
            raise ValueError(f'Invalid training checkpoint for {ds}')
        assets[ds] = meta
    files = ('reference_residual.py', 'train_reference_residual.py', Path(__file__).name)
    protocol = dict(cases=cases, shared_a6_sha256=digest(baseline), release_sha256=digest(RELEASE),
                    weights=assets, code={name: digest(HERE/name) for name in files},
                    policy='Compare forced residual coding and per-member selection of the smaller physical '
                           'payload. Ties select A6. Selection is indicated by the volume codec header.')
    write(RESULT / 'protocol.json', protocol, immutable=True)
    return protocol


def write_case(header, parts, path):
    atomic_data(path, b''.join([header, *map(impl.PACK, parts)]))
    return dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size)


def encode_case(dataset, case):
    previous = A6/dataset/f'{case}.json'
    prior = read(previous)
    stream = Path(prior['shared']['path'])
    original, reader, shape, packet = read_bundle(stream)
    if (impl.sha_bytes(original) != prior['shared']['sha256'] or len(original) != prior['shared']['bytes']
            or prior['protocol_sha256'] != digest(A6/'protocol.json')):
        raise ValueError(f'Invalid A6 control for {case}')
    support = impl.mask_unpack(packet, shape)
    header = original[:len(BUNDLE)+reader.at]
    codec = ResidualCodec(dataset, 'cuda')
    candidates, selected, members, refs = [], [], [], {}
    start = perf_counter()
    for mode, proof, expected in zip(MODES[dataset], prior['shared']['volumes'], prior['independent'], strict=True):
        old = bytes(reader.packet())
        if len(old) != proof['bytes'] or impl.sha_bytes(old) != proof['sha256']:
            raise ValueError(f'Invalid A6 member {case}/{mode}')
        candidate, array, residual = codec.member(old, mode, support, refs, transcode=bool(refs))
        if any(expected[k] != value for k, value in identity(array).items()):
            raise ValueError(f'A6 source identity changed for {case}/{mode}')
        refs[mode] = residual
        candidates.append(candidate)
        active = len(candidate) < len(old)
        choice = candidate if active else old
        selected.append(choice)
        members.append(dict(mode=mode, shared_bytes=len(old), forced_bytes=len(candidate), selected_bytes=len(choice),
                            active=active, shared_sha256=impl.sha_bytes(old), forced_sha256=impl.sha_bytes(candidate)))
        print('encoded', dataset, case, mode, len(candidate)-len(old), flush=True)
    if reader.at != len(reader.b):
        raise ValueError(f'Trailing A6 data for {case}')
    folder = WORK/dataset/case
    forced = write_case(header, candidates, folder/'forced.stream')
    adaptive = write_case(header, selected, folder/'adaptive.stream')
    return dict(dataset=dataset, case=case, forced=forced, adaptive=adaptive, members=members,
                source=prior['independent'], original=prior['shared']['bytes'], baseline_path=str(previous),
                baseline_sha256=digest(previous), transcode_seconds=perf_counter()-start)


def verify_variant(row, tag, device='cuda'):
    dataset, case = row['dataset'], row['case']
    record = row[tag]
    archive, reader, shape, packet = read_bundle(Path(record['path']))
    if len(archive) != record['bytes'] or impl.sha_bytes(archive) != record['sha256']:
        raise ValueError(f'Corrupted case container for {case}/{tag}')
    support = impl.mask_unpack(packet, shape)
    union = np.zeros(shape, dtype=bool)
    refs = {}
    codec = ResidualCodec(dataset, device)
    start = perf_counter()
    for mode, member, expected in zip(MODES[dataset], row['members'], row['source'], strict=True):
        data = bytes(reader.packet())
        mask, _, inner = unpack_member(data)
        config = json.loads(bytes(inner.packet()))['config']
        enabled = member['active'] if tag == 'adaptive' else bool(refs)
        required_sha = member['forced_sha256'] if enabled else member['shared_sha256']
        if mask or bool(config.get(FLAG)) != enabled or impl.sha_bytes(data) != required_sha:
            raise ValueError(f'Incorrect selection or repeated mask for {case}/{mode}')
        _, restored, residual = codec.member(data, mode, support, refs)
        observed = identity(restored)
        if any(expected[k] != value for k, value in observed.items()):
            raise ValueError(f'{device} independent bitwise check failed for {case}/{mode}')
        refs[mode] = residual
        union |= impl.domain.proxy(restored) != 0
        member[f'{tag}_{device}_decoded'] = observed
    if reader.at != len(reader.b) or not np.array_equal(support, union):
        raise ValueError(f'Malformed union support or trailing data for {case}/{tag}')
    record[f'{device}_decode_seconds'] = perf_counter()-start


def verify(row):
    for tag in ('forced', 'adaptive'):
        verify_variant(row, tag)
    ds, case = row['dataset'], row['case']
    row['protocol_sha256'] = digest(RESULT/'protocol.json')
    write(RESULT/ds/f'{case}.json', row)
    print('verified', ds, case, *(row[tag]['bytes']-row['original'] for tag in ('forced','adaptive')), flush=True)
    return row


def standalone(dataset):
    mode = MODES[dataset][-1]
    array = np.random.default_rng(42).integers(0, 1200, size=(4, 32, 32), dtype='<i2')
    codec = ResidualCodec(dataset, 'cuda')
    preset = profile(dataset, shared=False)
    predictor = impl.Predictor(preset['config'], mode, 'cuda', {}, array != 0, preset)
    data = impl.encode(array, predictor, mode)[0]
    built, restored, residual = codec.member(data, mode, None, {})
    if built != data or residual.any() or not np.array_equal(array, restored):
        raise ValueError(f'Single-sequence bypass differs for {dataset}')
    return dict(mode=mode, exact=True, same_bytes=True)


def summarize(dataset, rows, single):
    prior = read(A6/dataset/'summary.json')
    best = read(HERE/'reference-detail/recomputed'/dataset/'summary.json')
    weights = read(RESULT/f'{dataset}.weights.json')
    voxels = sum(v['voxels'] for r in rows for v in r['source'])
    shared = sum(r['original'] for r in rows)
    if shared != prior['bytes']['shared'] or voxels != prior['voxels']:
        raise ValueError(f'A6 cohort differs for {dataset}')
    totals = dict(shared=shared, prior_gate=prior['bytes']['reference'], prior_detail=best['bytes']['recomputed'])
    totals.update({tag: sum(r[tag]['bytes'] for r in rows) for tag in ('forced','adaptive')})
    deltas = {tag: totals[tag]-shared for tag in ('forced','adaptive')}
    archive = {tag: delta+weights['bytes'] for tag, delta in deltas.items()}
    mod = {mode: {tag: sum(r['members'][i][f'{tag}_bytes']-r['members'][i]['shared_bytes'] for r in rows)
                  for tag in ('forced', 'selected')} for i, mode in enumerate(MODES[dataset])}
    summary = dict(dataset=dataset, cases=[r['case'] for r in rows], voxels=voxels,
                   bytes=totals, bpv={tag: 8*b/voxels for tag,b in totals.items()},
                   delta_to_shared=deltas, archive_delta_to_shared=archive,
                   adaptive_active_volumes=sum(m['active'] for r in rows for m in r['members']),
                   exact_volumes_per_variant=sum(len(r['members']) for r in rows),
                   parameter_bytes=weights['bytes'], by_modality_delta=mod, single=single)
    write(RESULT/dataset/'summary.json', summary)
    print('summary', summary, flush=True)


def run(encoders, decoders):
    protocol = lock()
    rows = {ds: [] for ds in DATASETS}
    with (ProcessPoolExecutor(encoders, initializer=initialize) as enc,
          ProcessPoolExecutor(decoders, initializer=initialize) as dec):
        single = {ds: dec.submit(standalone, ds) for ds in DATASETS}
        pending = []
        for cases in zip(*(protocol['cases'][ds] for ds in DATASETS), strict=True):
            for ds, case in zip(DATASETS, cases, strict=True):
                path = RESULT/ds/f'{case}.json'
                if path.exists():
                    row = read(path)
                    if (row['protocol_sha256'] != digest(RESULT/'protocol.json')
                            or row['baseline_sha256'] != digest(Path(row['baseline_path']))
                            or any(row[tag]['sha256'] != digest(Path(row[tag]['path'])) for tag in ('forced','adaptive'))):
                        raise ValueError(f'Cached evidence changed for {case}')
                    rows[ds].append(row)
                else:
                    pending.append(enc.submit(encode_case, ds, case))
        verifies = [dec.submit(verify, f.result()) for f in as_completed(pending)]
        for f in as_completed(verifies):
            row = f.result()
            rows[row['dataset']].append(row)
        for ds in DATASETS:
            summarize(ds, sorted(rows[ds], key=lambda r: protocol['cases'][ds].index(r['case'])), single[ds].result())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoders', type=int, default=2)
    parser.add_argument('--decoders', type=int, default=2)
    args = parser.parse_args()
    run(args.encoders, args.decoders)
