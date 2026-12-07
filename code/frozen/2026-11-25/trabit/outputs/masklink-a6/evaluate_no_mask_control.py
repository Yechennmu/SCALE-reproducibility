"""Complete the fixed nine-case mask by residual-correction ablation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from codec_a6 import HERE, atomic_data, digest, impl, initialize, read, write
from evaluate_no_mask import MAGIC, PILOT, RESULT as DENSE, STREAMS, shared_proof, verify_payload
from evaluate_ordered_residual import baseline, historical
from evaluate_reference_gate import identity, sources_for
from ordered_residual import ORDER, encode_member, load_weights
from reference_gate import MODES as SOURCE_ORDER

RESULT = DENSE / 'correction-off'


def seal(dataset, cases):
    path = DENSE/dataset/'protocol.json'
    prior = read(path)
    _, weights = load_weights(dataset)
    if (prior['cases'] != cases or prior['modalities'] != list(ORDER[dataset])
            or prior['weights']['sha256'] != digest(weights)):
        raise ValueError(f'Existing dense protocol differs for {dataset}')
    for name, checksum in prior['code'].items():
        if digest(HERE/name) != checksum:
            raise ValueError(f'Existing dense codec changed: {name}')
    plan = dict(dataset=dataset, cases=cases, dense_protocol_sha256=digest(path),
                implementation_sha256=digest(Path(__file__)),
                rule='Full grid, no mask payload, no cross-sequence correction. Standard A6 prediction residuals.')
    target = RESULT/dataset/'protocol.json'
    write(target, plan, immutable=True)
    return digest(target)


def dense_row(dataset, case):
    path = DENSE/dataset/f'{case}.json'
    if not path.is_file():
        return None
    row = read(path)
    if row['protocol_sha256'] != digest(DENSE/dataset/'protocol.json'):
        raise ValueError(f'Existing dense proof differs for {dataset}/{case}')
    return row


def encode_case(dataset, case, expected, signature):
    start = perf_counter()
    dense = dense_row(dataset, case)
    prior = {}
    if dense is not None:
        data = Path(dense['path']).read_bytes()
        if (not data.startswith(MAGIC) or dense['source'] != expected
                or len(data) != dense['bytes'] or impl.sha_bytes(data) != dense['sha256']):
            raise ValueError(f'Existing dense stream differs for {dataset}/{case}')
        reader = impl.Reader(data[len(MAGIC):])
        for mode, volume, source in zip(ORDER[dataset], dense['volumes'], expected, strict=True):
            payload = bytes(reader.packet())
            if (volume['mode'] != mode or impl.sha_bytes(payload) != volume['sha256']
                    or any(source[key] != value for key, value in volume['decoded'].items())):
                raise ValueError(f'Existing dense volume differs for {case}/{mode}')
            prior[mode] = (volume, payload)
        if reader.at != len(reader.b):
            raise ValueError(f'Trailing data in existing dense stream {case}')

    weights, asset = load_weights(dataset)
    sources = None
    parts, volumes = [MAGIC], []
    for mode, source in zip(ORDER[dataset], expected, strict=True):
        previous, payload = prior.get(mode, (None, None))
        reused = previous is not None and not previous['active']
        if not reused:
            if sources is None:
                sources = dict(zip(SOURCE_ORDER[dataset], sources_for(dataset, case), strict=True))
            array = sources[mode]
            if any(source[k] != value for k, value in identity(array).items()):
                raise ValueError(f'Source identity differs for {case}/{mode}')
            support = np.ones(array.shape, dtype=bool)
            payload, _, _ = encode_member(dataset, mode, array, support, {}, weights, digest(asset))
        if previous is not None and len(payload) != previous['off_bytes']:
            raise ValueError(f'Control size differs from the recorded A6 candidate for {case}/{mode}')
        parts.append(impl.PACK(payload))
        volumes.append(dict(mode=mode, active=False, reused=reused, mask_bytes=0,
                            bytes=len(payload), sha256=impl.sha_bytes(payload)))
    impl.torch.cuda.synchronize()
    data = b''.join(parts)
    path = STREAMS/'correction-off'/dataset/f'{case}.stream'
    atomic_data(path, data)
    row = dict(dataset=dataset, case=case, path=str(path), bytes=len(data), sha256=impl.sha_bytes(data),
               source=expected, volumes=volumes, protocol_sha256=signature, encode_seconds=perf_counter()-start)
    write(RESULT/dataset/f'{case}.encoded.json', row)
    print('encoded no mask correction off', dataset, case, len(data), flush=True)
    return row


def verify(row):
    data = Path(row['path']).read_bytes()
    if len(data) != row['bytes'] or impl.sha_bytes(data) != row['sha256']:
        raise ValueError(f'Control stream differs for {row["case"]}')
    start = perf_counter()
    verify_payload(row['dataset'], data, row['volumes'], row['source'], standalone=True)
    row['decode_seconds'] = perf_counter()-start
    write(RESULT/row['dataset']/f'{row["case"]}.json', row)
    print('verified no mask correction off', row['dataset'], row['case'], row['bytes'], flush=True)
    return row


def summarize(dataset, cases, rows):
    matrix = []
    for case in cases:
        if case not in rows:
            continue
        off = rows[case]
        on = dense_row(dataset, case)
        shared = shared_proof(dataset, case)
        if on is not None:
            payload_sizes = [v['bytes'] for v in off['volumes']]
            if on['source'] != off['source'] or payload_sizes != [v['off_bytes'] for v in on['volumes']]:
                raise ValueError(f'Unmatched dense correction contrast for {dataset}/{case}')
        if on is None or shared is None:
            continue
        if shared['source'] != off['source']:
            raise ValueError(f'Unmatched shared-mask contrast for {dataset}/{case}')
        matrix.append(dict(case=case, voxels=sum(v['voxels'] for v in off['source']),
                           dense_off=off['bytes'], dense_on=on['bytes'],
                           shared_off=shared['off_bytes'], shared_on=shared['bytes']))
    voxels = sum(r['voxels'] for r in matrix)
    totals = {key: sum(r[key] for r in matrix)
              for key in ('dense_off', 'dense_on', 'shared_off', 'shared_on')}
    effects = dict(mask_off=totals['dense_off']-totals['shared_off'],
                   mask_on=totals['dense_on']-totals['shared_on'],
                   correction_dense=totals['dense_off']-totals['dense_on'],
                   correction_shared=totals['shared_off']-totals['shared_on'])
    effects['correction_gain_shared_minus_dense'] = effects['correction_shared']-effects['correction_dense']
    summary = dict(dataset=dataset, cases_expected=len(cases), cases_verified=len(rows),
                   volumes_verified=sum(len(r['volumes']) for r in rows.values()), cases_matched=len(matrix),
                   complete=len(matrix)==len(cases), voxels=voxels, bytes=totals,
                   bpv={k:8*v/voxels for k,v in totals.items()} if voxels else {},
                   savings_bytes=effects, per_case=matrix)
    write(RESULT/dataset/'progress.json', summary)
    if summary['complete']:
        write(RESULT/dataset/'summary.json', summary)
        print('factorial complete', dataset, summary['bpv'], effects, flush=True)


def run(summarize_only):
    _, jobs, full, standalone = baseline()
    panel = read(PILOT)['cases']
    rows = {ds: {} for ds in ORDER}
    queued = []
    for ds, modes in ORDER.items():
        cases = panel[ds]
        if len(cases) != 3 or len(set(cases)) != 3 or not set(cases) <= set(full[ds]) or set(cases) & standalone:
            raise ValueError(f'Invalid fixed panel for {ds}')
        signature = seal(ds, cases)
        for index, case in enumerate(cases):
            proof = RESULT/ds/f'{case}.json'
            cached = RESULT/ds/f'{case}.encoded.json'
            row = read(proof) if proof.is_file() else read(cached) if cached.is_file() else None
            if row is not None and (row['protocol_sha256'] != signature or digest(Path(row['path'])) != row['sha256']):
                raise ValueError(f'Cached control differs for {ds}/{case}')
            if proof.is_file():
                rows[ds][case] = row
            elif not summarize_only:
                queued.append((index, ds, case, signature, row))
        summarize(ds, cases, rows[ds])
    if not queued:
        return
    with ProcessPoolExecutor(1, initializer=initialize) as decoder:
        for _, ds, case, signature, row in sorted(queued):
            if row is None:
                row = encode_case(ds, case, historical(ds, case, jobs.get(ds, {})), signature)
            rows[ds][case] = decoder.submit(verify, row).result()
            summarize(ds, panel[ds], rows[ds])
    for ds in ORDER:
        summarize(ds, panel[ds], rows[ds])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summarize-only', action='store_true')
    options = parser.parse_args()
    initialize()
    run(options.summarize_only)
