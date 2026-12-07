"""Compare dense ordered residual coding against the shared-mask test run."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from codec_a6 import HERE, RELEASE, ROOT, atomic_data, digest, impl, initialize, read, write
import evaluate_ordered_residual as shared_runner
from evaluate_ordered_residual import baseline, historical
from evaluate_reference_gate import identity, sources_for
from ordered_residual import ORDER, RESULT as ORDERED, ResidualCodec, encode_member, load_weights
from reference_gate import MODES as SOURCE_ORDER
from reference_residual import FLAG, unpack_member

MAGIC = b'MLABDEN1'
RESULT = ORDERED / 'no-mask-ablation'
STREAMS = ROOT / 'work/masklink-a6/ordered-residual/no-mask-ablation'
SHARED = ORDERED / 'full'
PILOT = HERE / 'reference-gate/protocol.json'


def lock(dataset, manifest, cases, standalone):
    _, weights = load_weights(dataset)
    meta = read(weights.with_suffix('.json'))
    if set(meta['train_cases']) & set(cases):
        raise ValueError(f'Test subjects overlap training for {dataset}')
    names = (Path(__file__).name, 'ordered_residual.py', 'reference_residual.py', 'evaluate_ordered_residual.py')
    plan = dict(dataset=dataset, cases=cases, modalities=list(ORDER[dataset]), weights=meta,
                case_selection_sha256=digest(PILOT),
                standalone_cases=sorted(set(cases) & standalone), release_sha256=digest(RELEASE),
                baseline_manifest_sha256=digest(manifest), code={name: digest(HERE/name) for name in names},
                rule='Encode the full grid including all background zeros. No mask payload. '
                     'Use the frozen residual weights and select the shorter whole-volume packet. '
                     'Standalone volumes are dense and have no cross-sequence references.')
    path = RESULT/dataset/'protocol.json'
    write(path, plan, immutable=True)
    return digest(path)


def encode_arrays(dataset, sources, standalone):
    weights, asset = load_weights(dataset)
    asset_sha = digest(asset)
    if not standalone and len({a.shape for a in sources}) != 1:
        raise ValueError(f'Joint volumes use different grids for {dataset}')
    parts, refs, records = [MAGIC], {}, []
    for mode, array in zip(ORDER[dataset], sources, strict=True):
        support = np.ones(array.shape, dtype=bool)
        off, on, residual = encode_member(dataset, mode, array, support, refs, weights, asset_sha)
        active = on is not None and len(on) < len(off)
        payload = on if active else off
        parts.append(impl.PACK(payload))
        records.append(dict(mode=mode, bytes=len(payload), off_bytes=len(off),
                            candidate_bytes=len(on) if on is not None else None,
                            active=active, sha256=impl.sha_bytes(payload), mask_bytes=0))
        if not standalone and residual is not None:
            refs[mode] = residual
    impl.torch.cuda.synchronize()
    return b''.join(parts), records


def encode_case(dataset, case, expected, standalone, signature):
    original = dict(zip(SOURCE_ORDER[dataset], sources_for(dataset, case), strict=True))
    sources = [original[mode] for mode in ORDER[dataset]]
    for array, source in zip(sources, expected, strict=True):
        if any(source[k] != v for k, v in identity(array).items()):
            raise ValueError(f'Source identity differs for {dataset}/{case}')
    start = perf_counter()
    payload, records = encode_arrays(dataset, sources, standalone)
    path = STREAMS/dataset/f'{case}.stream'
    atomic_data(path, payload)
    row = dict(dataset=dataset, case=case, standalone=standalone, path=str(path), bytes=len(payload),
               sha256=impl.sha_bytes(payload), encode_seconds=perf_counter()-start, source=expected,
               volumes=records, protocol_sha256=signature)
    write(RESULT/dataset/f'{case}.encoded.json', row)
    print('encoded no mask', dataset, case, len(payload), flush=True)
    return row


def verify_payload(dataset, data, records, expected, standalone):
    if not data.startswith(MAGIC):
        raise ValueError('Invalid dense case signature')
    reader = impl.Reader(data[len(MAGIC):])
    codec = ResidualCodec(dataset, 'cuda')
    refs = {}
    for mode, record, source in zip(ORDER[dataset], records, expected, strict=True):
        payload = bytes(reader.packet())
        mask, _, inner = unpack_member(payload)
        header = json.loads(bytes(inner.packet()))
        if (mask or header['mode'] != mode or header['shape'] != source['shape']
                or bool(header['config'].get(FLAG)) != record['active']
                or (record['active'] and (standalone or not refs))
                or len(payload) != record['bytes'] or impl.sha_bytes(payload) != record['sha256']):
            raise ValueError(f'Invalid dense volume packet for {dataset}/{mode}')
        support = np.ones(header['shape'], dtype=bool)
        _, array, residual = codec.member(payload, mode, support, refs)
        observed = identity(array)
        if any(source[key] != value for key, value in observed.items()):
            raise ValueError(f'Dense independent decode differs for {dataset}/{mode}')
        record['decoded'] = observed
        if not standalone:
            refs[mode] = residual
    if reader.at != len(reader.b):
        raise ValueError('Unexpected dense case trailer')
    impl.torch.cuda.synchronize()


def verify_case(row):
    data = Path(row['path']).read_bytes()
    if len(data) != row['bytes'] or impl.sha_bytes(data) != row['sha256']:
        raise ValueError(f'Dense case stream differs for {row["case"]}')
    start = perf_counter()
    verify_payload(row['dataset'], data, row['volumes'], row['source'], row['standalone'])
    row['decode_seconds'] = perf_counter()-start
    write(RESULT/row['dataset']/f'{row["case"]}.json', row)
    print('verified no mask', row['dataset'], row['case'], row['bytes'], flush=True)
    return row


def shared_proof(dataset, case):
    for folder in (SHARED, ORDERED/'pilot', RESULT/'shared-control'/'ablation'):
        path = folder/dataset/f'{case}.json'
        if path.is_file():
            row = read(path)
            if all(member.get('decoded') for member in row['volumes']):
                return row
    return None


def verify_shared(case, expected, dataset, signature):
    old_result, old_streams = shared_runner.RESULT, shared_runner.STREAMS
    shared_runner.RESULT = RESULT/'shared-control'
    shared_runner.STREAMS = STREAMS/'shared-control'
    try:
        cached = shared_runner.RESULT/'ablation'/dataset/f'{case}.encoded.json'
        row = read(cached) if cached.is_file() else shared_runner.encode_case(
            dataset, case, expected, False, 'ablation', signature)
        if (row['source'] != expected or row['protocol_sha256'] != signature
                or digest(Path(row['path'])) != row['sha256']):
            raise ValueError(f'Cached shared control differs for {dataset}/{case}')
        return shared_runner.verify(row, 'ablation')
    finally:
        shared_runner.RESULT, shared_runner.STREAMS = old_result, old_streams


def summarize(dataset, cases, rows):
    paired = []
    for case in cases:
        if case not in rows:
            continue
        dense = rows[case]
        shared = shared_proof(dataset, case)
        if shared is None:
            continue
        if shared['source'] != dense['source'] or shared['standalone'] != dense['standalone']:
            raise ValueError(f'Shared and dense sources differ for {dataset}/{case}')
        paired.append(dict(case=case, no_mask_bytes=dense['bytes'], shared_bytes=shared['bytes'],
                           standalone=dense['standalone'], voxels=sum(v['voxels'] for v in dense['source'])))
    voxels = sum(r['voxels'] for r in paired)
    totals = {key: sum(r[key] for r in paired) for key in ('no_mask_bytes', 'shared_bytes')}
    if voxels:
        totals.update(no_mask_bpv=8*totals['no_mask_bytes']/voxels, shared_bpv=8*totals['shared_bytes']/voxels,
                      delta_bytes=totals['no_mask_bytes']-totals['shared_bytes'])
    metrics = dict(dataset=dataset, cases_verified=len(rows), cases_expected=len(cases),
                   volumes_verified=sum(len(r['volumes']) for r in rows.values()), cases_matched=len(paired),
                   complete=len(rows)==len(cases), comparison_complete=len(paired)==len(cases),
                   matched_voxels=voxels, matched_totals=totals, per_case=paired)
    write(RESULT/dataset/'progress.json', metrics)
    if metrics['complete'] and metrics['comparison_complete']:
        write(RESULT/dataset/'summary.json', metrics)
        print('ablation complete', dataset, totals, flush=True)


def run(datasets):
    manifests, jobs, full_cases, standalone = baseline()
    panel = read(PILOT)['cases']
    cases = {ds: panel[ds] for ds in datasets}
    for ds in datasets:
        chosen = set(cases[ds])
        if len(cases[ds]) != 3 or len(chosen) != 3 or not chosen <= set(full_cases[ds]) or chosen & standalone:
            raise ValueError(f'Invalid fixed three-case ablation panel for {ds}')
    signatures = {ds: lock(ds, manifests[ds], cases[ds], standalone) for ds in datasets}
    rows = {ds: {} for ds in datasets}
    todo = []
    for ds in datasets:
        for index, case in enumerate(cases[ds]):
            root = RESULT/ds
            proof, encoded = root/f'{case}.json', root/f'{case}.encoded.json'
            row = read(proof) if proof.is_file() else read(encoded) if encoded.is_file() else None
            if row is not None and (row['protocol_sha256'] != signatures[ds]
                                    or digest(Path(row['path'])) != row['sha256']):
                raise ValueError(f'Cached dense evidence differs for {ds}/{case}')
            if proof.is_file():
                rows[ds][case] = row
            else:
                todo.append((index, ds, case, row))
        summarize(ds, cases[ds], rows[ds])
    with ProcessPoolExecutor(1, initializer=initialize) as decoder:
        for _, ds, case, row in sorted(todo):
            if row is None:
                expected = historical(ds, case, jobs.get(ds, {}))
                row = encode_case(ds, case, expected, case in standalone and ds == 'ixi', signatures[ds])
            rows[ds][case] = decoder.submit(verify_case, row).result()
            summarize(ds, cases[ds], rows[ds])
        for ds in datasets:
            for case in cases[ds]:
                if shared_proof(ds, case) is None:
                    decoder.submit(verify_shared, case, rows[ds][case]['source'], ds, signatures[ds]).result()
    for ds in datasets:
        summarize(ds, cases[ds], rows[ds])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=list(ORDER))
    args = parser.parse_args()
    initialize()
    run(args.datasets)
