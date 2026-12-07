"""Evaluate ordered residual coding with one embedded mask per volume."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from codec_a6 import HERE, RELEASE, ROOT, atomic_data, digest, impl, initialize, read, write
from evaluate_ordered_residual import baseline, historical
from evaluate_reference_gate import identity, read_bundle, sources_for
from ordered_residual import ORDER, RESULT as ORDERED, ResidualCodec, encode_member, load_weights
from reference_gate import MODES as SOURCE_ORDER
from reference_residual import FLAG, unpack_member

MAGIC = b'MLABSEP1'
RESULT = ORDERED / 'separate-masks'
STREAMS = ROOT / 'work/masklink-a6/ordered-residual/separate-masks'
SHARED = ORDERED / 'full'


def lock(dataset, source_manifest, cases, standalone):
    _, weights = load_weights(dataset)
    meta = read(weights.with_suffix('.json'))
    if set(meta['train_cases']) & set(cases):
        raise ValueError(f'Training overlaps test cases for {dataset}')
    files = (Path(__file__).name, 'ordered_residual.py', 'reference_residual.py', 'evaluate_ordered_residual.py')
    plan = dict(dataset=dataset, cases=cases, modalities=list(ORDER[dataset]), weights=meta,
                standalone_cases=sorted(set(cases) & standalone), release_sha256=digest(RELEASE),
                baseline_manifest_sha256=digest(source_manifest), code={f: digest(HERE/f) for f in files},
                rule='One mask per volume derived from that volume alone. Same fixed-point model and '
                     'shortest-packet selection as the shared-mask experiment. Standalone volumes have no references.')
    path = RESULT/dataset/'protocol.json'
    write(path, plan, immutable=True)
    return digest(path)


def embed_mask(data, packed):
    reader = impl.Reader(data[len(impl.MAGIC):])
    if not data.startswith(impl.MAGIC) or reader.packet():
        raise ValueError('Expected a volume with external support')
    return impl.MAGIC + impl.PACK(packed) + bytes(reader.b[reader.at:])


def encode_case(dataset, case, expected, standalone, signature):
    weights, asset = load_weights(dataset)
    asset_sha = digest(asset)
    sources = dict(zip(SOURCE_ORDER[dataset], sources_for(dataset, case), strict=True))
    refs, records, parts = {}, [], [MAGIC]
    start = perf_counter()
    for mode, source_identity in zip(ORDER[dataset], expected, strict=True):
        array = sources[mode]
        if any(source_identity[k] != v for k, v in identity(array).items()):
            raise ValueError(f'Source differs for {dataset}/{case}/{mode}')
        mask = impl.domain.proxy(array) != 0
        support = None if standalone else mask
        off, on, residual = encode_member(dataset, mode, array, support, refs, weights, asset_sha)
        if residual is not None:
            refs[mode] = residual
        active = on is not None and len(on) < len(off)
        payload = on if active else off
        mask_bytes = impl.mask_pack(mask)
        if standalone:
            if impl.sha_bytes(payload) != source_identity['independent_sha256']:
                raise ValueError(f'Standalone A6 stream differs for {case}/{mode}')
        else:
            payload = embed_mask(payload, mask_bytes)
        parts.append(impl.PACK(payload))
        records.append(dict(mode=mode, bytes=len(payload), mask_bytes=len(mask_bytes), active=active,
                            sha256=impl.sha_bytes(payload)))
    impl.torch.cuda.synchronize()
    payload = b''.join(parts)
    path = STREAMS/dataset/f'{case}.stream'
    atomic_data(path, payload)
    row = dict(dataset=dataset, case=case, standalone=standalone, path=str(path),
               bytes=len(payload), sha256=impl.sha_bytes(payload), encode_seconds=perf_counter()-start,
               source=expected, volumes=records, protocol_sha256=signature)
    write(RESULT/dataset/f'{case}.encoded.json', row)
    return row


def verify_case(row):
    ds, case = row['dataset'], row['case']
    data = Path(row['path']).read_bytes()
    if not data.startswith(MAGIC) or len(data) != row['bytes'] or impl.sha_bytes(data) != row['sha256']:
        raise ValueError(f'Case stream differs for {ds}/{case}')
    reader = impl.Reader(data[len(MAGIC):])
    codec = ResidualCodec(ds, 'cuda')
    refs = {}
    start = perf_counter()
    for record, expected in zip(row['volumes'], row['source'], strict=True):
        mode = record['mode']
        payload = bytes(reader.packet())
        mask, _, inner = unpack_member(payload)
        header = json.loads(bytes(inner.packet()))
        if (not mask or len(mask) != record['mask_bytes'] or len(payload) != record['bytes']
                or impl.sha_bytes(payload) != record['sha256']
                or bool(header['config'].get(FLAG)) != record['active']):
            raise ValueError(f'Invalid masked volume for {case}/{mode}')
        individual = impl.mask_unpack(mask, header['shape'])
        support = None if row['standalone'] else individual
        _, restored, residual = codec.member(payload, mode, support, refs)
        observed = identity(restored)
        if observed != {k: expected[k] for k in observed} or not np.array_equal(individual, impl.domain.proxy(restored) != 0):
            raise ValueError(f'Independent decode or mask differs for {case}/{mode}')
        record['decoded'] = observed
        if support is not None:
            refs[mode] = residual
    if reader.at != len(reader.b):
        raise ValueError(f'Trailing data for {case}')
    impl.torch.cuda.synchronize()
    row['decode_seconds'] = perf_counter()-start
    write(RESULT/ds/f'{case}.json', row)
    print('verified separate masks', ds, case, row['bytes'], flush=True)
    return row


def summarize(dataset, cases, rows):
    paired = []
    for case, row in rows.items():
        path = SHARED/dataset/f'{case}.json'
        if row['standalone'] or not path.is_file():
            continue
        shared = read(path)
        if shared['source'] != row['source']:
            raise ValueError(f'Unmatched shared-mask evidence for {dataset}/{case}')
        _, _, _, mask = read_bundle(Path(shared['path']))
        paired.append(dict(case=case, separate_bytes=row['bytes'], shared_bytes=shared['bytes'],
                           separate_mask_bytes=sum(v['mask_bytes'] for v in row['volumes']),
                           shared_mask_bytes=len(mask), voxels=sum(v['voxels'] for v in row['source'])))
    totals = {key: sum(r[key] for r in paired) for key in
              ('separate_bytes', 'shared_bytes', 'separate_mask_bytes', 'shared_mask_bytes', 'voxels')}
    if paired:
        totals.update(separate_bpv=8*totals['separate_bytes']/totals['voxels'],
                      shared_bpv=8*totals['shared_bytes']/totals['voxels'],
                      delta_bytes=totals['separate_bytes']-totals['shared_bytes'])
    metrics = dict(dataset=dataset, cases_verified=len(rows), cases_expected=len(cases),
                   volumes_verified=sum(len(r['volumes']) for r in rows.values()),
                   complete=len(rows) == len(cases), paired_cases=len(paired), paired_totals=totals,
                   per_case=paired)
    write(RESULT/dataset/'progress.json', metrics)
    if metrics['complete']:
        write(RESULT/dataset/'summary.json', metrics)


def run(datasets):
    manifests, jobs, cases, standalone = baseline()
    signatures = {ds: lock(ds, manifests[ds], cases[ds], standalone) for ds in datasets}
    rows = {ds: {} for ds in datasets}
    todo = []
    for ds in datasets:
        for index, case in enumerate(cases[ds]):
            folder = RESULT/ds
            proof, cached = folder/f'{case}.json', folder/f'{case}.encoded.json'
            row = read(proof) if proof.exists() else read(cached) if cached.exists() else None
            if row is not None and (row['protocol_sha256'] != signatures[ds] or digest(Path(row['path'])) != row['sha256']):
                raise ValueError(f'Stale separate-mask evidence for {ds}/{case}')
            if proof.exists():
                rows[ds][case] = row
            else:
                todo.append((index, ds, case, row))
        summarize(ds, cases[ds], rows[ds])
    with ProcessPoolExecutor(1, initializer=initialize) as decoder:
        for _, ds, case, row in sorted(todo):
            if row is None:
                expected = historical(ds, case, jobs.get(ds, {}))
                row = encode_case(ds, case, expected, ds == 'ixi' and case in standalone, signatures[ds])
            rows[ds][case] = decoder.submit(verify_case, row).result()
            summarize(ds, cases[ds], rows[ds])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=list(ORDER))
    args = parser.parse_args()
    initialize()
    run(args.datasets)
