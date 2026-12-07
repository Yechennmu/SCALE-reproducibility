"""Resume the final fixed-point residual benchmark on frozen test subjects."""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from codec_a6 import HERE, RELEASE, ROOT, atomic_data, digest, impl, initialize, read, write
from evaluate_msd_test266 import OUT as MSD_OUT, read_proof
from evaluate_pilot import proof_path
from evaluate_reference_gate import identity, read_bundle, sources_for
from ordered_residual import MSD, ORDER, RESULT, ResidualCodec, encode_member, load_weights
from reference_gate import MODES as SOURCE_ORDER, RESULT as PILOT, profile
from reference_residual import FLAG, unpack_member
from run_study import BUNDLE

STREAMS = ROOT / 'work/masklink-a6/ordered-residual'


def baseline():
    paths = {'brats': HERE/'full-manifest.json', 'ixi': HERE/'ixi-full-manifest.json',
             MSD: MSD_OUT/'protocol.json'}
    manifests = {ds: read(path) for ds, path in paths.items()}
    jobs = {}
    cases = {MSD: manifests[MSD]['cases'], 'brats': manifests['brats']['cases']['brats'],
             'ixi': manifests['ixi']['paired_cases'] + manifests['ixi']['standalone_cases']}
    release = digest(RELEASE)
    for ds in ('brats', 'ixi'):
        manifest = manifests[ds]
        if manifest['release_sha256'] != release:
            raise ValueError(f'A6 release changed for {ds}')
        jobs[ds] = {(j['case'], j['modality']): j for j in manifest['volumes'] if j['dataset'] == ds}
    if (len(cases[MSD]), len(cases['brats']), len(cases['ixi']), len(jobs['brats']), len(jobs['ixi'])) != (266,125,117,500,234):
        raise ValueError('Unexpected frozen coverage')
    standalone = set(manifests['ixi']['standalone_cases'])
    return paths, jobs, cases, standalone


def lock(dataset, scope):
    paths, _, cases, _ = baseline()
    requested = cases[dataset] if scope == 'full' else read(PILOT/'protocol.json')['cases'][dataset]
    if len(set(requested)) != len(requested) or not set(requested) <= set(cases[dataset]):
        raise ValueError(f'Test subjects differ for {dataset}')
    _, weights = load_weights(dataset)
    meta = read(weights.with_suffix('.json'))
    if set(meta['train_cases']) & set(requested):
        raise ValueError(f'Training overlaps the test cohort for {dataset}')
    files = ('ordered_residual.py', 'reference_residual.py', Path(__file__).name)
    plan = dict(dataset=dataset, scope=scope, cases=requested, modalities=list(ORDER[dataset]),
                baseline_manifest_sha256=digest(paths[dataset]), release_sha256=digest(RELEASE),
                weights=meta, code={name:digest(HERE/name) for name in files},
                rule='One union mask per paired case. Select the shorter entire volume packet. '
                     'Ties and single sequences use A6. All units are full volumes.')
    path = RESULT/scope/dataset/'protocol.json'
    write(path, plan, immutable=True)
    return plan, digest(path)


def historical(dataset, case, jobs):
    if dataset == MSD:
        signature = digest(MSD_OUT/'protocol.json')
        rows = [read_proof(case, mode, signature, audit=True) for mode in ORDER[dataset]]
        return [dict(sha256=r['source_sha256'], shape=r['shape'], dtype='<i2', voxels=r['voxels'],
                     independent_bytes=r['bytes']) for r in rows]
    rows = []
    for mode in ORDER[dataset]:
        job = jobs[(case, mode)]
        path = proof_path(job)
        proof = read(path)
        if (not proof['exact'] or proof['decode']['sha256'] != job['sha256']
                or proof['release_sha256'] != digest(RELEASE)
                or digest(path.with_name(mode+'.stream')) != proof['stream_sha256']):
            raise ValueError(f'Historical A6 evidence differs for {case}/{mode}')
        rows.append(dict(sha256=job['sha256'], shape=proof['shape'], dtype=proof['dtype'], voxels=job['voxels'],
                         independent_bytes=proof['bytes'], independent_sha256=proof['stream_sha256'],
                         original_bytes=job['original_bytes'],
                         jpegxl_bytes=job['jpegxl_bytes']))
    return rows


def encode_case(dataset, case, expected, standalone, scope, protocol_sha):
    weights, asset = load_weights(dataset)
    asset_sha = digest(asset)
    by_mode = dict(zip(SOURCE_ORDER[dataset], sources_for(dataset, case), strict=True))
    sources = [by_mode[mode] for mode in ORDER[dataset]]
    for array, before in zip(sources, expected, strict=True):
        if any(before[k] != val for k, val in identity(array).items()):
            raise ValueError(f'Source shape, dtype or bytes differ for {dataset}/{case}')
    start = perf_counter()
    parts, refs, records = [], {}, []
    support = None if standalone else np.logical_or.reduce([impl.domain.proxy(s) != 0 for s in sources])
    header = b''
    if support is not None:
        packet = impl.mask_pack(support)
        header = BUNDLE + impl.PACK(json.dumps(list(support.shape)).encode()) + impl.PACK(packet)
    for mode, source, before in zip(ORDER[dataset], sources, expected, strict=True):
        off, on, residual = encode_member(dataset, mode, source, support, refs, weights, asset_sha)
        if residual is not None:
            refs[mode] = residual
        active = on is not None and len(on) < len(off)
        data = on if active else off
        if standalone and impl.sha_bytes(data) != before['independent_sha256']:
            raise ValueError(f'Standalone A6 packet differs for {case}/{mode}')
        parts.append(impl.PACK(data))
        records.append(dict(mode=mode, off_bytes=len(off), on_bytes=None if on is None else len(on),
                            bytes=len(data), sha256=impl.sha_bytes(data), active=active))
        print('encoded', dataset, case, mode, 'delta', len(data)-len(off), flush=True)
    path = STREAMS/dataset/f'{case}.stream'
    payload = b''.join([header, *parts])
    atomic_data(path, payload)
    row = dict(dataset=dataset, case=case, standalone=standalone, path=str(path), bytes=len(payload),
               off_bytes=len(header)+sum(r['off_bytes']+4 for r in records), sha256=impl.sha_bytes(payload),
               source=expected, volumes=records, encode_seconds=perf_counter()-start, protocol_sha256=protocol_sha)
    write(RESULT/scope/dataset/f'{case}.encoded.json', row)
    return row


def verify(row, scope):
    dataset, case = row['dataset'], row['case']
    path = Path(row['path'])
    if row['standalone']:
        archive = path.read_bytes()
        reader = impl.Reader(archive)
        support = recovered = None
    else:
        archive, reader, shape, mask = read_bundle(path)
        support = impl.mask_unpack(mask, shape)
        recovered = np.zeros_like(support)
    if len(archive) != row['bytes'] or impl.sha_bytes(archive) != row['sha256']:
        raise ValueError(f'Case container differs for {dataset}/{case}')
    start = perf_counter()
    codec = ResidualCodec(dataset, 'cuda')
    references = {}
    for record, expected in zip(row['volumes'], row['source'], strict=True):
        data = bytes(reader.packet())
        if len(data) != record['bytes'] or impl.sha_bytes(data) != record['sha256']:
            raise ValueError(f'Volume payload differs for {case}/{record["mode"]}')
        mask, _, inner = unpack_member(data)
        config = json.loads(bytes(inner.packet()))['config']
        if (bool(config.get(FLAG)) != record['active'] or support is not None and mask):
            raise ValueError(f'Unexpected gate state or repeated mask for {case}/{record["mode"]}')
        _, array, residual = codec.member(data, record['mode'], support, references)
        observed = identity(array)
        if any(expected[k] != val for k, val in observed.items()):
            raise ValueError(f'Independent decode differs for {case}/{record["mode"]}')
        record['decoded'] = observed
        if support is not None:
            references[record['mode']] = residual
            recovered |= impl.domain.proxy(array) != 0
    if reader.at != len(reader.b) or support is not None and not np.array_equal(support, recovered):
        raise ValueError(f'Extra packets or mismatched support for {case}')
    row['decode_seconds'] = perf_counter()-start
    write(RESULT/scope/dataset/f'{case}.json', row)
    print('verified', dataset, case, 'delta', row['bytes']-row['off_bytes'], flush=True)
    return row


def summarize(plan, proof, root):
    ds = plan['dataset']
    rows = [proof[case] for case in plan['cases'] if case in proof]
    stored = sum(r['bytes'] for r in rows)
    off = sum(r['off_bytes'] for r in rows)
    voxels = sum(s['voxels'] for r in rows for s in r['source'])
    metrics = dict(dataset=ds, scope=plan['scope'], complete=len(rows)==len(plan['cases']),
                   cases_verified=len(rows), cases_expected=len(plan['cases']),
                   volumes_verified=sum(len(r['volumes']) for r in rows), voxels=voxels,
                   active_volumes=sum(v['active'] for r in rows for v in r['volumes']),
                   encode_seconds=sum(r['encode_seconds'] for r in rows),
                   decode_seconds=sum(r['decode_seconds'] for r in rows))
    if rows:
        sizes = dict(final=stored, shared_a6=off)
        for key in ('independent_bytes','original_bytes','jpegxl_bytes'):
            if key in rows[0]['source'][0]:
                sizes[key.removesuffix('_bytes')] = sum(s[key] for r in rows for s in r['source'])
        preset = profile(ds)
        resources = preset['assets']['calibrator']['bytes'] + sum(a['bytes'] for a in read(RELEASE)['libraries'].values())
        weights = plan['weights']['bytes']
        metrics.update(bytes=sizes, bpv={k:8*n/voxels for k,n in sizes.items()},
                       delta_to_shared=stored-off, archive_delta_to_shared=stored-off+weights,
                       shared_resource_bytes=resources, incremental_weight_bytes=weights,
                       final_archive_bpv=8*(stored+resources+weights)/voxels,
                       per_case=[dict(case=r['case'], bytes=r['bytes'], off_bytes=r['off_bytes'],
                                      voxels=sum(v['voxels'] for v in r['source'])) for r in rows])
        if ds == 'ixi':
            pivot = {}
            for label, standalone in (('paired', False), ('standalone', True)):
                group = [r for r in rows if r['standalone'] == standalone]
                if group:
                    count = sum(v['voxels'] for r in group for v in r['source'])
                    final = sum(r['bytes'] for r in group)
                    pivot[label] = dict(cases=len(group), voxels=count, bytes=final, bpv=8*final/count)
            metrics['groups'] = pivot
    write(root/'progress.json', metrics)
    if metrics['complete']:
        write(root/'summary.json', metrics)
        print('completed', ds, metrics['cases_verified'], metrics['volumes_verified'], metrics.get('bpv'), flush=True)


def run(datasets, scope, encoders, decoders):
    _, historical_jobs, _, standalone = baseline()
    plans = {ds: lock(ds, scope) for ds in datasets}
    roots = {ds: RESULT/scope/ds for ds in datasets}
    verified = defaultdict(dict)
    outstanding = []
    for ds in datasets:
        plan, signature = plans[ds]
        for case in plan['cases']:
            target = roots[ds]/f'{case}.json'
            encoded = roots[ds]/f'{case}.encoded.json'
            if target.exists() or encoded.exists():
                row = read(target if target.exists() else encoded)
                stream = Path(row['path'])
                if row['protocol_sha256'] != signature or digest(stream) != row['sha256']:
                    raise ValueError(f'Cached evidence differs for {ds}/{case}')
                if target.exists():
                    verified[ds][case] = row
                    continue
            else:
                row = None
            outstanding.append((ds, case, row))
        summarize(plan, verified[ds], roots[ds])
    order = {ds: {case:i for i,case in enumerate(plans[ds][0]['cases'])} for ds in datasets}
    outstanding.sort(key=lambda item: (order[item[0]][item[1]], datasets.index(item[0])))
    todo = iter(outstanding)
    with (ProcessPoolExecutor(encoders, initializer=initialize) as enc,
          ProcessPoolExecutor(decoders, initializer=initialize) as dec):
        pending = {}

        def submit():
            job = next(todo, None)
            if job is None:
                return
            ds, case, encoded = job
            if encoded is None:
                previous = historical(ds, case, historical_jobs.get(ds, {}))
                f = enc.submit(encode_case, ds, case, previous, ds=='ixi' and case in standalone,
                               scope, plans[ds][1])
                pending[f] = False
            else:
                pending[dec.submit(verify, encoded, scope)] = True

        for _ in range(encoders+decoders):
            submit()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                decoding = pending.pop(f)
                row = f.result()
                if decoding:
                    ds = row['dataset']
                    verified[ds][row['case']] = row
                    summarize(plans[ds][0], verified[ds], roots[ds])
                    submit()
                else:
                    pending[dec.submit(verify, row, scope)] = True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=list(ORDER))
    parser.add_argument('--scope', choices=('pilot','full'), required=True)
    parser.add_argument('--encoders', type=int, default=2)
    parser.add_argument('--decoders', type=int, default=1)
    options = parser.parse_args()
    run(options.datasets, options.scope, options.encoders, options.decoders)
