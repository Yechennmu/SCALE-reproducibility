"""Paired whole-volume evaluation of A6 with an optional reference gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
from time import perf_counter

import numpy as np

from codec_a6 import HERE, RELEASE, ROOT, atomic_data, digest, impl, initialize, read, write
from evaluate_msd_shared_mask import STREAMS as MSD_SHARED, bundle_path
from evaluate_msd_test266 import OUT as MSD_OUT, load_case, read_proof
from evaluate_pilot import WORK as A6_PILOT
from reference_gate import MODES, MSD, RESULT, Predictor, active_profile, decoder, profile
from run_study import BUNDLE

WORK = ROOT / 'work/masklink-a6/reference-gate'
DEVICE = 'cuda'


def lock():
    prior = read(HERE / 'pilot-manifest.json')
    msd_protocol = MSD_OUT / 'protocol.json'
    msd_shared = MSD_OUT / 'shared-mask' / 'protocol-3.json'
    cases = {ds: prior['cases'][ds] for ds in ('ixi', 'brats')}
    cases[MSD] = read(msd_shared)['cases']
    checkpoints = {ds: read(RESULT / f'{ds}-gate.json') for ds in MODES}
    for ds, checkpoint in checkpoints.items():
        if set(cases[ds]) & set(checkpoint['train_cases']):
            raise ValueError(f'Training and evaluation overlap for {ds}')
        profile(ds, gated=True)
    protocol = dict(cases=cases, modalities={ds: list(modes) for ds, modes in MODES.items()},
                    release_sha256=digest(RELEASE), a6_pilot_sha256=digest(HERE / 'pilot-manifest.json'),
                    msd_independent_sha256=digest(msd_protocol), msd_shared_sha256=digest(msd_shared),
                    checkpoints={ds: item['sha256'] for ds, item in checkpoints.items()},
                    files={name: digest(HERE / name) for name in ('reference_gate.py',
                           'train_reference_gate.py', 'evaluate_reference_gate.py')},
                    design='Existing three-case panels. Two joint streams with one union mask each. '
                           'The first member has no reference. Subsequent members can read all earlier sequences. '
                           'Each reference checkpoint is fitted on 16 original training subjects at seed 42. '
                           'All evaluation bitstreams are measured in physical bytes over original scalar counts.')
    write(RESULT / 'protocol.json', protocol, immutable=True)
    return protocol


def historical(dataset, case):
    if dataset == MSD:
        identity = digest(MSD_OUT / 'protocol.json')
        return [dict(sha256=r['source_sha256'], shape=r['shape'], dtype='<i2', voxels=r['voxels'],
                     bytes=r['bytes']) for mode in MODES[dataset]
                for r in (read_proof(case, mode, identity, audit=True),)]
    rows = []
    for mode in MODES[dataset]:
        path = A6_PILOT / dataset / case / f'{mode}.proof.json'
        row = read(path)
        stream = path.with_name(f'{mode}.stream')
        if (not row['exact'] or row['release_sha256'] != digest(RELEASE)
                or row['decode']['sha256'] != row['job']['sha256']
                or digest(stream) != row['stream_sha256'] or stream.stat().st_size != row['bytes']):
            raise ValueError(f'Invalid prior A6 proof for {case}/{mode}')
        rows.append(dict(sha256=row['job']['sha256'], shape=row['shape'], dtype=row['dtype'],
                         voxels=row['job']['voxels'], bytes=row['bytes'],
                         old_model_bytes=row['job']['original_bytes'], jpegxl_bytes=row['job']['jpegxl_bytes']))
    return rows


def sources_for(dataset, case):
    if dataset == MSD:
        canonical, _ = load_case(case)
        return [np.ascontiguousarray(canonical[..., i].T).view('<i2') for i in range(len(MODES[dataset]))]
    return [np.ascontiguousarray(impl.domain.load_volume(dataset, case, m)) for m in MODES[dataset]]


def identity(array):
    return dict(sha256=impl.sha_bytes(array), dtype=array.dtype.str, shape=list(array.shape), voxels=array.size)


def encode_volume(dataset, mode, source, shared_mask, requested, references):
    preset = active_profile(dataset, shared_mask is not None, requested, references)
    mask = impl.domain.proxy(source) != 0 if shared_mask is None else shared_mask
    net = Predictor(preset['config'], mode, DEVICE, references, mask, preset)
    start = perf_counter()
    stream, ledger, _, _ = impl.encode(source, net, mode)
    impl.torch.cuda.synchronize()
    return stream, dict(bytes=len(stream), sha256=impl.sha_bytes(stream),
                        gate_active=preset['config'].get('reference_gate', False),
                        encode_seconds=perf_counter()-start, ledger=ledger)


def decode_volume(dataset, mode, data, support, requested, references):
    preset = active_profile(dataset, support is not None, requested, references)
    codec = decoder() if preset['config'].get('reference_gate', False) else impl.decode
    return codec(data, DEVICE, references, shared_mask=support, presets={dataset: preset},
                 expected_stream=(dataset, mode))


def read_bundle(path):
    archive = path.read_bytes()
    if not archive.startswith(BUNDLE):
        raise ValueError(f'Invalid case container {path}')
    reader = impl.Reader(archive[len(BUNDLE):])
    shape = tuple(json.loads(bytes(reader.packet())))
    mask_packet = bytes(reader.packet())
    return archive, reader, shape, mask_packet


def encode_case(dataset, case, baseline):
    modes = MODES[dataset]
    sources = sources_for(dataset, case)
    for array, old in zip(sources, baseline, strict=True):
        if any(old[key] != val for key, val in identity(array).items()):
            raise ValueError(f'Source identity differs for {dataset}/{case}')
    projections = [impl.domain.proxy(array) for array in sources]
    support = np.logical_or.reduce([q != 0 for q in projections])
    mask_packet = impl.mask_pack(support)
    header = [BUNDLE, impl.PACK(json.dumps(list(support.shape)).encode()), impl.PACK(mask_packet)]
    directory = WORK / dataset / case
    old_shared = None
    if dataset == MSD:
        old_file = bundle_path(case)
        archive, reader, shape, packet = read_bundle(old_file)
        old_shared = read((MSD_SHARED / case).with_suffix('.json'))
        if (old_shared['protocol_sha256'] != digest(MSD_OUT / 'shared-mask' / 'protocol-3.json')
                or len(archive) != old_shared['bytes'] or impl.sha_bytes(archive) != old_shared['stream_sha256']
                or shape != support.shape or packet != mask_packet):
            raise ValueError(f'Invalid prior shared A6 proof for {case}')
        control = [bytes(reader.packet()) for _ in modes]
        if reader.at != len(reader.b):
            raise ValueError(f'Unexpected packets in previous control for {case}')
        control_meta = [dict(bytes=r['bytes'], gate_active=False, encode_seconds=r['ledger']['codec_seconds'],
                             ledger=r['ledger'], sha256=impl.sha_bytes(payload))
                        for r, payload in zip(old_shared['volumes'], control, strict=True)]
        control_path = old_file
    else:
        control, control_meta = [], []
        for mode, source in zip(modes, sources, strict=True):
            payload, proof = encode_volume(dataset, mode, source, support, False, {})
            control.append(payload)
            control_meta.append(proof)
            print('encoded', dataset, case, mode, 'control', len(payload), flush=True)
        control_path = directory / 'shared.stream'
        atomic_data(control_path, b''.join([*header, *map(impl.PACK, control)]))
    gated, gated_meta = [control[0]], [control_meta[0]]
    references = {modes[0]: projections[0]}
    for mode, source, proxy in zip(modes[1:], sources[1:], projections[1:], strict=True):
        payload, proof = encode_volume(dataset, mode, source, support, True, references)
        gated.append(payload)
        gated_meta.append(proof)
        references[mode] = proxy
        print('encoded', dataset, case, mode, 'reference', len(payload), flush=True)
    gated_path = directory / 'reference.stream'
    atomic_data(gated_path, b''.join([*header, *map(impl.PACK, gated)]))
    configs = [('shared', control_path, control_meta), ('reference', gated_path, gated_meta)]
    result = {tag: dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path),
                        volumes=volumes, mask_bytes=len(mask_packet),
                        encode_seconds=sum(row['encode_seconds'] for row in volumes),
                        encoding_reused=(tag == 'shared' and old_shared is not None))
              for tag, path, volumes in configs}
    return result


def verify_case(dataset, case, baseline, encoded):
    modes = MODES[dataset]
    for tag, bundle in encoded.items():
        archive, reader, shape, packet = read_bundle(Path(bundle['path']))
        if len(archive) != bundle['bytes'] or impl.sha_bytes(archive) != bundle['sha256']:
            raise ValueError(f'Invalid {tag} stream for {case}')
        support = impl.mask_unpack(packet, shape)
        aggregate = np.zeros_like(support)
        references = {}
        start = perf_counter()
        for mode, old, entry in zip(modes, baseline, bundle['volumes'], strict=True):
            payload = bytes(reader.packet())
            header = impl.Reader(payload[len(impl.MAGIC):])
            if (not payload.startswith(impl.MAGIC) or header.packet() or len(payload) != entry['bytes']
                    or impl.sha_bytes(payload) != entry['sha256']):
                raise ValueError(f'Unexpected member or repeated mask in {case}/{mode}')
            requested = tag == 'reference'
            if entry['gate_active'] != (requested and bool(references)):
                raise ValueError(f'Unexpected gate state in {case}/{mode}')
            before = perf_counter()
            array, q = decode_volume(dataset, mode, payload, support, requested, references)
            impl.torch.cuda.synchronize()
            observed = identity(array)
            if any(old[key] != val for key, val in observed.items()):
                raise ValueError(f'Lossless check failed in {tag}/{case}/{mode}')
            entry['decoded'] = dict(**observed, seconds=perf_counter()-before)
            aggregate |= q != 0
            if requested:
                references[mode] = q
        if reader.at != len(reader.b) or not np.array_equal(aggregate, support):
            raise ValueError(f'Mask or packet count differs in {case}/{tag}')
        bundle['decode_seconds'] = perf_counter() - start
    if encoded['shared']['volumes'][0]['sha256'] != encoded['reference']['volumes'][0]['sha256']:
        raise ValueError(f'First member changed with reference request in {case}')
    identity_file = RESULT / 'protocol.json'
    row = dict(dataset=dataset, case=case, protocol_sha256=digest(identity_file), independent=baseline,
               gated_checkpoint=profile(dataset, gated=True)['assets']['reference_gate']['sha256'], **encoded)
    write(RESULT / dataset / f'{case}.json', row)
    voxels = sum(r['voxels'] for r in baseline)
    print('verified', dataset, case, *(round(8*encoded[t]['bytes']/voxels, 6)
                                        for t in ('shared', 'reference')), flush=True)
    return row


def verify_single(dataset):
    mode = MODES[dataset][-1]
    source = np.zeros((4, 32, 32), '<i2')
    source[:, 4:28, 4:28] = np.random.default_rng(42).integers(50, 800, size=(4, 24, 24))
    requested, proof = encode_volume(dataset, mode, source, None, True, {})
    baseline, _ = encode_volume(dataset, mode, source, None, False, {})
    rebuilt, _ = decode_volume(dataset, mode, requested, None, True, {})
    if proof['gate_active'] or requested != baseline or identity(rebuilt) != identity(source):
        raise ValueError(f'Standalone bypass failed for {dataset}/{mode}')
    return dict(mode=mode, standalone_bytes=len(baseline), exact=True, bitstream_identical=True)


def summarize(dataset, rows, single):
    weights = read(RESULT / f'{dataset}-gate.json')
    release = read(RELEASE)
    pre = profile(dataset)
    resources = pre['assets']['calibrator']['bytes'] + sum(x['bytes'] for x in release['libraries'].values())
    volumes = sum(len(r['independent']) for r in rows)
    voxels = sum(v['voxels'] for r in rows for v in r['independent'])
    variants = {tag: sum(r[tag]['bytes'] for r in rows) for tag in ('shared', 'reference')}
    for key in ('bytes', 'old_model_bytes', 'jpegxl_bytes'):
        if key in rows[0]['independent'][0]:
            variants['independent' if key == 'bytes' else key.removesuffix('_bytes')] = sum(
                v[key] for r in rows for v in r['independent'])
    timing = {tag: {key: sum(r[tag][key] for r in rows) for key in ('encode_seconds', 'decode_seconds')}
              for tag in ('shared', 'reference')}
    summary = dict(dataset=dataset, subjects=len(rows), volumes=volumes, voxels=voxels,
                   exact_decodes_per_variant=volumes, bytes=variants, bpv={k: 8*v/voxels for k,v in variants.items()},
                   archive_bpv={k: 8*(variants[k]+resources+(weights['bytes'] if k == 'reference' else 0))/voxels
                                for k in ('independent','shared','reference')},
                   gate_bytes_delta=variants['reference']-variants['shared'],
                   gate_percent_delta=100*(variants['reference']/variants['shared']-1.),
                   cases_improved=sum(r['reference']['bytes']<r['shared']['bytes'] for r in rows),
                   gate_parameters=weights['parameters'], gate_weight_bytes=weights['bytes'], base_resources=resources,
                   timings=timing, standalone_check=single, cases=[r['case'] for r in rows])
    write(RESULT / dataset / 'summary.json', summary)
    print('summary', json.dumps(summary), flush=True)


def run(datasets, encoders, decoders):
    protocol = lock()
    jobs = [(ds, protocol['cases'][ds][i]) for i in range(3) for ds in datasets]
    rows = {ds: [] for ds in datasets}
    with (ProcessPoolExecutor(encoders, initializer=initialize) as encoder,
          ProcessPoolExecutor(decoders, initializer=initialize) as verifier):
        singles = {ds: verifier.submit(verify_single, ds) for ds in datasets}
        encodes, verifies = {}, {}
        for ds, case in jobs:
            baseline = historical(ds, case)
            proof = RESULT / ds / f'{case}.json'
            if proof.exists():
                row = read(proof)
                if (row['protocol_sha256'] != digest(RESULT / 'protocol.json') or row['independent'] != baseline
                        or row['gated_checkpoint'] != profile(ds, gated=True)['assets']['reference_gate']['sha256']
                        or any(digest(Path(row[tag]['path'])) != row[tag]['sha256'] for tag in ('shared', 'reference'))):
                    raise ValueError(f'Stale cached proof for {ds}/{case}')
                rows[ds].append(row)
                continue
            encodes[encoder.submit(encode_case, ds, case, baseline)] = ds, case, baseline
        for future in as_completed(encodes):
            ds, case, baseline = encodes[future]
            verifies[verifier.submit(verify_case, ds, case, baseline, future.result())] = ds
        for future in as_completed(verifies):
            ds = verifies[future]
            rows[ds].append(future.result())
            if len(rows[ds]) == len(protocol['cases'][ds]):
                summarize(ds, rows[ds], singles[ds].result())
        for ds in datasets:
            if not (RESULT / ds / 'summary.json').exists():
                summarize(ds, rows[ds], singles[ds].result())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=list(MODES))
    parser.add_argument('--encoders', type=int, default=2)
    parser.add_argument('--decoders', type=int, default=1)
    args = parser.parse_args()
    run(args.datasets, args.encoders, args.decoders)
