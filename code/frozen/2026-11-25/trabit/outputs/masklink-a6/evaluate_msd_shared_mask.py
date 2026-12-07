"""Compare A6 standalone coding and case-level union-mask coding on MSD."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from codec_a6 import atomic_data, digest, impl, initialize, read, write
from evaluate_msd_test266 import DATASET, MODES, OUT, SHAPE, WORK, load_case, model, read_proof
from run_study import BUNDLE

RESULT = OUT / 'shared-mask'
STREAMS = WORK.with_name('msd-test266-shared-mask')


@lru_cache(maxsize=1)
def shared_model():
    preset = deepcopy(model())
    preset['config']['support'] = 'shared'
    return preset


def bundle_path(case):
    return STREAMS / (case + '.stream')


def encode_case(case, independent):
    canonical, _ = load_case(case)
    targets = [np.ascontiguousarray(canonical[..., i].T) for i in range(len(MODES))]
    for target, proof in zip(targets, independent, strict=True):
        if (impl.sha_bytes(target) != proof['source_sha256'] or list(target.shape) != proof['shape']
                or target.size != proof['voxels']):
            raise ValueError(f'Source differs from independent encoding for {case}/{proof["modality"]}')
    start = perf_counter()
    support = np.any(canonical != 0, axis=-1).T.copy(order='C')
    mask = impl.mask_pack(support)
    shape = json.dumps(list(support.shape)).encode()
    packets = [BUNDLE, impl.PACK(shape), impl.PACK(mask)]
    encoded_volumes = []
    preset = shared_model()
    for mode, target in zip(MODES, targets, strict=True):
        net = impl.Predictor(preset['config'], mode, 'cuda', {}, support, preset=preset)
        stream, ledger, _, _ = impl.encode(target.view('<i2'), net, mode)
        if ledger['mask_bytes'] != 0:
            raise ValueError(f'Unexpected volume mask in {case}/{mode}')
        packets.append(impl.PACK(stream))
        encoded_volumes.append(dict(modality=mode, bytes=len(stream), ledger=ledger))
        print('encoded', case, mode, len(stream), flush=True)
    impl.torch.cuda.synchronize()
    elapsed = perf_counter() - start
    data = b''.join(packets)
    atomic_data(bundle_path(case), data)
    return dict(bytes=len(data), stream_sha256=impl.sha_bytes(data), mask_bytes=len(mask),
                union_voxels=int(np.count_nonzero(support)), volumes=encoded_volumes,
                encode_seconds=elapsed)


def verify_case(case, independent, encoded, protocol_sha):
    data = bundle_path(case).read_bytes()
    if (not data.startswith(BUNDLE) or len(data) != encoded['bytes']
            or impl.sha_bytes(data) != encoded['stream_sha256']):
        raise ValueError(f'Invalid shared-mask container for {case}')
    start = perf_counter()
    reader = impl.Reader(data[len(BUNDLE):])
    shape = json.loads(bytes(reader.packet()))
    if list(SHAPE[:3][::-1]) != shape:
        raise ValueError(f'Unexpected shape in {case}')
    mask = reader.packet()
    if len(mask) != encoded['mask_bytes']:
        raise ValueError(f'Unexpected mask cost in {case}')
    support = impl.mask_unpack(mask, shape)
    recovered_union = np.zeros(shape, dtype=bool)
    preset = {DATASET: shared_model()}
    for mode, proof, member in zip(MODES, independent, encoded['volumes'], strict=True):
        stream = bytes(reader.packet())
        if len(stream) != member['bytes'] or not stream.startswith(impl.MAGIC):
            raise ValueError(f'Invalid volume packet for {case}/{mode}')
        header = impl.Reader(stream[len(impl.MAGIC):])
        if len(header.packet()):
            raise ValueError(f'Repeated mask in {case}/{mode}')
        target, _ = impl.decode(stream, 'cuda', {}, shared_mask=support, presets=preset,
                                expected_stream=(DATASET, mode))
        if (target.dtype.str != '<i2' or list(target.shape) != shape
                or impl.sha_bytes(target.view('<u2')) != proof['source_sha256']):
            raise ValueError(f'Lossless check failed for {case}/{mode}')
        recovered_union |= target != 0
    if reader.at != len(reader.b) or not np.array_equal(recovered_union, support):
        raise ValueError(f'Unexpected support or trailing data in {case}')
    impl.torch.cuda.synchronize()
    row = dict(case=case, protocol_sha256=protocol_sha, exact_volumes=len(MODES),
               decode_seconds=perf_counter() - start, **encoded)
    write(bundle_path(case).with_suffix('.json'), row)
    print('verified', case, len(data), flush=True)
    return row


def compare(case, independent, encoded):
    before = sum(row['bytes'] for row in independent)
    before_mask = sum(row['ledger']['mask_bytes'] for row in independent)
    mask_delta = before_mask - encoded['mask_bytes']
    savings = before - encoded['bytes']
    voxels = sum(row['voxels'] for row in independent)
    return dict(case=case, voxels=voxels, exact_volumes=encoded['exact_volumes'],
                independent_bytes=before, shared_mask_bytes=encoded['bytes'],
                saved_bytes=savings, saved_percent=100*savings/before,
                mask_bytes_independent=before_mask, mask_bytes_shared=encoded['mask_bytes'],
                mask_bytes_saved=mask_delta, other_bytes_change=mask_delta-savings,
                separate_bpv=8*before/voxels, shared_bpv=8*encoded['bytes']/voxels)


def evaluate(count, workers):
    independent_path = OUT / 'protocol.json'
    independent_protocol = read(independent_path)
    independent_sha = digest(independent_path)
    cases = independent_protocol['cases'][:count]
    baseline = {case: [read_proof(case, mode, independent_sha, audit=True) for mode in MODES]
                for case in cases}
    config = independent_protocol['config']
    shared_preset = shared_model()
    if (shared_preset['config'] != {**config, 'support': 'shared'}
            or shared_preset['settings'] != independent_protocol['settings']):
        raise ValueError('Independent and union-mask configurations differ beyond support')
    resources = independent_protocol['calibrator']['bytes'] + sum(
        lib['bytes'] for lib in independent_protocol['libraries'].values())
    protocol_path = RESULT / f'protocol-{count}.json'
    write(protocol_path, dict(cases=cases, modalities=list(MODES),
                              rule=f'First {count} official test cases in manifest order',
                              independent_protocol_sha256=independent_sha,
                              script_sha256=digest(Path(__file__)), config=shared_preset['config'],
                              shared_resource_bytes=resources), immutable=True)
    identity = digest(protocol_path)
    results = {}
    with (ProcessPoolExecutor(workers, initializer=initialize) as encoder,
          ProcessPoolExecutor(1, initializer=initialize) as decoder):
        encodings = {case: encoder.submit(encode_case, case, baseline[case]) for case in cases}
        decodings = {}
        for case, future in encodings.items():
            decodings[case] = decoder.submit(verify_case, case, baseline[case], future.result(), identity)
        for case, future in decodings.items():
            row = future.result()
            results[case] = compare(case, baseline[case], row)
    rows = list(results.values())
    voxels = sum(row['voxels'] for row in rows)
    before = sum(row['independent_bytes'] for row in rows)
    after = sum(row['shared_mask_bytes'] for row in rows)
    summary = dict(protocol_sha256=identity, cases=len(rows), exact_volumes=sum(r['exact_volumes'] for r in rows),
                   voxels=voxels, independent_bytes=before, shared_mask_bytes=after,
                   saved_bytes=before-after, saved_percent=100*(before-after)/before,
                   independent_bpv=8*before/voxels, shared_mask_bpv=8*after/voxels,
                   independent_archive_bpv=8*(before+resources)/voxels,
                   shared_mask_archive_bpv=8*(after+resources)/voxels,
                   mask_bytes_saved=sum(r['mask_bytes_saved'] for r in rows),
                   other_bytes_change=sum(r['other_bytes_change'] for r in rows), per_case=rows)
    write(RESULT / f'summary-{count}.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=int, default=3)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.cases <= 266 or args.workers < 1:
        parser.error('Expected 1–266 cases and a positive worker count')
    evaluate(args.cases, args.workers)
