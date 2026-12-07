"""Measure removal of the detail-only rounding table on the original CUDA device."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np

from codec_a6 import HERE, atomic_data, digest, impl, initialize, read, write
from evaluate_reference_detail import DATASETS, WORK, identity, read_bundle
from reference_detail import Predictor, QUANT, RESULT as GUARDED, profile
from reference_gate import MODES
from run_study import BUNDLE

RESULT = GUARDED / 'recomputed'


def frame_inputs(net, volume, z, level, stage, pos, zero, finished, guard):
    if not net.cfg.get('reference_detail'):
        return impl.frame_inputs(net, volume, z, level, stage, pos, zero, finished, guard)
    cal = net.calibrator.calibrator
    cal.plane, cal.positions = z, pos
    inputs = list(impl.frame_inputs(net, volume, z, level, stage, pos, zero, finished, guard))
    values = cal.values.cpu().numpy().astype('f8') / QUANT
    detail, _ = impl.vc.block_round(values, .004, None)
    inputs[2] = np.column_stack((inputs[2], detail * QUANT))
    return tuple(inputs)


@lru_cache(maxsize=1)
def decoder():
    spec = spec_from_file_location('ablation_codec_reference_recomputed', Path(impl.__file__))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.Predictor = Predictor
    module.frame_inputs = frame_inputs
    return module.decode


def repack(data):
    if not data.startswith(impl.MAGIC):
        raise ValueError('Unexpected volume member')
    outer = impl.Reader(data[len(impl.MAGIC):])
    mask, extra = outer.packet(), outer.packet()
    if mask:
        raise ValueError('Unexpected repeated support')
    reader = impl.Reader(impl.unwrap_brotli(outer.b[outer.at:]))
    header = json.loads(bytes(reader.packet()))
    cfg = header['config']
    if cfg.get('reference_detail') is not True:
        raise ValueError('Expected guarded reference member')
    cfg['reference_detail'] = 'recomputed'
    header_bytes = json.dumps(header, separators=(',', ':'), sort_keys=True).encode()
    packets = [impl.PACK(header_bytes), impl.PACK(reader.packet())]
    packets.extend(impl.PACK(reader.packet()) for _ in range(header['shape'][0]))
    while reader.at < len(reader.b):
        guard = impl.Reader(reader.packet())
        base_rounding, detail_rounding = guard.packet(), guard.packet()
        if guard.at != len(guard.b) or not detail_rounding:
            raise ValueError('Unexpected detail-table packet')
        packets.extend((impl.PACK(base_rounding), impl.PACK(reader.packet())))
    payload = impl.vc.imagecodecs.brotli_encode(b''.join(packets), level=11)
    return impl.MAGIC + impl.PACK(mask) + impl.PACK(extra) + payload


def pack_case(dataset, case):
    source = GUARDED / dataset / f'{case}.json'
    proof = read(source)
    source_stream = Path(proof['path'])
    archive, reader, _, _ = read_bundle(source_stream)
    if impl.sha_bytes(archive) != proof['sha256'] or proof['protocol_sha256'] != digest(GUARDED / 'protocol.json'):
        raise ValueError(f'Prior guarded stream differs for {case}')
    parts = [archive[:len(BUNDLE)+reader.at]]
    members = []
    for idx, previous in enumerate(proof['volumes']):
        data = bytes(reader.packet())
        if impl.sha_bytes(data) != previous['sha256']:
            raise ValueError(f'Prior guarded member differs for {case}')
        stream = repack(data) if idx else data
        parts.append(impl.PACK(stream))
        members.append(dict(mode=previous['mode'], bytes=len(stream), sha256=impl.sha_bytes(stream)))
    if reader.at != len(reader.b):
        raise ValueError(f'Unexpected case tail for {case}')
    path = WORK / dataset / case / 'recomputed.stream'
    atomic_data(path, b''.join(parts))
    return dict(dataset=dataset, case=case, path=str(path), sha256=digest(path),
                bytes=path.stat().st_size, members=members, source=proof['source'],
                mask_bytes=proof['mask_bytes'], baseline=proof['baseline'], guarded_bytes=proof['bytes'],
                guarded_proof_sha256=digest(source))


def verify(row):
    dataset, case = row['dataset'], row['case']
    archive, reader, shape, mask = read_bundle(Path(row['path']))
    if impl.sha_bytes(archive) != row['sha256'] or len(mask) != row['mask_bytes']:
        raise ValueError(f'Invalid recomputed case stream {case}')
    support = impl.mask_unpack(mask, shape)
    recovered = np.zeros_like(support)
    gated = deepcopy(profile(dataset, active=True))
    gated['config']['reference_detail'] = 'recomputed'
    references = {}
    for mode, expected, member in zip(MODES[dataset], row['source'], row['members'], strict=True):
        data = bytes(reader.packet())
        if impl.sha_bytes(data) != member['sha256']:
            raise ValueError(f'Invalid packet for {case}/{mode}')
        preset = gated if references else profile(dataset)
        array, q = decoder()(data, 'cuda', references, shared_mask=support, presets={dataset: preset},
                             expected_stream=(dataset, mode))
        observed = identity(array)
        if any(expected[key] != val for key, val in observed.items()):
            raise ValueError(f'Lossless check failed for {case}/{mode}')
        member['decoded'] = observed
        references[mode] = q
        recovered |= q != 0
    if reader.at != len(reader.b) or not np.array_equal(support, recovered):
        raise ValueError(f'Recovered case mask differs for {case}')
    row['protocol_sha256'] = digest(RESULT / 'protocol.json')
    write(RESULT / dataset / f'{case}.json', row)
    print('verified recomputed', dataset, case, 'delta to off', row['bytes']-row['baseline']['shared']['bytes'], flush=True)
    return row


def run():
    cases = read(GUARDED / 'protocol.json')['cases']
    protocol = dict(cases=cases, parent=digest(GUARDED / 'protocol.json'), script=digest(Path(__file__)),
                    device=impl.torch.cuda.get_device_name(), rounding='Recompute only detail shifts on the '
                    'same CUDA device. A6 rounding information remains in every active member.')
    write(RESULT / 'protocol.json', protocol, immutable=True)
    rows = {ds: [] for ds in DATASETS}
    with (ProcessPoolExecutor(2) as packing, ProcessPoolExecutor(1, initializer=initialize) as decoding):
        encodings = []
        for ds in DATASETS:
            for case in cases[ds]:
                encodings.append(packing.submit(pack_case, ds, case))
        decodes = [decoding.submit(verify, task.result()) for task in encodings]
        for task in decodes:
            row = task.result()
            rows[row['dataset']].append(row)
    for ds in DATASETS:
        previous = read(GUARDED / ds / 'summary.json')
        total = sum(row['bytes'] for row in rows[ds])
        delta = total-previous['bytes']['shared']
        summary = dict(dataset=ds, cases=cases[ds], bytes={**previous['bytes'], 'recomputed': total},
                       bpv={**previous['bpv'], 'recomputed': 8*total/previous['voxels']},
                       delta_to_shared=delta, percent_to_shared=100*delta/previous['bytes']['shared'],
                       delta_to_guarded=total-previous['bytes']['detail'],
                       archive_delta_to_shared=delta+previous['weights_added_bytes'],
                       case_deltas={row['case']: row['bytes']-row['baseline']['shared']['bytes'] for row in rows[ds]},
                       exact_volumes=sum(len(row['members']) for row in rows[ds]),
                       weights_added_bytes=previous['weights_added_bytes'], device=protocol['device'])
        write(RESULT / ds / 'summary.json', summary)
        print('summary recomputed', summary, flush=True)


if __name__ == '__main__':
    run()
