"""Evaluate a native-int16 transfer of MRNet's causal reconstruction order."""
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from struct import Struct
from time import perf_counter

from codec_a6 import HERE, ROOT, atomic_data, digest, impl, read, write

OUT = HERE / 'raster-anchor-native'
STATE = ROOT / 'work/masklink-a6/raster-anchor-native'
RANGE = HERE.parent / 'trabit-masklink-tuning/range.dll'
HEADER = Struct('<8sBB3H')
MAGIC = b'MLNI1601'
BASE = 2
WEIGHTS = (BASE, 0, 1, 3)
MODES = (*WEIGHTS, 'dense', 'jpegxl')
STAGES = ((slice(None, None, 2), slice(None, None, 2)),
          (slice(1, None, 2), slice(None, None, 2)),
          (slice(None), slice(1, None, 2)),
          (slice(None), slice(None)))
np = impl.np
pilot = impl.vc.pilot


@lru_cache(maxsize=1)
def core():
    dll = ct.CDLL(str(OUT / 'raster-anchor-native.dll'))
    dll.process_stage.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 6 + [ct.c_void_p, ct.c_int]
    dll.process_stage.restype = ct.c_int
    return dll.process_stage


def stage_run(volume, mask, stage, weight, values, decode):
    status = core()(volume.ctypes.data, mask.ctypes.data, *volume.shape, stage, weight,
                    decode, values.ctypes.data, len(values))
    if status:
        raise ValueError(f'Invalid residual count at stage {stage}: {status}')


def encode(volume, mode):
    if volume.dtype.str != '<i2' or volume.ndim != 3 or not all(0 < n <= 65535 for n in volume.shape):
        raise ValueError('Expected a native int16 volume')
    mask = np.ascontiguousarray(volume != 0, dtype='u1')
    packed_mask = impl.mask_pack(mask)
    dense = mode == 'dense'
    weight = BASE if dense else mode
    output = [HEADER.pack(MAGIC, dense, weight, *volume.shape), impl.PACK(packed_mask)]
    state = impl.vc.AdaptiveRange(impl.SETTINGS['entropy'])
    try:
        for stage in (3,) if dense else (0, 1, 2):
            rr, cc = STAGES[stage]
            n = int(np.count_nonzero(mask[:, rr, cc]))
            values = np.empty(n, 'i4')
            stage_run(volume, mask, stage, weight, values, False)
            scale = int(np.clip(np.log2(1 + np.abs(values).sum(dtype='i8') / max(1, n)), 0, 10))
            if n:
                data = state.frame(values, np.zeros(n, 'i4'), np.full(n, scale, 'u1'), np.zeros(n, 'u1'))
            else:
                data = b''
            output.append(impl.PACK(bytes((scale,)) + data))
    finally:
        state.close()
    return b''.join(output)


def decode(data):
    magic, dense, weight, depth, height, width = HEADER.unpack_from(data)
    if magic != MAGIC or dense > 1 or weight not in WEIGHTS or not (depth and height and width):
        raise ValueError('Invalid int16 raster header')
    reader = impl.Reader(data[HEADER.size:])
    shape = (depth, height, width)
    mask = np.ascontiguousarray(impl.mask_unpack(bytes(reader.packet()), shape), dtype='u1')
    volume = np.zeros(shape, '<i2')
    state = impl.vc.AdaptiveRange(impl.SETTINGS['entropy'])
    try:
        for stage in (3,) if dense else (0, 1, 2):
            rr, cc = STAGES[stage]
            n = int(np.count_nonzero(mask[:, rr, cc]))
            packet = reader.packet()
            if not packet or packet[0] > 10 or (n == 0) != (len(packet) == 1):
                raise ValueError(f'Invalid native residual packet at stage {stage}')
            if n:
                values = state.frame(np.empty(n, 'i4'), np.zeros(n, 'i4'),
                                     np.full(n, packet[0], 'u1'), np.zeros(n, 'u1'), packet[1:])
                stage_run(volume, mask, stage, weight, values, True)
    finally:
        state.close()
    if reader.at != len(reader.b):
        raise ValueError('Trailing native raster bytes')
    return volume


def load(job):
    case, dataset, mode = (job[key] for key in ('case', 'dataset', 'mode'))
    if dataset == 'trabit':
        volume = np.load(impl.CACHE / f'{case:08d}.npy', allow_pickle=False, mmap_mode='r')
    else:
        volume = impl.domain.load_volume(dataset, case, mode)
    start = job['start']
    return np.ascontiguousarray(volume[start:start + job['shape'][0]])


def proof(job, mode, path, expected_stream, encode_seconds):
    data = path.read_bytes()
    if impl.sha_bytes(data) != expected_stream:
        raise ValueError(f'Stream changed: {path}')
    started = perf_counter()
    volume = pilot.jpegxl_decode(data) if mode == 'jpegxl' else decode(data)
    decode_seconds = perf_counter() - started
    if (list(volume.shape) != job['shape'] or volume.dtype.str != job['dtype']
            or impl.sha_bytes(volume) != job['source_sha256']):
        raise ValueError(f'Lossless reconstruction failed: {path}')
    row = dict(job=job, mode=mode, bytes=len(data), stream_sha256=expected_stream, exact=True,
               encode_seconds=encode_seconds, decode_seconds=decode_seconds)
    write(path.with_suffix('.json'), row)
    print('verified', job['split'], job['dataset'], job['mode'], mode, len(data), flush=True)
    return row


def evaluate(jobs, modes, decoder):
    pending = []
    finished = []
    for job in jobs:
        volume = load(job)
        if volume.dtype.str != '<i2' or impl.sha_bytes(volume) != job['source_sha256']:
            raise ValueError(f'Native int16 development input changed: {job}')
        directory = STATE / job['split'] / job['dataset'] / str(job['case'])
        for mode in modes[job['dataset']]:
            path = directory / f'{job["mode"]}-{mode}.stream'
            cached = path.with_suffix('.json')
            if cached.exists():
                row = read(cached)
                if (row['job'] != job or row['mode'] != mode or not row['exact']
                        or row['bytes'] != path.stat().st_size or row['stream_sha256'] != digest(path)):
                    raise ValueError(f'Invalid cached entry: {cached}')
                finished.append(row)
                continue
            started = perf_counter()
            data = pilot.jpegxl_encode(volume) if mode == 'jpegxl' else encode(volume, mode)
            seconds = perf_counter() - started
            atomic_data(path, data)
            pending.append(decoder.submit(proof, job, mode, path, impl.sha_bytes(data), seconds))
    return finished + [future.result() for future in pending]


def totals(rows, modes):
    scores = {}
    for dataset, settings in modes.items():
        group = scores[dataset] = {}
        for setting in settings:
            matches = [r for r in rows if r['mode'] == setting and r['job']['dataset'] == dataset]
            count = sum(r['job']['voxels'] for r in matches)
            size = sum(r['bytes'] for r in matches)
            group[str(setting)] = dict(bytes=size, voxels=count, bpv=8 * size / count,
                                       exact=len(matches))
    return scores


def main():
    inputs = read(HERE / 'raster-anchor-transfer/protocol.json')['jobs']
    datasets = list(dict.fromkeys(job['dataset'] for job in inputs))
    frozen = dict(grid=list(WEIGHTS), control=['dense', 'jpegxl'], jobs=inputs,
                  sources={p.name: digest(p) for p in (Path(__file__), HERE / 'raster-anchor-native.c',
                                                     OUT / 'raster-anchor-native.dll', RANGE)},
                  entropy=impl.SETTINGS['entropy'])
    write(OUT / 'protocol.json', frozen, immutable=True)
    print(f'Frozen {len(inputs)} native int16 windows', flush=True)
    with ProcessPoolExecutor(1) as decoder:
        modes = {ds: MODES for ds in datasets}
        selection = evaluate([job for job in inputs if job['split'] == 'selection'], modes, decoder)
        selection_scores = totals(selection, modes)
        winners = {ds: min(WEIGHTS, key=lambda w: selection_scores[ds][str(w)]['bytes']) for ds in datasets}
        write(OUT / 'selection.json', dict(winners=winners, scores=selection_scores), immutable=True)
        print('selected', winners, flush=True)
        modes = {ds: tuple(dict.fromkeys((BASE, winners[ds], 'dense', 'jpegxl'))) for ds in datasets}
        confirmation = evaluate([job for job in inputs if job['split'] == 'confirmation'], modes, decoder)
        confirmation_scores = totals(confirmation, modes)
    write(OUT / 'summary.json', dict(selection=selection_scores, winners=winners,
                                    confirmation=confirmation_scores, volumes=selection + confirmation,
                                    native_library_bytes=(OUT / 'raster-anchor-native.dll').stat().st_size,
                                    range_library_bytes=RANGE.stat().st_size))


if __name__ == '__main__':
    main()
