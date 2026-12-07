"""Run paired, full-volume TRABIT verification of the MaskLink transfer."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from struct import Struct
import subprocess
import sys
from time import perf_counter

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import imagecodecs as ic
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CODEC = ROOT / 'work/trabit-m2-search/codec'
TRAINED = HERE.parent / 'trabit-m2-tuning'
CACHE = ROOT / 'work/trabit-m2/cache'
ORIGINAL = ROOT / 'work/trabit-m2-tuning/joint-entropy'
SCRATCH = ROOT / 'work/trabit-masklink'
JXL_HEADER = Struct('<8sI')
JXL_LENGTH = Struct('<I')
JXL_MAGIC = b'JXL16LS1'
sys.path[:0] = [str(CODEC), str(HERE.parent / 'trabit-m2-search'), str(HERE.parent / 'trabit-m2')]
from prepare_trabit import save_json


def initialize():
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)


def digest(data):
    return sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def jpegxl_encode(source):
    # Same per-slice format, uint16 offset, and libjxl options as the IXI comparator.
    frames = [ic.jpegxl_encode((plane.astype(np.int32) + 32768).astype(np.uint16),
                               lossless=True, bitspersample=16, numthreads=1)
              for plane in source]
    header = JXL_HEADER.pack(JXL_MAGIC, len(frames))
    return b''.join((header, *(JXL_LENGTH.pack(len(frame)) for frame in frames), *frames))


def jpegxl_decode(data):
    magic, count = JXL_HEADER.unpack_from(data)
    offset = JXL_HEADER.size + count * JXL_LENGTH.size
    if magic != JXL_MAGIC or not count or offset > len(data):
        raise ValueError('Invalid JPEG XL container')
    lengths = [item[0] for item in JXL_LENGTH.iter_unpack(data[JXL_HEADER.size:offset])]
    layers = []
    for size in lengths:
        if not size or offset + size > len(data):
            raise ValueError('Invalid JPEG XL packet length')
        decoded = ic.jpegxl_decode(data[offset:offset + size], numthreads=1)
        if decoded.ndim != 2 or decoded.dtype != np.uint16:
            raise ValueError('Expected 16-bit grayscale JPEG XL data')
        layers.append((decoded.astype(np.int32) - 32768).astype('<i2'))
        offset += size
    if offset != len(data):
        raise ValueError('Unexpected trailing JPEG XL bytes')
    return np.stack(layers)


def decode_process(directory, checkpoint):
    from codec import decode
    from slice_codec import IndexedReader

    outputs = {}
    for label in ('masklink', 'jpegxl', 'previous'):
        payload = (directory / f'{label}.stream').read_bytes()
        started = perf_counter()
        if label == 'masklink':
            restored = decode(payload, checkpoint)
        elif label == 'jpegxl':
            restored = jpegxl_decode(payload)
        else:
            restored = IndexedReader(BytesIO(payload), checkpoint).read_volume()
        seconds = perf_counter() - started
        outputs[label] = dict(seconds=seconds, input_sha256=digest(payload),
                              output_sha256=digest(restored), shape=list(restored.shape),
                              dtype=restored.dtype.str)
    print(json.dumps(outputs), flush=True)


def evaluate_case(scan, expected, profile, protocol_hash):
    from codec import encode
    from slice_codec import verified_model

    directory = SCRATCH / str(scan)
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / 'result.json'
    if result.exists():
        saved = read_json(result)
        if saved['protocol_sha256'] == protocol_hash and all(
                digest((directory / f'{label}.stream').read_bytes()) == info['sha256']
                for label, info in saved['methods'].items()):
            return saved
    source = np.load(CACHE / f'{scan:08d}.npy', allow_pickle=False)
    source_hash = digest(source)
    if source_hash != expected:
        raise ValueError(f'Native voxel checksum differs for scan {scan}')
    checkpoint = TRAINED / profile['checkpoint']
    model = verified_model(checkpoint, profile['checkpoint_sha256'])
    started = perf_counter()
    packed = encode(source, model, profile)
    masklink_seconds = perf_counter() - started
    started = perf_counter()
    jxl = jpegxl_encode(source)
    jpeg_seconds = perf_counter() - started
    previous = (ORIGINAL / f'{scan:08d}-interval-0.tm2').read_bytes()
    previous_brotli_bytes = len(ic.brotli_encode(previous, level=11)) + 8
    payloads = {'masklink': packed, 'jpegxl': jxl, 'previous': previous}
    for label, payload in payloads.items():
        (directory / f'{label}.stream').write_bytes(payload)
    child = subprocess.run([sys.executable, '-B', str(Path(__file__)), 'decode',
                            str(directory), str(checkpoint)],
                           check=True, capture_output=True, text=True, encoding='utf-8')
    proof = json.loads(child.stdout.strip().splitlines()[-1])
    methods = {}
    encoding = {'masklink': masklink_seconds, 'jpegxl': jpeg_seconds, 'previous': None}
    for label, payload in payloads.items():
        row = proof[label]
        if (row['shape'] != list(source.shape) or row['dtype'] != source.dtype.str
                or row['output_sha256'] != source_hash or row['input_sha256'] != digest(payload)):
            raise ValueError(f'Independent {label} reconstruction differs for scan {scan}')
        methods[label] = dict(bytes=len(payload), bpv=8*len(payload)/source.size,
                              sha256=row['input_sha256'], decoded_sha256=row['output_sha256'],
                              encode_seconds=encoding[label], decode_seconds=row['seconds'], exact=True)
    record = dict(scan_id=scan, shape=list(source.shape), voxels=int(source.size), source_sha256=source_hash,
                  protocol_sha256=protocol_hash, methods=methods, previous_brotli_bytes=previous_brotli_bytes)
    save_json(result, record)
    print(f'{scan}: MaskLink {methods["masklink"]["bpv"]:.5f}, JPEG XL {methods["jpegxl"]["bpv"]:.5f}',
          flush=True)
    return record


def run(jobs):
    import torch

    profile = read_json(TRAINED / 'selected-profile.json')
    split_path = CACHE / 'split.json'
    split = read_json(split_path)
    preselect = 'trabit-masklink-full-validation-v1:'
    cases = sorted(split['validation'], key=lambda scan: digest(f'{preselect}{scan}'.encode()))[:3]
    provenance = read_json(HERE / 'source-provenance.json')
    selected_files = ['codec.py', 'evaluate.py', 'ixi_components.py', 'ixi_entropy_opt.dll']
    protocol = dict(partition='validation', selection_prefix=preselect, selection_rule='first three SHA-256 ranks',
                    cases=cases, split_sha256=digest(split_path.read_bytes()), workers=jobs, torch_threads=2,
                    torch_version=torch.__version__, imagecodecs_version=ic.__version__, jpegxl_version=ic.jpegxl_version(),
                    source_ixi=provenance, checkpoint=profile['checkpoint'], checkpoint_sha256=profile['checkpoint_sha256'],
                    profile=profile, scripts={name:digest((HERE/name).read_bytes()) for name in selected_files})
    protocol_file = HERE / 'protocol.json'
    if protocol_file.exists() and read_json(protocol_file) != protocol:
        raise ValueError('Pilot protocol changed after case selection')
    save_json(protocol_file, protocol)
    protocol_hash = digest(protocol_file.read_bytes())
    manifest = read_json(CACHE / 'train-data.json')
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize) as pool:
        futures = [pool.submit(evaluate_case,scan,manifest[str(scan)]['voxels_zyx_sha256'],profile,protocol_hash)
                   for scan in cases]
        rows = [job.result() for job in as_completed(futures)]
    rows.sort(key=lambda row: cases.index(row['scan_id']))
    voxels = sum(row['voxels'] for row in rows)
    checkpoint = (TRAINED / profile['checkpoint']).stat().st_size
    dll = (HERE / 'ixi_entropy_opt.dll').stat().st_size
    summary = {}
    for label in ('masklink','jpegxl','previous'):
        values = [row['methods'][label] for row in rows]
        total = sum(row['bytes'] for row in values)
        summary[label] = dict(bytes=total, bpv=8*total/voxels,
                              verified_cases=sum(row['exact'] for row in values),
                              encode_seconds=sum(row['encode_seconds'] for row in values) if label!='previous' else None,
                              decode_seconds=sum(row['decode_seconds'] for row in values))
    ml, jxl = (summary[key]['bytes'] for key in ('masklink','jpegxl'))
    summary['masklink'].update(checkpoint_bytes_once=checkpoint, incremental_dll_bytes_once=dll,
                               bytes_with_checkpoint_and_dll=ml+checkpoint+dll,
                               bpv_with_checkpoint_and_dll=8*(ml+checkpoint+dll)/voxels,
                               delta_bytes_vs_jpegxl=ml-jxl, delta_with_resources_vs_jpegxl=ml+checkpoint+dll-jxl,
                               cases_smaller_than_jpegxl=sum(row['methods']['masklink']['bytes'] <
                                                             row['methods']['jpegxl']['bytes'] for row in rows))
    summary['previous_brotli_bytes'] = sum(row['previous_brotli_bytes'] for row in rows)
    save_json(HERE / 'results.json', dict(protocol_sha256=protocol_hash, voxels=voxels, cases=rows, summary=summary))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('run').add_argument('--jobs', type=int, default=3)
    decode_parser = sub.add_parser('decode')
    decode_parser.add_argument('directory', type=Path)
    decode_parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        run(args.jobs)
    else:
        initialize()
        decode_process(args.directory, args.checkpoint)
