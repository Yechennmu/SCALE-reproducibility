"""Measure the trained TRABIT codec on official test scans with exact voxel checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import imagecodecs
import numpy as np
import torch

from prepare_trabit import save_json


def initialize(codec_root):
    sys.path.insert(0, str(codec_root))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def evaluate_case(case, cache, checkpoint, profile, expected_hash, parts):
    from medlossless import codec_mri_flatfinal as codec

    output = parts / f'{case:08d}.json'
    key = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    if output.exists():
        row = json.loads(output.read_text(encoding='utf-8'))
        if row['profile_sha256'] == key and row['input_sha256'] == expected_hash and row['exact_voxels']:
            return row
        raise ValueError(f'Existing test result has a mismatched input or profile for {case}')
    source = np.load(cache / f'{case:08d}.npy', allow_pickle=False)
    if hashlib.sha256(source).hexdigest() != expected_hash:
        raise ValueError(f'Input changed for scan {case}')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != profile['checkpoint_sha256']:
        raise ValueError('Invalid test checkpoint')
    elapsed = perf_counter()
    payload, stats = codec.encode(source, 16, checkpoint, sequence_id=profile['sequence_id'],
                                  group=profile['group'], levels=profile['levels'], entropy='no-anchor-rice',
                                  uniform_rice=True, rice_profile=profile['rice'])
    encode_seconds = perf_counter() - elapsed
    elapsed = perf_counter()
    restored, _ = codec.decode(payload, checkpoint, rice_profile=profile['rice'])
    decode_seconds = perf_counter() - elapsed
    if restored.dtype != source.dtype or not np.array_equal(source, restored):
        raise ValueError(f'M2 Flat-Final voxel mismatch on scan {case}')

    shifted = source.view(np.uint16) ^ np.uint16(0x8000)
    elapsed = perf_counter()
    jpeg_payload = [imagecodecs.jpegls_encode(layer, level=0) for layer in shifted]
    jpeg_encode_seconds = perf_counter() - elapsed
    elapsed = perf_counter()
    jpeg_restored = np.stack([imagecodecs.jpegls_decode(frame) for frame in jpeg_payload])
    jpeg_decode_seconds = perf_counter() - elapsed
    if not np.array_equal(shifted, jpeg_restored):
        raise ValueError(f'JPEG-LS voxel mismatch on scan {case}')

    row = dict(scan_id=case, shape_zyx=list(source.shape), voxels=int(source.size), slices=len(source),
               input_sha256=expected_hash, profile_sha256=key, exact_voxels=True,
               m2=dict(bytes=len(payload), bpv=8 * len(payload) / source.size, mask_bytes=stats['mask_bytes'],
                       encode_seconds=encode_seconds, decode_seconds=decode_seconds),
               jpeg_ls=dict(bytes=sum(map(len, jpeg_payload)), encode_seconds=jpeg_encode_seconds,
                            decode_seconds=jpeg_decode_seconds))
    save_json(output, row)
    return row


def summarize(rows, profile, checkpoint, jobs):
    voxels = sum(row['voxels'] for row in rows)
    slices = sum(row['slices'] for row in rows)
    summary = dict(cases=len(rows), voxels=voxels, slices=slices, exact_cases=sum(row['exact_voxels'] for row in rows))
    for label in ('m2', 'jpeg_ls'):
        size = sum(row[label]['bytes'] for row in rows)
        summary[label] = dict(bytes=size, bpv=8 * size / voxels, compression_ratio=2 * voxels / size,
                              **{f'{phase}_ms_per_slice': 1000 * sum(row[label][f'{phase}_seconds'] for row in rows) / slices
                                 for phase in ('encode', 'decode')})
    summary['m2']['checkpoint_bytes'] = checkpoint.stat().st_size
    summary['m2']['bpv_including_checkpoint'] = 8 * (summary['m2']['bytes'] + checkpoint.stat().st_size) / voxels
    summary['m2']['lower_bpv_than_jpeg_ls_cases'] = sum(row['m2']['bytes'] < row['jpeg_ls']['bytes'] for row in rows)
    summary['m2']['relative_bpv_vs_jpeg_ls'] = summary['m2']['bpv'] / summary['jpeg_ls']['bpv'] - 1
    return dict(summary=summary, profile=profile, timing=dict(jobs=jobs, device='CPU', threads_per_worker=1,
                convention='sum of per-volume wall times divided by the number of axial slices'), cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--parts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    args.parts.mkdir(parents=True, exist_ok=True)
    profile = json.loads(args.profile.read_text(encoding='utf-8'))
    checkpoint = args.profile.parent / profile['checkpoint']
    split = json.loads((args.cache / 'split.json').read_text(encoding='utf-8'))
    test_data = json.loads((args.cache / 'test-data.json').read_text(encoding='utf-8'))
    cases = split['test']
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize,
                             initargs=(args.codec_root.resolve(),)) as pool:
        futures = [pool.submit(evaluate_case, case, args.cache.resolve(), checkpoint.resolve(), profile,
                               test_data[str(case)]['voxels_zyx_sha256'], args.parts.resolve()) for case in cases]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f'{len(rows)}/{len(cases)} scan {row["scan_id"]}: {row["m2"]["bpv"]:.6f} bpv, exact', flush=True)
    rows.sort(key=lambda row: row['scan_id'])
    results = summarize(rows, profile, checkpoint, args.jobs)
    save_json(args.output, results)
    print(json.dumps(results['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
