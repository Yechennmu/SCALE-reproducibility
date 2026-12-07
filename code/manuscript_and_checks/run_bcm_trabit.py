import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import nibabel as nib
import numpy as np
import torch
import torch.utils.cpp_extension


def prepare_vtm(path, case_dir, encoder, decoder, config_files):
    case_dir.mkdir(parents=True, exist_ok=True)
    timing_path = case_dir / 'vtm.json'
    if timing_path.is_file():
        return json.loads(timing_path.read_text())

    start = time.perf_counter()
    data = np.asarray(nib.load(path).dataobj)[..., 0].astype(np.int32)
    height, width, slices = data.shape
    minima = int(data.min())
    source = case_dir / 'original.yuv'
    (data - minima).transpose(2, 0, 1).astype('<u2').tofile(source)
    bitstream = case_dir / 'vtm.bin'
    recon = case_dir / 'vtm-rec.yuv'
    options = {
        'InputFile': source, 'BitstreamFile': bitstream, 'ReconFile': recon,
        'SourceWidth': width, 'SourceHeight': height, 'InputBitDepth': 16,
        'InternalBitDepth': 16, 'MaxBitDepthConstraint': 16, 'OutputBitDepth': 16,
        'InputChromaFormat': 400, 'FrameRate': 30, 'FramesToBeEncoded': slices,
        'Level': 6.1, 'QP': 0,
    }
    command = [str(encoder)]
    for cfg in config_files:
        command.extend(['-c', str(cfg)])
    command.extend(f'--{key}={value}' for key, value in options.items())
    with (case_dir / 'vtm-encoder.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (case_dir / 'vtm-decoder.log').open('w') as log:
        subprocess.run([str(decoder), '-b', str(bitstream), '-o', str(recon), '-d', '16'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    assert recon.stat().st_size == source.stat().st_size == 2 * data.size
    result = {'lossy_enc_runtime': time.perf_counter() - start, 'height': height,
              'width': width, 'slices': slices, 'minima': minima}
    timing_path.write_text(json.dumps(result))
    return result


def run_case(upstream, net, path, case_dir, decoder, vtm, cdf_normalization='CPU'):
    height, width, slices = vtm['height'], vtm['width'], vtm['slices']
    shape = (slices, height, width)
    voxel_count = slices * height * width
    source = np.fromfile(case_dir / 'original.yuv', '<u2').reshape(shape)
    reference = np.fromfile(case_dir / 'vtm-rec.yuv', '<u2').reshape(shape)
    vtm_bin = case_dir / 'vtm.bin'
    bitstream = case_dir / 'bcm-net.bin'
    torch.cuda.synchronize()
    start = time.perf_counter()
    payload, residues_min, residues_max = upstream.lossless_compress(net, source, reference)
    upstream.merge_bitstreams(payload, str(vtm_bin), str(bitstream), slices, height,
                              width, vtm['minima'], residues_min, residues_max)
    torch.cuda.synchronize()
    residual_encode_seconds = time.perf_counter() - start

    start = time.perf_counter()
    extracted = case_dir / 'extracted-vtm.bin'
    decoded = case_dir / 'decoded-vtm.yuv'
    payload, parsed_slices, parsed_height, parsed_width, minima, lo, hi = upstream.parse_bitstreams(
        str(bitstream), str(extracted))
    assert (parsed_slices, parsed_height, parsed_width) == shape
    with (case_dir / 'vtm-roundtrip.log').open('w') as log:
        subprocess.run([str(decoder), '-b', str(extracted), '-o', str(decoded), '-d', '16'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    vtm_decode_seconds = time.perf_counter() - start

    start = time.perf_counter()
    reconstructed = upstream.lossless_decompress(
        net, payload, np.fromfile(decoded, '<u2').reshape(shape), lo, hi) + minima
    torch.cuda.synchronize()
    residual_decode_seconds = time.perf_counter() - start
    original = np.asarray(nib.load(path).dataobj)[..., 0]
    if not np.array_equal(original, reconstructed):
        raise ValueError(f'{path.name}: {np.count_nonzero(original != reconstructed)} mismatched voxels')
    byte_count = bitstream.stat().st_size
    vtm_bytes = vtm_bin.stat().st_size
    result = {
        'scan_id': path.stem.removeprefix('mri_'), 'shape_xyz': list(original.shape),
        'input_dtype': str(original.dtype), 'voxels': voxel_count, 'slices': slices,
        'bytes': byte_count, 'lossy_bytes': vtm_bytes, 'lossless_bytes': byte_count - vtm_bytes,
        'bpp': byte_count * 8 / voxel_count, 'lossy_bpp': vtm_bytes * 8 / voxel_count,
        'lossless_bpp': (byte_count - vtm_bytes) * 8 / voxel_count,
        'lossy_enc_runtime': vtm['lossy_enc_runtime'], 'lossless_enc_runtime': residual_encode_seconds,
        'lossy_dec_runtime': vtm_decode_seconds, 'lossless_dec_runtime': residual_decode_seconds,
        'mismatched_voxels': 0, 'cdf_normalization': cdf_normalization,
    }
    temporary_result = case_dir / 'result.tmp'
    temporary_result.write_text(json.dumps(result, indent=2))
    temporary_result.replace(case_dir / 'result.json')
    return result


def quantize_cdf_on_gpu(net):
    from torchac import torchac

    mixture = net.entropy_models.discrete_logistic_mixture_model
    float_cdf = mixture.cdf

    def normalized_cdf(*args, **kwargs):
        cdf = float_cdf(*args, **kwargs)
        levels = cdf.shape[-1]
        cdf.mul_(65536 - (levels - 1)).round_()
        quantized = cdf.to(torch.int16)
        quantized.add_(torch.arange(levels, dtype=torch.int16, device=cdf.device))
        return quantized

    def encode(cdf_float, sym):
        return torchac.encode_int16_normalized_cdf(cdf_float, sym)

    def decode(cdf_float, byte_stream):
        return torchac.decode_int16_normalized_cdf(cdf_float, byte_stream)

    mixture.cdf = normalized_cdf
    torchac.encode_float_cdf = encode
    torchac.decode_float_cdf = decode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--vtm', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--gpu-cdf', action='store_true')
    args = parser.parse_args()
    torch.utils.cpp_extension.SUBPROCESS_DECODE_ARGS = ('utf-8', 'replace')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(args.upstream.resolve()))
    import TestTRABIT as upstream

    vtm = args.vtm.resolve()
    encoder = next(vtm.rglob('EncoderApp.exe'))
    decoder = next(vtm.rglob('DecoderApp.exe'))
    cfg = [vtm / 'cfg/encoder_randomaccess_vtm_gop16.cfg', vtm / 'cfg/per-class/classSCC.cfg']
    cases = sorted(args.data.glob('*.nii'))
    assert len(cases) == 30
    print(f'Encoding {len(cases)} scans with VTM, {args.workers} parallel processes.', flush=True)
    records = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        for path in cases:
            case_dir = (args.scratch / path.stem).resolve()
            existing = case_dir / 'result.json'
            if existing.is_file():
                records[path.stem] = json.loads(existing.read_text())
            else:
                pending[pool.submit(prepare_vtm, path, case_dir, encoder, decoder, cfg)] = (path, case_dir)

        net = upstream.Network(bit_depth=16).to('cuda').eval()
        weights = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        net.load_state_dict(weights['network'])
        if args.gpu_cdf:
            quantize_cdf_on_gpu(net)
        print(f'Loaded author checkpoint on {torch.cuda.get_device_name()}.', flush=True)
        for future in as_completed(pending):
            path, case_dir = pending[future]
            prepared = future.result()
            print(f'{path.stem} VTM ready in {prepared["lossy_enc_runtime"]:.1f}s.', flush=True)
            record = run_case(upstream, net, path, case_dir, decoder, prepared,
                              cdf_normalization='GPU' if args.gpu_cdf else 'CPU')
            records[path.stem] = record
            print(f'{len(records)}/{len(cases)} {path.stem} {record["bpp"]:.6f} bpv, exact.', flush=True)

    rows = [records[path.stem] for path in cases]
    for row in rows:
        row.setdefault('cdf_normalization', 'CPU')
    fields = ['bpp', 'lossy_bpp', 'lossless_bpp', 'lossy_enc_runtime',
              'lossless_enc_runtime', 'lossy_dec_runtime', 'lossless_dec_runtime']
    average = {field: sum(row[field] for row in rows) / len(rows) for field in fields}
    totals = {field: sum(row[field] for row in rows) for field in ('bytes', 'voxels', 'slices')}
    summary = {'cases': len(rows), 'exact_cases': sum(row['mismatched_voxels'] == 0 for row in rows),
               **totals, 'bpv': 8 * totals['bytes'] / totals['voxels'],
               'compression_ratio': 2 * totals['voxels'] / totals['bytes']}
    config = {'qp': 0, 'bit_depth': 16, 'vtm': '15.0', 'vtm_workers': args.workers,
              'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name()}
    args.output.write_text(json.dumps({'summary': summary, 'average': average, 'config': config,
                                      'cases': rows}, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
