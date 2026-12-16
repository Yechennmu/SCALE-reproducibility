"""SCALE case codec for named subsets of BraTS, MSD Task01 and IXI (CUDA)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

CORE = Path(__file__).resolve().parents[1] / 'code/frozen/2026-11-25/trabit/outputs/masklink-a6'
sys.path.insert(0, str(CORE))
from codec_a6 import impl, initialize
from ordered_residual import ORDER, ResidualCodec, encode_member
from reference_residual import unpack_member, FLAG
from run_study import BUNDLE

PARTIAL = b'SCLSUB01'
CHECKED = b'SCLSHA01'


def _references(order, mode, residuals, zero):
    # The frozen encoder infers the target slot from the reference count.
    # Missing residuals contribute exactly zero in all three clipped bands.
    if not residuals:
        return {}
    preceding = order[:order.index(mode)]
    if zero is None or not set(residuals).issubset(preceding):
        raise ValueError(f'Unexpected reference order for {mode}')
    return {m: residuals.get(m, zero) for m in preceding}


def encode_case(dataset, volumes, *, aligned=True, checksum=False):
    """Encode a mapping of present names to ZYX arrays. Caller declares registration."""
    order = ORDER[dataset]
    if not volumes or set(volumes).difference(order):
        raise ValueError(f'Provide a nonempty subset of {order}')
    arrays = {}
    present = unsigned = 0
    for i, mode in enumerate(order):
        if mode not in volumes:
            continue
        a = np.ascontiguousarray(volumes[mode])
        if a.ndim != 3 or not a.size or a.dtype.str not in ('<i2', '<u2', '<f4'):
            raise ValueError(f'{mode} must be a nonempty ZYX int16, uint16 or float32 array')
        present |= 1 << i
        if a.dtype.str == '<u2':
            unsigned |= 1 << i
            a = a.view('<i2')
        arrays[mode] = a
    parts = []
    if len(arrays) != len(order) or unsigned:
        parts.append(PARTIAL + bytes((present, unsigned)))
    support = zero = None
    if aligned and len(arrays) > 1 and len({a.shape for a in arrays.values()}) == 1:
        support = np.logical_or.reduce([impl.domain.proxy(a) != 0 for a in arrays.values()])
        parts.extend((BUNDLE, impl.PACK(json.dumps(list(support.shape)).encode()),
                      impl.PACK(impl.mask_pack(support))))
        zero = np.zeros(support.shape, '<i2')
    codec = ResidualCodec(dataset, 'cuda')
    residuals = {}
    for mode, array in arrays.items():
        refs = _references(order, mode, residuals, zero)
        plain, corrected, residual = encode_member(dataset, mode, array, support, refs,
                                                    codec.weights, codec.asset_sha)
        if residual is not None:
            residuals[mode] = residual
        chosen = corrected if corrected is not None and len(corrected) < len(plain) else plain
        parts.append(impl.PACK(chosen))
    payload = b''.join(parts)
    if checksum:
        return CHECKED + sha256(payload).digest() + payload
    return payload


def decode_case(dataset, data, *, require_checksum=False):
    """Decode a subset or a frozen full-case stream with the specified dataset profile."""
    if data.startswith(CHECKED):
        start = len(CHECKED)
        expected = data[start:start+32]
        data = data[start+32:]
        if sha256(data).digest() != expected:
            raise ValueError('Case checksum mismatch')
    elif require_checksum:
        raise ValueError('Expected a checksummed case')
    order = ORDER[dataset]
    present = (1 << len(order)) - 1
    unsigned = 0
    if data.startswith(PARTIAL):
        if len(data) < len(PARTIAL) + 2:
            raise ValueError('Truncated subset header')
        present, unsigned = data[len(PARTIAL):len(PARTIAL)+2]
        if not 0 < present < 1 << len(order) or unsigned & ~present:
            raise ValueError('Inconsistent modality bits')
        data = data[len(PARTIAL)+2:]
    shared = data.startswith(BUNDLE)
    reader = impl.Reader(data[len(BUNDLE):] if shared else data)
    support = zero = recovered = None
    if shared:
        shape = json.loads(bytes(reader.packet()))
        if len(shape) != 3 or min(shape) < 1 or present.bit_count() < 2:
            raise ValueError('Invalid shared mask')
        support = impl.mask_unpack(reader.packet(), shape)
        recovered = np.zeros_like(support)
        zero = np.zeros(support.shape, '<i2')
    codec = ResidualCodec(dataset, 'cuda')
    arrays, residuals = {}, {}
    for i, mode in enumerate(order):
        if not present & (1 << i):
            continue
        if reader.at + 4 > len(reader.b):
            raise ValueError(f'Missing packet for {mode}')
        data = bytes(reader.packet())
        mask, _, inner = unpack_member(data)
        header = json.loads(bytes(inner.packet()))
        if header['mode'] != mode or header['config']['dataset'] != dataset:
            raise ValueError(f'Expected {dataset}/{mode}')
        if shared and (mask or header['shape'] != shape):
            raise ValueError('Member grid differs from shared support')
        refs = _references(order, mode, residuals, zero)
        if header['config'].get(FLAG) and not refs:
            raise ValueError('Missing causal reference')
        _, array, residual = codec.member(data, mode, support, refs)
        if shared:
            recovered |= impl.domain.proxy(array) != 0
            residuals[mode] = residual
        if unsigned & (1 << i):
            if array.dtype.str != '<i2':
                raise ValueError('Invalid uint16 flag')
            array = array.view('<u2')
        arrays[mode] = array
    if reader.at != len(reader.b) or shared and not np.array_equal(recovered, support):
        raise ValueError('Unexpected packets or inconsistent union mask')
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['encode', 'decode'])
    parser.add_argument('dataset', choices=ORDER)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--independent', action='store_true', help='For unregistered volumes')
    parser.add_argument('--checksum', action='store_true',
                        help='Write or require a SHA-256 envelope (+40 bytes)')
    args = parser.parse_args()
    if args.independent and args.action != 'encode':
        parser.error('--independent applies only to encoding')
    initialize()
    if args.action == 'encode':
        with np.load(args.source, allow_pickle=False) as src:
            if len(set(src.files)) != len(src.files):
                raise ValueError('Duplicate modality')
            blob = encode_case(args.dataset, dict(src), aligned=not args.independent,
                               checksum=args.checksum)
        with args.target.open('xb') as out:
            out.write(blob)
    else:
        arrays = decode_case(args.dataset, args.source.read_bytes(), require_checksum=args.checksum)
        with args.target.open('xb') as out:
            np.savez(out, **arrays)


if __name__ == '__main__':
    main()
