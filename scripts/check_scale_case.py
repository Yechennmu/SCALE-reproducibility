"""CUDA checks for the named-subset case codec. No model fitting beyond A6 coding."""
from hashlib import sha256
from itertools import combinations
import argparse
import json
from pathlib import Path

import numpy as np
from scale_case import (CORE, ORDER, PARTIAL, BUNDLE, encode_case, decode_case,
                        impl, initialize, unpack_member, FLAG)


def check(ds, src, aligned=True):
    stream = encode_case(ds, src, aligned=aligned)
    decoded = decode_case(ds, stream)
    if list(decoded) != [m for m in ORDER[ds] if m in src]:
        raise AssertionError('Modality identity or order changed')
    for m, x in decoded.items():
        a = src[m]
        if x.shape != a.shape or x.dtype != a.dtype or x.tobytes() != a.tobytes():
            raise AssertionError(f'Changed voxels for {ds}/{m}')
    body = stream[len(PARTIAL)+2:] if stream.startswith(PARTIAL) else stream
    shared = body.startswith(BUNDLE)
    if shared != (aligned and len(src) > 1 and len({x.shape for x in src.values()}) == 1):
        raise AssertionError('Unexpected coding path')
    active = []
    if shared:
        reader = impl.Reader(body[len(BUNDLE):])
        reader.packet()
        reader.packet()
        for mode in decoded:
            _, _, inner = unpack_member(bytes(reader.packet()))
            if json.loads(bytes(inner.packet()))['config'].get(FLAG):
                active.append(mode)
    return dict(dataset=ds, modes=list(decoded), exact=True, shared=shared,
                corrected=active, bytes=len(stream), sha256=sha256(stream).hexdigest())


def synthetic():
    rng = np.random.default_rng(1215)
    rows = []
    for ds, order in ORDER.items():
        src = {m: rng.integers(-120, 1200, (3, 32, 32), dtype='<i2') for m in order}
        for n in range(1, len(order)+1):
            for names in combinations(order, n):
                rows.append(check(ds, {m:src[m] for m in reversed(names)}))
        print(ds, 'all subsets passed', flush=True)
    a = src['T2']
    edges = [check('ixi', {'PD':a[:2], 'T2':a}),
             check('brats', {'flair':a.view('<u2'), 't1':a.astype('<f4') + .25}),
             check('brats', {'t1':a, 't2':a}, False)]
    for bad in ({}, {'unknown':a}, {'t1':a[0]}):
        try:
            encode_case('brats', bad)
        except ValueError:
            continue
        raise AssertionError('Invalid input accepted')
    protected = encode_case('brats', {'t2': a}, checksum=True)
    restored = decode_case('brats', protected, require_checksum=True)
    if list(restored) != ['t2'] or not np.array_equal(restored['t2'], a):
        raise AssertionError('Checksummed case changed')
    for invalid in (protected[:-1], protected[40:]):
        try:
            decode_case('brats', invalid, require_checksum=True)
        except ValueError:
            continue
        raise AssertionError('Missing or damaged checksum accepted')
    return dict(subsets=rows, extra=edges,
                rejected=['empty','unknown','not_3d','truncated','missing_checksum'])


def real(root):
    import evaluate_msd_test266
    evaluate_msd_test266.DATA = root
    from evaluate_msd_test266 import MODES, load_case
    ds = 'msd-task01'
    rows = []
    for case, modes in [('BRATS_486', ('flair','t2','t1ce')), ('BRATS_487', ('t2',)),
                        ('BRATS_485', ('flair','t1'))]:
        image, _ = load_case(case)
        src = {m:np.ascontiguousarray(image[...,MODES.index(m)].T).view('<i2') for m in modes}
        meta = json.loads((CORE/'ordered-residual/full'/ds/(case+'.json')).read_text())
        baseline = dict(zip(ORDER[ds], meta['source'], strict=True))
        for m, a in src.items():
            if sha256(a.tobytes()).hexdigest() != baseline[m]['sha256']:
                raise ValueError('Source differs from historical data')
        row = check(ds, src)
        row.update(case=case, independent_payload_bytes=sum(baseline[m]['independent_bytes'] for m in src),
                   source_sha256={m:baseline[m]['sha256'] for m in src})
        rows.append(row)
        print(row, flush=True)
    return dict(simulated_missing_msd=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=['synthetic','real'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--msd-root', type=Path, help='Task01 directory containing imagesTs')
    args = parser.parse_args()
    if args.suite == 'real' and not args.msd_root:
        parser.error('real requires --msd-root')
    initialize()
    report = real(args.msd_root) if args.suite == 'real' else synthetic()
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
