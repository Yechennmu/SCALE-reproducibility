"""Verify recorded rates or rerun BraTS subset coding from user-provided data."""
from pathlib import Path
import argparse
import json
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/brats_missing'
PROOF = ROOT / 'code/frozen/2026-11-25/trabit/outputs/masklink-a6/ordered-residual/full/brats'
ORDER = ('t1', 't1ce', 't2', 'flair')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def jobs():
    plan = read(RESULTS / 'protocol.json')
    cohort = PROOF / 'summary.json'
    if sha256(cohort.read_bytes()).hexdigest() != plan['cohort_sha256']:
        raise ValueError('Frozen cohort differs')
    ids = {r['case'] for r in read(cohort)['per_case']}
    jobs = plan['jobs']
    selected = {j['case'] for j in jobs}
    patterns = {tuple(m for i, m in enumerate(ORDER) if bits & (1 << i))
                for bits in range(1, 15)}
    if (len(ids) != 125 or len(jobs) != 14 or len(selected) != 14 or
            not selected <= ids or {tuple(j['modes']) for j in jobs} != patterns):
        raise ValueError('Unexpected case assignments')
    return jobs


def sources(job):
    meta = read(PROOF / (job['case'] + '.json'))
    if tuple(v['mode'] for v in meta['volumes']) != ORDER:
        raise ValueError('Unexpected modality order')
    return {m: meta['source'][ORDER.index(m)] for m in job['modes']}


def measure(job, folder):
    import nibabel as nib
    import numpy as np
    from scale_case import PARTIAL, decode_case, encode_case, impl

    arrays = {}
    for mode, ref in sources(job).items():
        path = folder / f"{job['case']}_{mode}.nii.gz"
        a = np.ascontiguousarray(nib.load(path).dataobj.get_unscaled().T)
        if (a.dtype.str != ref['dtype'] or list(a.shape) != ref['shape'] or
                sha256(a.tobytes()).hexdigest() != ref['sha256']):
            raise ValueError(f'Unexpected source array in {path}')
        arrays[mode] = a

    def checked(aligned):
        blob = encode_case('brats', arrays, aligned=aligned)
        decoded = decode_case('brats', blob)
        if list(decoded) != job['modes']:
            raise ValueError('Decoded order differs')
        for m, original in arrays.items():
            b = decoded[m]
            if (b.dtype != original.dtype or b.shape != original.shape or
                    b.tobytes() != original.tobytes()):
                raise ValueError(f"Reconstruction differs for {job['case']} / {m}")
        return blob

    joint = checked(True)
    separate = checked(False)
    if not separate.startswith(PARTIAL):
        raise ValueError('Expected a partial case')
    reader = impl.Reader(separate[len(PARTIAL)+2:])
    sizes = {m: len(reader.packet()) for m in arrays}
    if reader.at != len(reader.b):
        raise ValueError('Trailing bytes in independent case')
    return dict(**job, voxels=sum(a.size for a in arrays.values()), independent=sizes,
                case_bytes=len(joint), case_sha256=sha256(joint).hexdigest(),
                independent_container_sha256=sha256(separate).hexdigest(), exact=True)


def summarize(rows):
    for job, row in zip(jobs(), rows, strict=True):
        voxels = sum(r['voxels'] for r in sources(job).values())
        if (row['case'] != job['case'] or row['modes'] != job['modes']
                or row['exact'] is not True or row['voxels'] != voxels
                or set(row['independent']) != set(job['modes'])
                or min(row['case_bytes'], *row['independent'].values()) <= 0):
            raise ValueError(f"Invalid result for {job['case']}")
    multi = [r for r in rows if len(r['modes']) > 1]
    a = sum(sum(r['independent'].values()) for r in multi)
    b = sum(r['case_bytes'] for r in multi)
    n = sum(r['voxels'] for r in multi)
    return dict(cases=len(rows), volumes=sum(len(r['modes']) for r in rows),
                multi_cases=len(multi), multi_voxels=n,
                multi_wins=sum(r['case_bytes'] < sum(r['independent'].values()) for r in multi),
                independent_bytes=a, joint_bytes=b, independent_bpv=8*a/n, joint_bpv=8*b/n,
                savings_pct=100*(1-b/a))


def verify():
    s = summarize(read(RESULTS / 'measurements.json'))
    if (s['multi_wins'], s['independent_bytes'], s['joint_bytes'],
            s['multi_voxels']) != (10, 46661105, 46338926, 214272000):
        raise ValueError('Unexpected archived totals')
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Folder with BraTS2021_<id>_<mode>.nii.gz')
    parser.add_argument('--output', type=Path, help='New JSON report for a fresh run')
    args = parser.parse_args()
    if args.data is None and args.output is None:
        print(json.dumps(verify(), indent=2))
        return
    if not args.data or not args.output or not args.data.is_dir() or args.output.exists():
        parser.error('Provide an existing --data directory and a new --output file')
    from scale_case import initialize
    initialize()
    rows = []
    for job in jobs():
        rows.append(measure(job, args.data))
        print(job['case'], 'verified', flush=True)
    summary = summarize(rows)
    codec = ROOT / 'scripts/scale_case.py'
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(dict(codec_sha256=sha256(codec.read_bytes()).hexdigest(),
                       summary=summary, measurements=rows), f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
