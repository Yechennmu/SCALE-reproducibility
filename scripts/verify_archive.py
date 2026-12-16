"""Verify repository integrity and recompute selected paper tables from archived results."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / 'results' / path).read_text(encoding='utf-8-sig'))


def table(key):
    path = ROOT / f'results/final_tables/Table_{key}_EN.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.reader(stream))[1:]


def agree(value, displayed):
    decimals = len(displayed.rsplit('.', 1)[1]) if '.' in displayed else 0
    if abs(value - float(displayed)) > 0.5 * 10**-decimals + 1e-12:
        raise ValueError(f'Recomputed {value} differs from table value {displayed}')


def verify_tables():
    core = load('core/full-summary.json')
    ixi = load('core/ixi-full-summary.json')['summary']
    trabit = load('prior_verified/trabit_embedded_masks_summary.json')
    msd = load('core/msd-test266/summary.json')
    chaos = load('CHAOS/summary.json')
    mosmed = load('MosMedData/summary.json')
    mrnet = load('MRNet/summary.json')
    primary = next(row for row in table('I') if row[0] == 'SCALE')
    for archived, displayed in zip((core['brats']['bpv']['bytes'], ixi['bpv']['bytes'],
                                    trabit['bpv'], msd['bits_per_scalar'], chaos['a6_bpv'],
                                    mosmed['bpv']['tuned'], mrnet['bpv']['bytes']), primary[1:], strict=True):
        agree(archived, displayed)
    counts = (core['brats']['volumes'], ixi['exact'], trabit['volumes'], msd['exact'],
              chaos['verified_cases'], mosmed['verified_cases'], mrnet['verified'])
    if counts != (500, 234, 30, 1064, 20, 45, 120):
        raise ValueError(f'Unexpected primary cohort counts {counts}')
    for name, subjects, independent, shared, final, savings in table('III'):
        dataset = {'BraTS': 'brats', 'IXI': 'ixi', 'MSD': 'msd-task01'}[name]
        row = load(f'core/ordered-residual/full/{dataset}/summary.json')
        if row['complete'] is not True or row['cases_verified'] != int(subjects):
            raise ValueError(f'Collaborative cohort incomplete for {name}')
        for field, displayed in zip(('independent', 'shared_a6', 'final'), (independent, shared, final), strict=True):
            agree(8 * row['bytes'][field] / row['voxels'], displayed)
        agree(100 * (1 - row['bytes']['final'] / row['bytes']['independent']), savings)
    return sum(counts)


def main():
    from brats_missing import verify
    files = (ROOT / 'MANIFEST.sha256').read_text(encoding='utf-8').splitlines()
    for line in files:
        expected, relative = line.split('  ', 1)
        path = ROOT / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Archive checksum differs for {relative}')
    arrays = verify_tables()
    matched = verify()
    print(f"BraTS subset evidence: {matched['volumes']} volumes, {matched['multi_wins']}/10 wins.")
    print(f'Verified {len(files)} file checksums and the primary and collaborative table metrics for {arrays} arrays.')


if __name__ == '__main__':
    main()
