"""Lock case lists and check the identity of the three completed studies."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import os
import sys

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
OUTPUTS = ROOT / 'outputs'
DOMAINS = OUTPUTS / 'brats-ixi-round3'
TRABIT = OUTPUTS / 'trabit-masklink-round3'
PREVIOUS = OUTPUTS / 'trabit-masklink-tuning'
OLD = OUTPUTS / 'trabit-masklink'
TRABIT_M2 = OUTPUTS / 'trabit-m2-tuning'
CACHE = ROOT / 'work/trabit-m2/cache'
sys.path.insert(0, str(DOMAINS))
import data as domain

SEED = 42
SITES = ('Guys', 'HH', 'IOP')
DIRECTORIES = ('configs', 'manifests', 'scripts', 'caches', 'checkpoints', 'bitstreams',
               'logs', 'results', 'figures', 'tables', 'reports', 'reproducibility')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    with path.open('rb') as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def write(path, obj, *, immutable=False):
    if immutable and path.exists():
        if read(path) != obj:
            raise ValueError(f'Locked manifest differs: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def ranked(values, label):
    return sorted(values, key=lambda case: hashlib.sha256(
        f'MaskLink-final-ablation:{SEED}:{label}:{case}'.encode()).digest())


def by_site(values, count, label):
    groups = {site: ranked([c for c in values if c.split('-')[1] == site], label)[:count]
              for site in SITES}
    selected = [c for cases in groups.values() for c in cases]
    if len(selected) < count * len(SITES):
        selected.extend(ranked(set(values) - set(selected), label + '-fallback')[:count * len(SITES) - len(selected)])
    if len(selected) != count * len(SITES):
        raise ValueError(f'Insufficient cases for {label}')
    return selected, {site: count-len(cases) for site,cases in groups.items() if len(cases)<count}


def freeze_cases():
    for name in DIRECTORIES:
        (STUDY/name).mkdir(parents=True, exist_ok=True)
    trab_lock_path = TRABIT / 'protocol.json'
    domain_lock_path = DOMAINS / 'frozen-test-protocol.json'
    trab_lock = read(trab_lock_path)
    domain_lock = read(domain_lock_path)
    dom_splits = domain.partitions()
    trab_split = read(CACHE/'split.json')
    assert set(trab_lock['official']) == set(trab_split['test'])
    assert not (set(trab_split['train']) | set(trab_split['validation'])) & set(trab_split['test'])
    for ds in ('brats', 'ixi'):
        assert {tuple(x) for x in domain_lock['datasets'][ds]['test']} == set(domain.jobs(ds,'test'))
    brats_dtype = {}
    for row in read(DOMAINS/'test-volumes.json'):
        if row['dataset'] == 'brats':
            dtype = brats_dtype.setdefault(row['case'], row['dtype'])
            assert row['dtype'] == dtype
    brats = [c for dtype,n in (('<i2',10),('<f4',2))
             for c in ranked([case for case,t in brats_dtype.items() if t==dtype], 'brats-'+dtype)[:n]]
    ixi, deficits = by_site(dom_splits['ixi']['test'],4,'ixi-test')
    global_fit, training_deficits = by_site(dom_splits['ixi']['train'],4,'ixi-train-global')
    payload = dict(seed=SEED, bootstrap_draws=10000, bootstrap_seed=20261202,
        rule='SHA-256 ranking within eligible strata. BraTS 10 int16 and 2 float32. IXI 4 per site; redistribute deficits by an independent global rank. Historical test exposure declared.',
        source_locks={str(p.relative_to(ROOT)):digest(p) for p in (trab_lock_path, domain_lock_path)},
        test={'trabit': ranked(trab_lock['official'],'trabit')[:10], 'brats': brats, 'ixi': ixi},
        ixi_site_deficits=deficits, ixi_global_train=global_fit, ixi_training_site_deficits=training_deficits,
        trabit_capacity_validation=trab_lock['selection_cases'],
        timing_cases=trab_lock['timing_cases'],
        brats_nested_sequences=['t1','t1ce','t2','flair'],
        pilot={'trabit':trab_lock['selection_cases'][0],
               'brats':domain_lock['plan']['selection']['brats'][0],
               'ixi':domain_lock['plan']['selection']['ixi'][0]})
    path = STUDY/'manifests/case_manifests.json'
    write(path, payload, immutable=True)
    return payload


def official_audit():
    trab = read(TRABIT/'protocol.json')
    domains = read(DOMAINS/'frozen-test-protocol.json')
    for base, files in [(TRABIT,trab['files']),(DOMAINS,domains['sources'])]:
        for name, expected in files.items():
            if digest(base/name) != expected:
                raise ValueError(f'Frozen source identity mismatch: {base/name}')
    profile = read(TRABIT_M2/'selected-profile.json')
    assert digest(TRABIT_M2/profile['checkpoint']) == profile['checkpoint_sha256'] == trab['m2_sha256']
    assert digest(PREVIOUS/'range.dll') == trab['range_sha256']
    for config in domains['datasets'].values():
        for sha, asset in config['resources'].items():
            path = Path(asset['path'])
            assert digest(path) == sha and path.stat().st_size == asset['bytes']
    rows = read(DOMAINS/'test-volumes.json')
    assert all(row['exact'] for row in rows)
    assert Counter(row['dataset'] for row in rows) == {'brats':500,'ixi':234}
    paired = set(domain.partitions()['ixi']['test'])
    supplementary = [row for row in rows if row['dataset']=='ixi' and row['case'] not in paired]
    assert len(supplementary)==2 and len(paired)==116
    trab_results = read(TRABIT/'official-results.json')
    assert len(trab_results['cases'])==30 and all(r['gpu_decoded_gpu_exact'] for r in trab_results['cases'])
    return dict(trabit=trab_results['summary'],domains=read(DOMAINS/'test-summary.json'),
                domains_selection=domains['selection'],supplementary=supplementary,
                trabit_checkpoint=profile['checkpoint'],trabit_width=profile['width'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit',action='store_true')
    args = parser.parse_args()
    print(json.dumps(freeze_cases()['test']))
    if args.audit:
        write(STUDY/'reproducibility/frozen_source_audit.json',official_audit())
