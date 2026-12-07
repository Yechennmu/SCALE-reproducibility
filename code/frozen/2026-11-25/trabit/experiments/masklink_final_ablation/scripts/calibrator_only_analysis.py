"""Audit the input dependency and compare the four TRABIT architecture arms."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import csv
import json

from study_inputs import *
import numpy as np

TABLES=STUDY/'tables'
SIGNS={
    'A5_to_A3':{'A5':1,'A3':-1},
    'dual_head_interaction':{'B10':1,'B01':1,'B00':-1,'B11':-1},
}


def reread_original_csv():
    path=TABLES/'ablation_A_per_case.csv'
    with path.open(encoding='utf-8',newline='') as file:
        records=list(csv.DictReader(file))
    with (TABLES/'ablation_B_per_case.csv').open(encoding='utf-8',newline='') as file:
        records.extend(csv.DictReader(file))
    lock=freeze_cases()
    cases=sorted(map(str,lock['test']['trabit']))
    raw={(row['config'],row['case']):(int(row['bytes']),int(row['voxels'])) for row in records}
    values=[]
    for label,weights in SIGNS.items():
        deltas=[];voxels=[]
        for case in cases:
            matrix={arm:raw[arm,case] for arm in weights}
            nn={n for _,n in matrix.values()}
            if len(nn)!=1:
                raise ValueError('Unpaired voxel counts in the original tables')
            deltas.append(sum(coef*matrix[arm][0] for arm,coef in weights.items()))
            voxels.append(nn.pop())
        d,n=np.array(deltas),np.array(voxels)
        rng=np.random.default_rng(lock['bootstrap_seed'])
        selections=rng.integers(len(cases),size=(lock['bootstrap_draws'],len(cases)))
        resampled=8*d[selections].sum(1)/n[selections].sum(1)
        lo,hi=np.quantile(resampled,[.025,.975])
        values.append(dict(contrast=label,subjects=len(cases),delta_bytes=int(d.sum()),
                           delta_bpv=float(8*d.sum()/n.sum()),weighted_ci_low=float(lo),
                           weighted_ci_high=float(hi),positive=int((d>0).sum()),
                           negative=int((d<0).sum())))
    write(STUDY/'results/calibrator_only_original_contrast_audit.json',
          dict(files={p.name:digest(p) for p in (path,TABLES/'ablation_B_per_case.csv')},results=values))
    return values


def cache_free_assessment(cases):
    path=TABLES/'calibrator_only_timing.csv'
    if not path.exists():
        return {}
    with path.open(encoding='utf-8',newline='') as f:
        groups=defaultdict(dict)
        for row in csv.DictReader(f):
            groups[row['config']][int(row['case'])]=row
    return {tag:{'encode_seconds':mean(float(r['encode_seconds']) for r in values.values()),
                 'decode_seconds':mean(float(r['decode_seconds']) for r in values.values())}
            for tag,values in groups.items() if set(values)==set(cases)}


def main():
    values=reread_original_csv()
    print(json.dumps(values,indent=2))
    cases=freeze_cases()['test']['trabit']
    timings=cache_free_assessment(cases)
    path=TABLES/'all_physical_rates.csv'
    with path.open(encoding='utf-8',newline='') as file:
        rows={r['config']:r for r in csv.DictReader(file) if r['sequences']=='0'}
    params={'A5':0,'A3':198274,'A6':213602,'A4':411876,'E3':412149}
    results=[]
    for arm,params_ in params.items():
        row=rows.get(arm)
        if row is None or int(row['cases'])!=len(cases):
            continue
        if int(row['parameters'])!=params_:
            raise ValueError(f'Unexpected model size for {arm}')
        results.append(dict(config=arm,subjects=len(cases),parameters=params_,
                         stream_bpv=row['bpv'],model_resources_bpv=row['level2_bpv'],
                         with_native_dll_bpv=row['level3_incremental_bpv'],
                         physical_bytes=row['bytes'],model_resource_bytes=row['level2_resources'],
                         adaptation_bytes_per_case=row['adaptation_raw_bytes_per_case'],
                         **timings.get(arm,dict(encode_seconds=None,decode_seconds=None))))
    if results:
        with (TABLES/'calibrator_only_comparison.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)


if __name__=='__main__':
    main()
