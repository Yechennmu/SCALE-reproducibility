"""Frozen subject partitions and unscaled, native-order intensity volumes."""
from pathlib import Path
import csv, json, gzip, hashlib, os
for _key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_key]="1"
from functools import lru_cache
import numpy as np
import nibabel as nib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ROUND=HERE.parent/'trabit-masklink-round3'
WORK=ROOT/'work/brats-ixi-round3'
IXI=Path('C:/Users/chenye/Documents/Codex/2026-11-25/ni-s/outputs/tmi-final/experiment_results/ixi-full-cohort')
BRA=Path('D:/chenye/brats2021')
BRASPLIT=Path('D:/chenye/medlossless/medlossless/split_frozen_mri.csv')
MODES={'brats':['t1','t1ce','t2','flair'],'ixi':['T2','PD']}
def digest(data):return hashlib.sha256(data).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8')
    tmp.replace(path)
@lru_cache(None)
def partitions():
    b={p:[] for p in ('train','validation','test')}
    with BRASPLIT.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            b[{'val':'validation'}.get(r['split'],r['split'])].append(r['case_id'])
    i=read(IXI/'predeclared_split.json')
    result={'brats':b,'ixi':{p:i[p] for p in b}}
    for data in result.values():
        a,v,t=(set(data[k]) for k in b)
        if a&v or a&t or v&t:raise ValueError('Subject leakage')
    if list(map(len,b.values()))!=[1001,125,125] or list(map(len,result['ixi'].values()))!=[404,57,116]:
        raise ValueError('Unexpected cohort')
    return result
def jobs(dataset,partition):
    cases=partitions()[dataset][partition]
    pairs=[(dataset,c,m) for c in cases for m in MODES[dataset]]
    if dataset=='ixi' and partition=='test':
        i=read(IXI/'predeclared_split.json')
        pairs+= [(dataset,c,m) for m in MODES[dataset] for c in i['standalone'][m]['test'] if c not in cases]
    return pairs
@lru_cache(None)
def archive(mode):
    index=read(IXI/f'archive_{mode}.json')
    return Path(index['path']),{r['case']:r for r in index['members'] if r.get('inventory_status')=='volume'}
def load_volume(dataset,case,mode):
    if dataset=='brats':
        path=BRA/f'{case}_{mode}.nii.gz'
        img=nib.load(path)
        return np.ascontiguousarray(img.dataobj.get_unscaled().T)
    path,members=archive(mode)
    r=members[case]
    with path.open('rb') as f:
        f.seek(r['offset']);b=f.read(r['bytes'])
    if digest(b)!=r['compressed_sha256']:raise ValueError('Archive member differs')
    raw=gzip.decompress(b)
    view=memoryview(raw)[r['data_offset']:r['data_offset']+r['raw_storage_bytes']]
    if digest(view)!=r['raw_storage_sha256']:raise ValueError('Native voxels differ')
    return np.frombuffer(view,dtype=r['dtype']).reshape(r['shape_xyz'][::-1])
def proxy(a):
    if a.dtype==np.dtype('<i2'): return a
    if a.dtype!=np.dtype('<f4'):raise ValueError(f'Unsupported stored dtype {a.dtype}')
    q=np.nan_to_num(a,nan=0.,posinf=32767.,neginf=-32768.)
    return np.rint(q).clip(-32768,32767).astype('<i2')
