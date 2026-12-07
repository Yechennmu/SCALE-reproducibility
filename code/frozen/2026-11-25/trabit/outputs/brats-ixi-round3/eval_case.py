"""Paired complete-volume coding. The decode worker reads only checkpoints and streams."""
from data import *
from adapter import Network,config,encode,decode,vc,ref_names
from time import perf_counter
import os
def folder(ds,case,arm):return WORK/'cases'/ds/arm/case
def atomic_bytes(path,b):
    t=path.with_suffix('.part')
    t.write_bytes(b);t.replace(path)
def modes(ds,case):
    if ds=='ixi' and case in read(IXI/'predeclared_split.json')['standalone_extension']['test']:
        return [(m,True) for m in MODES[ds]]
    return [(m,False) for m in MODES[ds]]
def model_identity(ds,arm,mode,single,device,refs):
    cfg,cal=config(ds,arm)
    n=Network(device,ds,mode,arm,single,refs,cal)
    n.load_calibrator(cfg)
    return n,cfg
def encode_case(item):
    ds,case,arm,device=item
    directory=folder(ds,case,arm)
    directory.mkdir(parents=True,exist_ok=True)
    refs={}; records={}
    for mode,single in modes(ds,case):
        a=load_volume(ds,case,mode)
        n,cfg=model_identity(ds,arm,mode,single,device,refs)
        spool=directory/(mode+'.'+device+'.stream')
        log=spool.with_suffix('.encode.json')
        q=proxy(a);sh=digest(a);refs[mode]=q
        if log.exists() and spool.exists():
            old=read(log)
            if old['source_sha']==sh and old['m2_sha']==n.m2_sha and old['cal_sha']==cfg['calibrator_sha256'] and old['sha']==digest(spool.read_bytes()):
                records[mode]=old
                continue
        start=perf_counter()
        b,mb,fb=encode(a,n,cfg,ds,mode,single)
        seconds=perf_counter()-start
        atomic_bytes(spool,b)
        r=dict(case=case,modality=mode,source_sha=sh,dtype=a.dtype.str,shape=a.shape,voxels=a.size,bytes=len(b),sha=digest(b),
               seconds=seconds,mask_bytes=mb,float_residual_bytes=fb,device=device,m2_sha=n.m2_sha,
               cal_sha=cfg['calibrator_sha256'],references=n.ref_names,weight=str(n.weight))
        save(log,r);records[mode]=r
        print('encoded',ds,arm,case,mode,round(8*len(b)/a.size,4),flush=True)
    return records
def decode_case(item):
    ds,case,arm,encdevice,device=item
    directory=folder(ds,case,arm);refs={};records={}
    for mode,single in modes(ds,case):
        spool=directory/(mode+'.'+encdevice+'.stream')
        b=spool.read_bytes()
        n,cfg=model_identity(ds,arm,mode,single,device,refs)
        start=perf_counter()
        a,q=decode(b,n,cfg)
        r=dict(voxels_sha=digest(a),dtype=a.dtype.str,shape=list(a.shape),sha=digest(b),seconds=perf_counter()-start,device=device)
        refs[mode]=q;records[mode]=r
    return records
def prove(item,enc,dec,src_device,device):
    ds,case,arm=item
    for m in enc:
        a,r=enc[m],dec[m]
        if (a['source_sha'],a['sha'],a['dtype'],list(a['shape']))!=(r['voxels_sha'],r['sha'],r['dtype'],r['shape']):
            raise ValueError(f'{case}/{m} {src_device}->{device} reconstruction mismatch')
    result=dict(dataset=ds,case=case,arm=arm,encoded=enc,decoded=dec,encode_device=src_device,decode_device=device,
                bytes=sum(r['bytes'] for r in enc.values()),voxels=sum(r['voxels'] for r in enc.values()),exact=True)
    save(folder(*item)/(src_device+'-'+device+'.json'),result)
    print('verified',ds,arm,case,src_device+'->'+device,round(8*result['bytes']/result['voxels'],5),flush=True)
    return result
def cached(item,ed,dd):
    file=folder(*item)/(ed+'-'+dd+'.json')
    if not file.exists(): return None
    rec=read(file)
    for m,r in rec['encoded'].items():
        path=file.parent/(m+'.'+ed+'.stream')
        if not path.exists() or path.stat().st_size!=r['bytes'] or digest(path.read_bytes())!=r['sha']:return None
    return rec if rec['exact'] else None
def initialize():vc.pilot.initialize()

def run_cases(items,ed='cuda',dd='cuda',workers=2):
    from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
    rows=[];todo=[]
    for item in items:
        r=cached(item,ed,dd)
        if r:rows.append(r)
        else:todo.append(item)
    active={};cursor=iter(todo)
    with ProcessPoolExecutor(workers,initializer=initialize) as encpool,ProcessPoolExecutor(workers,initializer=initialize) as decpool:
        def submit():
            item=next(cursor,None)
            if item:active[encpool.submit(encode_case,(*item,ed))]=(item,None)
        for _ in range(workers):submit()
        while active:
            for f in wait(list(active),return_when=FIRST_COMPLETED)[0]:
                item,encoded=active.pop(f)
                if encoded is None:
                    encoded=f.result()
                    active[decpool.submit(decode_case,(*item,ed,dd))]=(item,encoded)
                    submit()
                else:rows.append(prove(item,encoded,f.result(),ed,dd))
    return rows
def panel(ds):
    cases=partitions()[ds]['validation']
    rank=lambda c:digest(('brats-ixi-round3-dev-42:'+c).encode())
    if ds=='ixi':
        return [min((c for c in cases if c.split('-')[1]==site),key=rank) for site in ('Guys','HH','IOP')]
    return sorted(cases,key=rank)[:3]
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('arm');p.add_argument('datasets',nargs='+')
    a=p.parse_args()
    run_cases([(ds,c,a.arm) for ds in a.datasets for c in panel(ds)])
