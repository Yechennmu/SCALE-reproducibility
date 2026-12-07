"""Freeze validation selection and run independent full-volume decoding plus matched device timing."""
import json
import sys
import hashlib
import subprocess
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from statistics import mean
from volume_codec import HERE,WORK,pilot,PROFILE,CHECKPOINT,PREV,torch

old_lock=pilot.read_json(PREV/'protocol.json')
baseline=pilot.read_json(PREV/'official-results.json')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def freeze():
    paths=sorted(HERE.glob('validation-*.json'))
    trials={}
    for path in paths:
        for r in pilot.read_json(path):
            if 'config' in r:
                trials.setdefault(r['label'],[]).append(r)
    ranks={}
    for name,rows in trials.items():
        if sorted(r['scan'] for r in rows)!=sorted(old_lock['selection_cases']):
            raise ValueError('Incomplete candidate')
        ranks[name]=sum(r['bytes'] for r in rows)*8/sum(r['voxels'] for r in rows)
    winner=min(ranks,key=ranks.get)
    cfg=trials[winner][0]['config']
    split=pilot.read_json(pilot.CACHE/'split.json')
    scans=split['test']
    if sorted(scans)!=sorted(old_lock['official']) or set(scans)&set(split['train']+split['validation']):
        raise ValueError('Split mismatch')
    bench=sorted(scans,key=lambda s:hashlib.sha256(f'TRABIT-gpu-timing-v1:{s}'.encode()).digest())[:3]
    source_files=['volume_codec.py','native.py','calibrator.py','run_codec.py','slices.py','stencil.dll','stencil.cpp',cfg['calibrator']]
    lock=dict(config=cfg,selection=winner,validation_bpv=ranks,selection_cases=old_lock['selection_cases'],
              official=scans,protected_validation=old_lock['protected_validation'],timing_cases=bench,
              timing_rule='first three official IDs by SHA-256 of TRABIT-gpu-timing-v1:<scan>',
              timing='one codec process at a time, 2 torch CPU threads, warmed models, file I/O excluded',
              target=1.85,split_sha256=digest(pilot.CACHE/'split.json'),files={f:digest(HERE/f) for f in source_files},
              previous_results_sha256=digest(PREV/'official-results.json'),m2_sha256=digest(CHECKPOINT),
              range_sha256=digest(PREV/'range.dll'),torch=torch.__version__,gpu=torch.cuda.get_device_name(0))
    path=HERE/'protocol.json'
    if path.exists() and pilot.read_json(path)!=lock: raise ValueError('Frozen run differs')
    pilot.save_json(path,lock)
    return lock

gpu_slots=threading.Semaphore(3)
cpu_slots=threading.Semaphore(4)
def run_codec(scan,partition,operation,device,stream,expected,key,protocol_hash,solo=False):
    folder=WORK/partition/str(scan)
    folder.mkdir(parents=True,exist_ok=True)
    log=folder/(key+'.json')
    proof=folder/(key+'.proof.json')
    if proof.exists() and log.exists() and stream.exists():
        old=pilot.read_json(proof)
        r=pilot.read_json(log)
        if old['protocol']==protocol_hash and r['voxel_sha256']==expected and r['stream_sha256']==digest(stream):
            return r
    cmd=[sys.executable,'-B',str(HERE/'run_codec.py'),operation,'--device',device,'--expected',expected,'--timing',str(log)]
    if operation=='encode':
        cmd+=['--input',str(pilot.CACHE/f'{scan:08d}.npy'),'--output',str(stream)]
    else:
        cmd+=['--input',str(stream)]
    with (gpu_slots if device=='cuda' else cpu_slots):
        child=subprocess.run(cmd,capture_output=True,text=True)
    if child.returncode: raise RuntimeError(f'{scan}/{key}: {child.stderr}')
    r=pilot.read_json(log)
    if (r['shape']!=[176,208,176] or r['dtype']!='<i2' or r['voxel_sha256']!=expected or
            r['stream_sha256']!=digest(stream) or r['stream_bytes']!=stream.stat().st_size): raise ValueError('Audit mismatch')
    pilot.save_json(proof,dict(protocol=protocol_hash))
    return r

def evaluate(scan,partition,expected,ph,solo):
    folder=WORK/partition/str(scan)
    gpu_stream=folder/'gpu.stream'
    cpu_stream=folder/'cpu.stream'
    gpu_enc=run_codec(scan,partition,'encode','cuda',gpu_stream,expected,'gpu_encode',ph)
    gpu_dec=run_codec(scan,partition,'decode','cuda',gpu_stream,expected,'gpu_decode_gpu',ph)
    row=dict(scan=scan,source_sha256=expected,voxels=gpu_enc['voxels'],bytes=gpu_enc['stream_bytes'],
             bpv=8*gpu_enc['stream_bytes']/gpu_enc['voxels'],gpu_decoded_gpu_exact=gpu_dec['voxel_sha256']==expected,
             stream_sha256=gpu_enc['stream_sha256'])
    if solo:
        cpu_dec=run_codec(scan,partition,'decode','cpu',gpu_stream,expected,'cpu_decode_gpu',ph)
        cpu_enc=run_codec(scan,partition,'encode','cpu',cpu_stream,expected,'cpu_encode',ph)
        cross=run_codec(scan,partition,'decode','cuda',cpu_stream,expected,'gpu_decode_cpu',ph)
        row.update(timing=dict(cpu_encode=cpu_enc,cpu_decode=cpu_dec,gpu_encode=gpu_enc,gpu_decode=gpu_dec),
                   gpu_decoded_cpu_exact=cross['voxel_sha256']==expected)
    pilot.save_json(folder/'result.json',row)
    print(partition,scan,round(row['bpv'],6),'solo' if solo else '',flush=True)
    return row

def main():
    lock=freeze()
    ph=digest(HERE/'protocol.json')
    manifest={group:pilot.read_json(pilot.CACHE/file) for group,file in
              [('official','test-data.json'),('protected_validation','train-data.json')]}
    def one(pair):
        g,s=pair
        return evaluate(s,g,manifest[g][str(s)]['voxels_zyx_sha256'],ph,g=='official' and s in lock['timing_cases'])
    # Carry out the paired timing before batch processing so contention is controlled.
    for s in lock['timing_cases']:
        one(('official',s))
    queue=[('official',s) for s in lock['official'] if s not in lock['timing_cases']]
    queue.extend(('protected_validation',s) for s in lock['protected_validation'])
    with ThreadPoolExecutor(6) as pool:
        for f in as_completed([pool.submit(one,t) for t in queue]): f.result()
    resources={str(p.name):p.stat().st_size for p in [CHECKPOINT,HERE/lock['config']['calibrator'],PREV/'range.dll',HERE/'stencil.dll']}
    old={r['scan_id']:r for r in baseline['cases']}
    jxl={r['scan_id']:r['methods']['jpegxl'] for r in pilot.read_json(pilot.HERE/'official-results.json')['cases']}
    for g in ('official','protected_validation'):
        rows=[pilot.read_json(WORK/g/str(s)/'result.json') for s in lock[g]]
        total=sum(r['bytes'] for r in rows);vox=sum(r['voxels'] for r in rows)
        summary=dict(bytes=total,voxels=vox,bpv=8*total/vox,bpv_with_resources=8*(total+sum(resources.values()))/vox,
                     exact=sum(r['gpu_decoded_gpu_exact'] for r in rows),below_target=sum(r['bpv']<1.85 for r in rows))
        if g=='official':
            if any(old[r['scan']]['source_sha256']!=r['source_sha256'] for r in rows): raise ValueError('Baseline pairing mismatch')
            summary.update(saved_vs_previous=baseline['summary']['extended']['bytes']-total,
                           wins_vs_previous=sum(r['bytes']<old[r['scan']]['methods']['extended']['bytes'] for r in rows),
                           saved_vs_jxl=sum(jxl[r['scan']]['bytes'] for r in rows)-total)
            timed=[r['timing'] for r in rows if 'timing' in r]
            timing={key:{metric:mean(t[key][metric] for t in timed) for metric in ['seconds','model_seconds','m2_seconds','calibration_seconds']}
                    for key in timed[0]}
            pilot.save_json(HERE/'timing.json',dict(cases=lock['timing_cases'],mean_seconds=timing))
        pilot.save_json(HERE/(g+'-results.json'),dict(protocol_sha256=ph,summary=summary,resources=resources,cases=rows))
        print(g,summary,flush=True)
if __name__=='__main__':main()
