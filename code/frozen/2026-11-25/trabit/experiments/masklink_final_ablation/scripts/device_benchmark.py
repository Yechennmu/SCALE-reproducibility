"""Measure frozen TRABIT device compatibility without writing into the official archive."""
import csv
import os
import platform
import subprocess
from time import perf_counter,sleep

import psutil
from study_inputs import *


def measured(command):
    begin=perf_counter()
    with subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True) as proc:
        peak=0
        handle=psutil.Process(proc.pid)
        while proc.poll() is None:
            rss=0
            try:
                for p in [handle,*handle.children(recursive=True)]:
                    rss+=p.memory_info().rss
            except psutil.Error:
                pass
            peak=max(peak,rss)
            sleep(.075)
        errors=proc.stderr.read()
        if proc.returncode:
            raise RuntimeError(errors)
    return perf_counter()-begin,peak


def main():
    protocol=read(TRABIT/'protocol.json')
    expected=read(CACHE/'test-data.json')
    runs=STUDY/'bitstreams/device_benchmark'
    rows=[]
    for case in protocol['timing_cases']:
        out=runs/str(case)
        out.mkdir(parents=True,exist_ok=True)
        identity=expected[str(case)]['voxels_zyx_sha256']
        cmd=[sys.executable,'-B',str(TRABIT/'run_codec.py')]
        hashes={}
        for enc_device in ('cpu','cuda'):
            stream=out/(enc_device+'.stream')
            seq=[('encode',enc_device, CACHE/f'{case:08d}.npy',stream),
                 ('decode','cpu',stream,None),('decode','cuda',stream,None)]
            for operation,device,source,dest in seq:
                tag=f'{enc_device}-{operation}-{device}'
                diagnostics=out/(tag+'.json')
                recovery=out/(tag+'.proof.json')
                if recovery.exists():
                    row=read(recovery)
                    assert row['stream_sha256']==digest(stream)
                else:
                    command=[*cmd,operation,'--device',device,'--input',str(source),'--expected',identity,
                             '--timing',str(diagnostics)]
                    if dest is not None:
                        command+=['--output',str(dest)]
                    wall,peak=measured(command)
                    row=dict(case=case,encode_device=enc_device,tag=tag,process_wall_seconds=wall,
                             peak_process_tree_rss_bytes=peak,**read(diagnostics))
                    assert row['stream_sha256']==digest(stream) and row['voxel_sha256']==identity
                    write(recovery,row)
                rows.append(row)
                print('verified',case,tag,row['seconds'],flush=True)
            hashes[enc_device]=digest(stream)
        write(out/'cpu_gpu_agreement.json',dict(case=case,source_hash=identity,streams=hashes,
                                               equal=hashes['cpu']==hashes['cuda']))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (STUDY/'tables/device_compatibility_and_timing.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write(STUDY/'reproducibility/device_benchmark.json',dict(cpu=platform.processor(),os=platform.platform(),
             ram_bytes=psutil.virtual_memory().total,torch=protocol['torch'],gpu=protocol['gpu'],threads=2,
             process_concurrency=1,core_seconds='Warmed codec call. File I/O, model load, process start and discarded output I/O are outside this timer.',
             wall_seconds='Single child from launch to process exit, including runtime startup and stream read/write.',
             peak_gpu_mib='PyTorch allocator peak, excluding driver and other process resources.'))


if __name__=='__main__':
    main()
