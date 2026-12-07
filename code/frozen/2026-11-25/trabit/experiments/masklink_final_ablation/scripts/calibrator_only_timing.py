"""Matched GPU service times for the locked TRABIT architecture comparison."""
from run_study import *
from collections import defaultdict
import csv

ARM_ORDER=('A5','A3','A6','A4','E3')


def warm_device():
    initialize_process()
    torch.empty(1,device='cuda')
    torch.cuda.synchronize()


def timed_encode(case,arm,expected):
    a,_=load_file('trabit',case,'T1')
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=perf_counter()
    net=Predictor(CONF[arm],'T1','cuda',{},None)
    data,_,_,_=encode(a,net,'T1')
    torch.cuda.synchronize()
    seconds=perf_counter()-start
    if sha_bytes(data)!=expected:
        raise ValueError('Timing encode differs from the verified experiment')
    return seconds,torch.cuda.max_memory_allocated()


def timed_decode(path,expected):
    data=Path(path).read_bytes()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=perf_counter()
    a,_=decode(data,'cuda',{})
    torch.cuda.synchronize()
    seconds=perf_counter()-start
    if hashes(a)!=expected:
        raise ValueError('Timing decode differs from verified source')
    return seconds,torch.cuda.max_memory_allocated()


def main():
    manifest=freeze_cases()
    cases=manifest['test']['trabit']
    tests={(case,arm):read(path_for('test',arm,case,0)) for case in cases for arm in ARM_ORDER}
    with ProcessPoolExecutor(1,initializer=warm_device) as enc, ProcessPoolExecutor(1,initializer=warm_device) as dec:
        for i,case in enumerate(cases):
            for arm in (*ARM_ORDER[i%len(ARM_ORDER):],*ARM_ORDER[:i%len(ARM_ORDER)]):
                cache=STUDY/'results/architecture_timing'/arm/f'{case}.json'
                test=tests[case,arm]
                stream=test['streams'][0]
                if cache.exists():
                    assert read(cache)['stream_sha256']==stream['sha256']
                    continue
                e,ev=enc.submit(timed_encode,case,arm,stream['sha256']).result()
                d,dv=dec.submit(timed_decode,stream['path'],test['expected']['T1']).result()
                row=dict(case=case,config=arm,encode_seconds=e,decode_seconds=d,encode_peak_allocated=ev,
                         decode_peak_allocated=dv,stream_sha256=stream['sha256'])
                write(cache,row)
                print('timed',arm,case,round(e,3),round(d,3),flush=True)
    rows=[read(p) for p in sorted((STUDY/'results/architecture_timing').glob('*/*.json'))]
    with (STUDY/'tables/calibrator_only_timing.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
