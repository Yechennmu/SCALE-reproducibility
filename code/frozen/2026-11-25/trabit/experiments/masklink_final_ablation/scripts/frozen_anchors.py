"""Check that matched containers preserve the frozen predictor and entropy payloads."""
from run_study import *


def packets(body):
    r=Reader(unwrap_brotli(body))
    parts=[]
    while r.at<len(r.b):
        parts.append(bytes(r.packet()))
    return parts


def payloads(path,ds,experimental):
    data=path.read_bytes()
    if experimental:
        top=Reader(data[len(MAGIC):])
        top.packet()
        top.packet()
        return packets(top.b[top.at:]),len(data)
    if ds=='trabit':
        assert data.startswith(vc.MAGIC)
        return packets(data[len(vc.MAGIC):]),len(data)
    assert data.startswith(domain_codec.MAGIC)
    top=Reader(data[len(domain_codec.MAGIC):])
    for _ in range(3):
        top.packet()
    assert bytes(top.b[top.at:top.at+len(vc.MAGIC)])==vc.MAGIC
    return packets(top.b[top.at+len(vc.MAGIC):]),len(data)


def compare(observed,archived,ds):
    a,a_size=payloads(observed,ds,True)
    b,b_size=payloads(archived,ds,False)
    z=json.loads(a[0])['shape'][0]
    same_count=len(a)==len(b)
    return dict(observed=str(observed),archived=str(archived),experimental_bytes=a_size,
                frozen_bytes=b_size,difference_bytes=a_size-b_size,coefficient_bytes_equal=a[1]==b[1],
                coarse_packets_equal=a[2:2+z]==b[2:2+z],frame_count_equal=same_count,
                entropy_packets_equal=same_count and a[3+z::2]==b[3+z::2])


def run():
    manifest=freeze_cases()
    pilot=manifest['pilot']['trabit']
    rows=[]
    for scope,tag in [('pilot','A4'),('test','A4'),('test','D-frozen'),('test','C-final')]:
        for f in sorted((STUDY/'results'/scope/tag).glob('*.json')):
            result=read(f)
            ds=result['dataset']
            case=result['case']
            for data,mode in zip(result['streams'],SERIES[ds]):
                if ds=='trabit':
                    prior=(ROOT/'work/trabit-masklink-round3'/f'phase-final-{pilot}.stream' if scope=='pilot'
                           else ROOT/'work/trabit-masklink-round3/official'/str(case)/'gpu.stream')
                else:
                    prior=ROOT/'work/brats-ixi-round3/cases'/ds/result['config']['arm']/case/(mode+'.cuda.stream')
                try:
                    check=compare(Path(data['path']),prior,ds)
                except FileNotFoundError:
                    continue
                rows.append(dict(dataset=ds,scope=scope,tag=tag,case=case,mode=mode,**check))
    write(STUDY/'results/frozen_payload_alignment.json',rows)
    print('Compared',len(rows),'frozen anchors; entropy-packet matches',
          sum(r['entropy_packets_equal'] for r in rows),flush=True)


if __name__=='__main__':
    run()
