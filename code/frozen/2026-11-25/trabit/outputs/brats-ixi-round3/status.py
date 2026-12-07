"""Count independent decode proofs against the frozen subject splits."""
from data import *
def status():
    state=read(WORK/'stage.json') if (WORK/'stage.json').exists() else {}
    out=dict(state=state,development={},test={})
    for ds in MODES:
        test={c for d,c,m in jobs(ds,'test')}
        base=WORK/'cases'/ds
        dev={}
        tested={}
        for arm in sorted(base.glob('*')):
            for d in arm.glob('*/cuda-cuda.json'):
                r=read(d)
                if not r['exact']:continue
                if r['case'] in test:
                    tested[r['case']]=r
                else:
                    dev.setdefault(arm.name,[]).append(r)
        def count(rows):
            rows=list(rows);vox=sum(x['voxels'] for x in rows)
            return dict(cases=len(rows),volumes=sum(len(x['encoded']) for x in rows),bpv=8*sum(x['bytes'] for x in rows)/vox if vox else None)
        out['development'][ds]={k:count(v) for k,v in dev.items()}
        out['test'][ds]=dict(**count(tested.values()),target_volumes=len(jobs(ds,'test')))
    return out
if __name__=='__main__':print(json.dumps(status(),indent=2))
