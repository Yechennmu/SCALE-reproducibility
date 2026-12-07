"""Select using physical development streams and freeze both datasets before opening test cases."""
from eval_case import *
from baseline import baseline,run_baselines
from data import MODES
from train import train,STEPS
import subprocess,sys,time

DATASETS=tuple(MODES)
def confirmation(ds):
    rank=lambda c:digest(('brats-ixi-round3-confirm-42:'+c).encode())
    remaining=set(partitions()[ds]['validation'])-set(panel(ds))
    if ds=='ixi':return [min((c for c in remaining if c.split('-')[1]==s),key=rank) for s in ('Guys','HH','IOP')]
    return sorted(remaining,key=rank)[:3]
def stage(name):save(WORK/'stage.json',dict(stage=name,time=time.strftime('%Y-%m-%d %H:%M:%S')))
def check_source():
    for name,h in read(ROUND/'protocol.json')['files'].items():
        if digest((ROUND/name).read_bytes())!=h:raise ValueError(f'Frozen TRABIT source changed {name}')
def evaluate(ds,case_ids,arms,**kwargs):
    return run_cases([(ds,c,a) for a in arms for c in case_ids],**kwargs)
def rates(ds,ids,arm):
    rows=[read(folder(ds,c,arm)/'cuda-cuda.json') for c in ids]
    return {m:sum(r['encoded'][m]['bytes'] for r in rows) for m in MODES[ds]}
def needs(ds,ids,arm,mods):
    gaps=[];jxl=0;selected=0
    for c in ids:
        row=read(folder(ds,c,arm)/'cuda-cuda.json')
        v=sum(row['encoded'][m]['bytes'] for m in mods)
        b=sum(read(WORK/'jpegxl'/ds/c/(m+'.json'))['bytes'] for m in mods)
        gaps.append(v>b);jxl+=b;selected+=v
    return selected>jxl*1.01 and sum(gaps)>len(ids)//2
def main():
    check_source()
    protocol=dict(selection={d:panel(d) for d in DATASETS},confirmation={d:confirmation(d) for d in DATASETS},
                  selection_rule='Minimum total physical bytes on the predefined three paired complete development cases. On request, compare IXI joint M2 and calibrator fine-tuning against the best frozen-M2 version regardless of the JPEG XL gap. Confirm both IXI versions on three other subjects. BraTS retains the best frozen-backbone model.',
                  joint_finetune={'datasets':['ixi'],'seed':42,'updates':4800,'m2_lr':3e-6,'calibrator_lr':1e-5,
                                  'paired_and_standalone':True,'training_subjects':404},
                  checkpoint_steps=STEPS,seed=42,brats_split_sha=digest(BRASPLIT.read_bytes()),
                  ixi_split_sha=digest((IXI/'predeclared_split.json').read_bytes()),
                  test_volumes={d:len(jobs(d,'test')) for d in DATASETS})
    save(HERE/'development-plan.json',protocol)
    # The initial independent job uses these same source arm records.
    stage('development zero-shot')
    for ds in DATASETS:
        evaluate(ds,panel(ds),['source','zero'])
    stage('frozen-backbone training')
    for ds in DATASETS:
        if not all((HERE/f'{ds}-cal{s}.json').exists() for s in STEPS):train(ds)
    stage('development complete-stream selection')
    choices={}
    for ds in DATASETS:
        ids=panel(ds);arms=['zero',*[f'cal{s}' for s in STEPS]]
        evaluate(ds,ids,arms)
        run_baselines([(ds,c,m) for c in ids for m in MODES[ds]])
        scores={a:sum(rates(ds,ids,a).values()) for a in arms}
        best=min(scores,key=scores.get)
        joint=needs(ds,ids,best,MODES[ds])
        t1ce=ds=='brats' and needs(ds,ids,best,['t1ce'])
        confirmation_arms=[best]
        if ds=='ixi':
            from joint import train_joint
            stage('IXI joint M2 and calibrator training')
            name=train_joint(ds,best,MODES[ds])
            stage('IXI joint complete-stream comparison')
            evaluate(ds,ids,[name]);scores[name]=sum(rates(ds,ids,name).values())
            confirmation_arms.append(name)
        best=min(scores,key=scores.get)
        choices[ds]=dict(arm=best,scores=scores,zero_shot=scores['zero'],source_zero=sum(rates(ds,ids,'source').values()),
                         joint_trigger=joint,t1ce_trigger=t1ce,joint_requested=ds=='ixi',
                         confirmation_arms=confirmation_arms)
        save(HERE/'selection.json',choices)
    stage('development validation and CPU GPU cross decode')
    for ds in ('ixi','brats'):
        row=choices[ds]
        arm=row['arm']; confirm=confirmation(ds)
        evaluate(ds,confirm,row['confirmation_arms'])
        run_baselines([(ds,c,m) for c in confirm for m in MODES[ds]])
        case=confirm[0]
        evaluate(ds,[case],[arm],ed='cuda',dd='cpu',workers=1)
        evaluate(ds,[case],[arm],ed='cpu',dd='cuda',workers=1)
        if ds=='ixi':
            # The non-paired test acquisition uses two standalone M2 checkpoints.
            # Exercise both paths on a development subject before final freeze.
            import standalone_canary
            standalone_canary.check(ds,case,arm)
    from summarize import freeze,report
    freeze(choices,protocol)
    stage('frozen test')
    queue=[]
    for ds in DATASETS:
        ids=list(dict.fromkeys(c for _,c,_ in jobs(ds,'test')))
        queue.append([(ds,c,choices[ds]['arm']) for c in ids])
    from itertools import zip_longest
    mixed=[x for pair in zip_longest(*queue) for x in pair if x is not None]
    run_cases(mixed)
    stage('paired JPEG XL')
    run_baselines([v for d in DATASETS for v in jobs(d,'test')])
    stage('audit')
    report();stage('complete')
if __name__=='__main__':main()
