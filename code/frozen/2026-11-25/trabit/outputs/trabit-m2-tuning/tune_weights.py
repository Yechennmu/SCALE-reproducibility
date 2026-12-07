"""Continue training the fixed TRABIT M2 network with numeric hyperparameters only."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'trabit-m2-search'), str(HERE.parent / 'trabit-m2')]
from prepare_trabit import save_json
from train_trabit import SEED, active_layers, phase_sample, run_prediction, volume


def sample(cache, item, profile):
    from entropy_geometry import rice_indexes

    scan, layer, level, stage = item
    base = phase_sample(cache, item, components=True)
    if base is None:
        return None
    step = 1 << level
    source = volume(cache, scan)
    known = np.where(base[1], source[layer, ::step, ::step], 0)
    previous = source[layer-1] if layer else None
    group = 'mixed' if layer else 'reset'
    indexes = rice_indexes(known, previous, base[2], stage, level, profile[f'rice_{group}']['phases'],
                           profile[f'geometry_{group}'])
    return (*base[:-1], indexes)


def schedule(cache, cases, steps, sampling):
    rng = np.random.default_rng(SEED + 1409)
    active = {case:active_layers(cache,case) for case in cases}
    order = list(rng.permutation(cases)) + list(rng.choice(cases, steps))
    weights = (0.72,0.17,0.08,0.03) if sampling == 'fine' else (0.60,0.23,0.11,0.06)
    return [(int(case),int(rng.choice(active[case])),int(rng.choice(4,p=weights)),
             'B' if rng.random() < 2/3 else 'A') for case in order[:steps]]


class Validation:
    def __init__(self, cache, cases, profile, device):
        from residual_coding import rans_parameters

        self.device = device
        self.frames = []
        self.tables = {}
        for name in ('mixed','reset'):
            for options in profile[f'residual_{name}']:
                for method in map(tuple,options):
                    if method == ('rice',) or method in self.tables:
                        continue
                    coder,mapping = rans_parameters(*method)
                    record = coder.model
                    cdf = record.quantized_cdf
                    limits = record.cdf_length-2
                    costs = 16-torch.log2((cdf[:,1:]-cdf[:,:-1]).clamp_min(1).float())
                    self.tables[method] = tuple(x.to(device) for x in
                        (torch.as_tensor(mapping), record.offset, limits, costs))
        for scan in cases:
            active = active_layers(cache,scan)
            for z in active[np.linspace(0.08*(len(active)-1),0.92*(len(active)-1),5).astype(int)]:
                for level in range(4):
                    for stage in ('A','B'):
                        value = sample(cache,(scan,int(z),level,stage),profile)
                        if value is not None:
                            name = 'mixed' if z else 'reset'
                            method = tuple(profile[f'residual_{name}'][level][stage=='B'])
                            self.frames.append((value,method))

    @torch.inference_mode()
    def score(self,model):
        from medlossless.codec_mri_flat import quantized_mean

        model.eval()
        total=torch.zeros((),device=self.device)
        for current,method in self.frames:
            mean,actual,k=run_prediction(model,current,self.device)
            symbol=actual-quantized_mean(mean)
            k=torch.as_tensor(k,device=self.device)
            if method == ('rice',):
                signed=torch.where(symbol>=0,2*symbol,-2*symbol-1)
                total += ((1+k+(signed>>k)).sum()+7)//8
            else:
                mapping,offsets,limits,costs=self.tables[method]
                row=mapping[k]
                shifted=symbol-offsets[row]
                limit=limits[row]
                escaped=(shifted<0)|(shifted>=limit)
                index=torch.where(escaped,limit,shifted)
                raw=torch.where(shifted<0,-2*shifted-1,2*(shifted-limit)).clamp_min(0)
                nibbles=torch.ceil(torch.log2(raw.float()+1)/4)
                total += (costs[row,index].sum()+(escaped*(4+4*nibbles)).sum())/8
        return float(total)


def fit(name, settings, checkpoint, cache, run, split, validation, get_sample, device):
    from medlossless.codec_mri_flat import load_checkpoint

    result_path = run / f'{name}.json'
    path = run / f'{name}.pt'
    settings = dict(settings, initial_sha256=sha256(checkpoint.read_bytes()).hexdigest())
    if result_path.exists():
        result=json.loads(result_path.read_text())
        if result['settings'] != settings or result['sha256'] != sha256(path.read_bytes()).hexdigest():
            raise ValueError(f'Cached run differs: {name}')
        return result
    torch.manual_seed(SEED)
    model,state = load_checkpoint(checkpoint)
    if model.hidden != 64:
        raise ValueError('Expected the fixed 64-channel network')
    model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=settings['decay'])
    steps=settings['steps']
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=1e-6)
    sequence=schedule(cache,split['train'],steps,settings['sampling'])
    best=float('inf')
    results=[]
    started=perf_counter()
    for step in range(steps+1):
        if step:
            current=get_sample(sequence[step-1])
            if current is not None:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                mean,target,k=run_prediction(model,current,device)
                scale=torch.as_tensor(k,device=device,dtype=mean.dtype).exp2()
                error=2*(target-mean)/scale
                smooth=settings['smooth']
                loss=(torch.sqrt(error.square()+smooth*smooth)-smooth).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),settings['clip'],error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
        if step%max(1,steps//4)==0 or step==steps:
            score=validation.score(model)
            results.append(dict(step=step,phase_bytes=score))
            if score < best:
                best=score
                best_row=results[-1]
                output=dict(state,step=step,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()})
                tmp=path.with_suffix('.tmp')
                torch.save(output,tmp)
                tmp.replace(path)
            print(f'{name} {step}/{steps}: {score:,.0f} validation bytes (screen)',flush=True)
    result=dict(name=name,settings=settings,best=best_row,measurements=results,checkpoint=path.name,
                sha256=sha256(path.read_bytes()).hexdigest(),seconds=perf_counter()-started)
    save_json(result_path,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--screen',type=int,default=1200)
    parser.add_argument('--long',type=int,default=7200)
    args=parser.parse_args()
    sys.path.insert(0,str(args.codec_root.resolve()))
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    from medlossless.codec_mri_flat import load_checkpoint

    origin=HERE.parent/'trabit-m2-search'
    profile=json.loads((origin/'selected-profiles.json').read_text())['lowest_rate']
    checkpoint=origin/profile['checkpoint']
    if sha256(checkpoint.read_bytes()).hexdigest()!=profile['checkpoint_sha256']:
        raise ValueError('Baseline checkpoint checksum differs')
    split=json.loads((args.cache/'split.json').read_text())
    args.run.mkdir(parents=True,exist_ok=True)
    device='cuda:0'
    validation=Validation(args.cache,split['validation'],profile,device)
    base,_=load_checkpoint(checkpoint)
    baseline=validation.score(base.to(device))

    @lru_cache(maxsize=350)
    def get_sample(item):
        return sample(args.cache,item,profile)

    study=dict(seed=SEED,baseline_phase_bytes=baseline,validation_frames=len(validation.frames),
               initial_sha256=profile['checkpoint_sha256'],trials=[],split=split)
    print('Baseline fixed phase estimate:',baseline,flush=True)
    configs=[
        ('lr10',1e-5,0.01,.3,.5,'balanced'),('lr30',3e-5,.01,.3,.5,'balanced'),
        ('lr100',1e-4,.01,.3,.5,'balanced'),('lr300',3e-4,.01,.3,.5,'balanced'),
        ('low-decay',1e-4,0.,.3,.5,'balanced'),('tight-clip',1e-4,.01,.1,.5,'balanced'),
        ('smooth025',1e-4,.01,.3,.25,'balanced'),('fine',1e-4,.01,.3,.5,'fine'),
    ]

    def execute(name, settings, start):
        trial=fit(name,settings,start,args.cache,args.run,split,validation,get_sample,device)
        study['trials'].append(trial)
        save_json(args.run/'weight-search.json',study)
        return trial

    for name,lr,decay,clip,smooth,sampling in configs:
        execute(name,dict(lr=lr,decay=decay,clip=clip,smooth=smooth,sampling=sampling,steps=args.screen),checkpoint)
    key=lambda row:row['best']['phase_bytes']
    for index,row in enumerate(sorted(study['trials'],key=key)[:2],1):
        chosen={key:value for key,value in row['settings'].items() if key!='initial_sha256'}
        chosen.update(steps=args.long,lr=max(1e-5,min(1e-4,chosen['lr']/2)))
        execute(f'continue-{index}',chosen,args.run/row['checkpoint'])
    ranked=sorted(study['trials'],key=key)
    study['finalists']=[row['name'] for row in ranked if row['best']['step']>0][:2]
    save_json(args.run/'weight-search.json',study)
    print('Training finalists:',study['finalists'],flush=True)


if __name__=='__main__':
    main()
