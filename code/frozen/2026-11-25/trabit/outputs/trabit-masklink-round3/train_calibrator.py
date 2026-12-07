"""Fit only from the 60 designated training cases with deterministic patch sampling."""
from pathlib import Path
import sys,os,time,math
import numpy as np
import torch
from calibrator import Calibrator
from torch.nn import functional as F
from volume_codec import pilot,HERE,WORK

def upload(scans):
    vol=np.stack([np.load(pilot.CACHE/f'{s:08d}.npy') for s in scans])
    return torch.from_numpy(vol).cuda()

SLICE_MODE='--slice' in sys.argv

def patch(data,rng,lev,stage,batch,sz):
    n,d,h,w=data.shape
    stride=1<<lev
    sz=min(sz,2*((min(h,w)//stride)//2))
    # Preserve the global checkerboard parity by using even grid origins.
    yc=2*rng.integers(0,max(1,((h-1)//stride+1-sz)//2+1),batch)
    xc=2*rng.integers(0,max(1,((w-1)//stride+1-sz)//2+1),batch)
    z=torch.as_tensor(rng.integers(22,d-20,batch),device='cuda')[:,None,None,None]
    scan=torch.as_tensor(rng.integers(n,size=batch),device='cuda')[:,None,None,None]
    rr=torch.arange(sz,device='cuda')[None,None,:,None]
    cc=torch.arange(sz,device='cuda')[None,None,None,:]
    dz=torch.arange(-2,3,device='cuda')[None,:,None,None]
    y=(torch.as_tensor(yc,device='cuda')[:,None,None,None]+rr)*stride
    x=(torch.as_tensor(xc,device='cuda')[:,None,None,None]+cc)*stride
    if SLICE_MODE:
        # Sample sequential slices, sequential even anchors, and bracketed odd slices.
        pattern=rng.choice(3,p=[.5,.25,.25])
        deltas=[[-2,-1,0,0,0],[-4,-2,0,0,0],[-3,-1,0,1,3]][pattern]
        offsets=torch.tensor(deltas,device='cuda')[None,:,None,None]
        neighborhood=data[scan,z+offsets,y,x].float()
    else:
        neighborhood=data[scan,z+dz,y,x].float()
    a=(rr%2==1)&(cc%2==1)
    b=(rr%2)!=(cc%2)
    targets=b if stage else a
    known=~(a|b) if not stage else ~b
    if SLICE_MODE:
        color=((rr//2+cc//2)%2) if not stage else rr%2
        sub=int(rng.integers(2))
        # Randomly also train on unsplit stages.
        if rng.random()<.8:
            known=known | (targets & (color<sub))
            targets=targets & (color==sub)
        valid=(offsets!=0) | ((dz==0)&known)
    else:
        valid=known | ((dz<0)&targets)
    original=neighborhood[:,2]
    select=(targets[0,0]&(original!=0))
    # Discard predictions within patch-padding distance during training/scoring.
    border=min(6,sz//6)
    select[:,:border]=False;select[:,-border:]=False
    select[:,:,:border]=False;select[:,:,-border:]=False
    return neighborhood*valid,original,select

def loss_for(model,data,rng,step,validation=False):
    lev=int(rng.choice([0,1,2,3],p=[.73,.20,.055,.015]))
    stage=int(rng.random()<.65)
    x,y,mask=patch(data,rng,lev,stage,16,48)
    with torch.autocast('cuda',dtype=torch.float16):
        mu,log_scale=model(x,lev,stage)
    err=((mu-y)/64).abs()
    # Laplace negative log likelihood. Auxiliary MAE keeps early fitting stable.
    loss=log_scale+err*torch.exp(-log_scale)+.075*err
    return (loss*mask).sum()/mask.sum().clamp_min(1)

if __name__=='__main__':
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    split=pilot.read_json(pilot.CACHE/'split.json')
    train=upload(split['train'])
    val=upload(pilot.read_json(HERE.parent/'trabit-masklink-tuning/protocol.json')['selection_cases'])
    model=Calibrator().cuda().to(memory_format=torch.channels_last)
    resume=Path(sys.argv[2]) if len(sys.argv)>2 else None
    suffix='-slice' if SLICE_MODE else '-continued' if resume else ''
    final='--final' in sys.argv
    if final: suffix='-final'
    if resume:
        model.load_state_dict(torch.load(resume,map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scaler=torch.amp.GradScaler('cuda')
    rng=np.random.default_rng(3042 if final else 2042 if SLICE_MODE else 1042 if resume else 42)
    total=int(sys.argv[1]) if len(sys.argv)>1 else 4200
    best=float('inf');log=[]
    started=time.perf_counter()
    for i in range(1,total+1):
        model.train(); opt.zero_grad(set_to_none=True)
        floor,amplitude=(.00004,.00018 if final else .00041) if resume else (.00008,.00092)
        opt.param_groups[0]['lr']=floor+amplitude*(1+math.cos(math.pi*i/total))/2
        loss=loss_for(model,train,rng,i)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        scaler.step(opt);scaler.update()
        if i in (100,300) or i%400==0 or i==total:
            model.eval()
            with torch.no_grad():
                vrng=np.random.default_rng(8821)
                score=torch.stack([loss_for(model,val,vrng,j) for j in range(40)]).mean().item()
            log.append(dict(step=i,validation_nll=score,seconds=time.perf_counter()-started))
            print(log[-1],flush=True)
            if score<best:
                best=score
                path=WORK/f'calibrator-best{suffix}.tmp'
                torch.save({k:v.detach().half().cpu() for k,v in model.state_dict().items()},path)
                path.replace(WORK/f'calibrator-best{suffix}.pt')
            pilot.save_json(WORK/f'training-log{suffix}.json',log)
