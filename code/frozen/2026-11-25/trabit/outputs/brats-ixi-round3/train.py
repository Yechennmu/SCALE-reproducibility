"""Fit the compatible target-only intensity/scale network, holding every M2 checkpoint fixed."""
from data import *
import sys,time,math
sys.path.insert(0,str(ROUND))
import torch
from calibrator import Calibrator
from volume_codec import pilot

STEPS=(3600,10800)
def batches(dataset):
    path=WORK/(dataset+'-train')
    info=read(path.with_suffix('.json'))
    if info['records']!=[list(x) for x in jobs(dataset,'train')]:raise ValueError('Training manifest differs')
    x=np.load(path.with_suffix('.npy'),mmap_mode='r')
    lv=np.load(str(path)+'-levels.npy')
    nper=info['patches_per_volume']
    return x,[np.flatnonzero(lv==i) for i in range(4)],nper
def targets(block,stage):
    h,w=block.shape[2:]
    rr=torch.arange(h,device=block.device)[None,None,:,None]
    cc=torch.arange(w,device=block.device)[None,None,None,:]
    a=(rr%2==1)&(cc%2==1);b=(rr%2)!=(cc%2)
    target=b if stage else a
    known=~b if stage else ~(a|b)
    prev=torch.arange(-2,3,device=block.device)[None,:,None,None]<0
    original=block[:,2]
    select=target[0,0]&(original!=0)
    select[:,:5]=False;select[:,-5:]=False;select[:,:,:5]=False;select[:,:,-5:]=False
    return block*(known|(prev&target)),original,select,known
def train(ds):
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    rng=np.random.default_rng(42)
    bank,levels,per=batches(ds)
    net=Calibrator().cuda().to(memory_format=torch.channels_last)
    initial=ROUND/'calibrator-final.pt'
    net.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True),strict=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001)
    amp=torch.amp.GradScaler('cuda')
    seen=set();log=[];start=time.perf_counter();metrics=[]
    for step in range(1,STEPS[-1]+1):
        lev=int(rng.choice(4,p=[.73,.2,.055,.015]));stage=int(rng.random()<.65)
        ids=rng.choice(levels[lev],24)
        seen.update(map(int,ids//per))
        tensor=torch.from_numpy(np.asarray(bank[ids])).cuda().float()
        partial,y,mask,_=targets(tensor,stage)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.000025+.000275*(1+math.cos(math.pi*step/STEPS[-1]))/2
        with torch.autocast('cuda',dtype=torch.float16):
            mu,scale=net(partial,lev,stage)
        err=(mu-y).abs()/64.
        loss=((scale+err*torch.exp(-scale)+.075*err)*mask).sum()/mask.sum().clamp_min(1)
        amp.scale(loss).backward();amp.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.);amp.step(opt);amp.update()
        metrics.append(loss.detach())
        if step%600==0:
            row=dict(step=step,loss=float(torch.stack(metrics).mean()),train_volumes_seen=len(seen),seconds=time.perf_counter()-start)
            log.append(row);metrics=[];print(ds,row,flush=True)
        if step in STEPS:
            path=HERE/f'{ds}-cal{step}.pt'
            torch.save({k:v.detach().half().cpu() for k,v in net.state_dict().items()},path)
            save(HERE/f'{ds}-cal{step}.json',dict(initial_sha256=digest(initial.read_bytes()),seed=42,step=step,
                 train_volumes_seen=len(seen),sha256=digest(path.read_bytes()),log=log,
                 compatible=True,features='5 target intensity planes, 5 validity maps, local mean, pyramid level, phase; no cross-modality input slots'))
if __name__=='__main__':
    for ds in sys.argv[1:]:train(ds)
