"""Conditional low-rate fine-tuning with correctly aligned native reference inputs."""
from data import *
from adapter import config,base_weights,ref_names,load_checkpoint,Calibrator
from train import targets
import torch
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor

def joint_blocks(item):
    ds,case,mode=item
    a=proxy(load_volume(*item))
    refs=[proxy(load_volume(ds,case,m)) if m else None for m in ref_names(ds,mode,False)]
    rng=np.random.default_rng(int(digest(('joint42:'+case+mode).encode())[:16],16))
    coords=np.argwhere(a[::4,::6,::6]!=0);blocks=[]
    for k in range(8):
        level=int(rng.choice(4,p=[.73,.20,.055,.015]));step=1<<level
        z,y,x=coords[rng.integers(len(coords))]*[4,6,6]
        h,w=a[:,::step,::step].shape[1:]
        y,x=np.clip(np.array([y,x])//step-16,0,np.maximum(0,np.array([h,w])-32))//2*2
        sl=np.s_[y*step:(y+32)*step:step,x*step:(x+32)*step:step]
        buf=np.zeros((7,32,32),'<i2')
        for j in range(5):
            if 0<=z+j-2<len(a):
                v=a[z+j-2][sl];buf[j,:v.shape[0],:v.shape[1]]=v
        for j,ref in enumerate(refs,5):
            if ref is not None:
                v=ref[z][sl];buf[j,:v.shape[0],:v.shape[1]]=v
        blocks.append((buf,level))
    return blocks

def train_joint(ds,initial,modes):
    name='joint-'+initial+('-t1ce' if len(modes)==1 else '')
    checkpoint=HERE/f'{ds}-{name}.pt'
    manifest=HERE/f'{ds}-{name}.json'
    if manifest.exists():
        saved=read(manifest)
        if all(digest((HERE/p).read_bytes())==sha for p,sha in saved['outputs'].items()):return name
        raise ValueError('Saved joint checkpoint differs from the training record')
    start=perf_counter()
    rng=np.random.default_rng(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    _,path=config(ds,initial)
    cal=Calibrator().cuda().to(memory_format=torch.channels_last)
    cal.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    splits=partitions()[ds]
    if ds!='ixi' or set(modes)!=set(MODES['ixi']):raise ValueError('This joint experiment is defined only for IXI T2 and PD')
    before={};nets={};originals={};banks={};indices={}
    standalone=read(IXI/'predeclared_split.json')['standalone']
    for mode in modes:
        if set(standalone[mode]['train'])!=set(splits['train']):raise ValueError('Standalone training split differs')
        for single in (False,True):
            key=mode+'-single' if single else mode
            weight,sha=base_weights(ds,mode,single)
            if digest(weight.read_bytes())!=sha:raise ValueError('Joint initializer mismatch')
            net,r=load_checkpoint(weight);nets[key]=net.train().cuda();originals[key]=r
            before[key]=sha
        items=[(ds,c,mode) for c in splits['train']]
        bank=np.empty((len(items)*8,7,32,32),dtype='<i2')
        levels=[]
        with ThreadPoolExecutor(4) as pool:
            for i,block in enumerate(pool.map(joint_blocks,items)):
                for j,(patch,level) in enumerate(block):
                    bank[8*i+j]=patch;levels.append(level)
        banks[mode]=bank;indices[mode]=[np.flatnonzero(np.asarray(levels)==k) for k in range(4)]
        print('IXI training patches ready',mode,len(items),'subjects',len(bank),'patches',flush=True)
    opt=torch.optim.AdamW([{'params':cal.parameters(),'lr':1e-5}]+[{'params':n.parameters(),'lr':3e-6} for n in nets.values()])
    training_start=perf_counter()
    history=[]
    loss_sum=torch.zeros((),device='cuda')
    # The paired and standalone predictors share the target and calibrator. Each
    # M2 sees the reference slots it will use in the decoder.
    updates=2400*len(modes)
    for step in range(updates):
        m=modes[step%len(modes)];net=nets[m];stage=int(rng.random()<.65);lev=int(rng.choice(4,p=[.73,.20,.055,.015]))
        ind=rng.choice(indices[m][lev],12)
        raw=torch.from_numpy(banks[m][ind]).cuda().float()
        partial,y,select,known=targets(raw[:,:5],stage)
        feats=torch.cat([partial[:,2:3],raw[:,5:7]],1)/net.value_scale
        correction=net(feats,known)[0][:,0]
        single_features=torch.cat((feats[:,:1],torch.zeros_like(feats[:,1:])),1)
        single_net=nets[m+'-single']
        single_correction=single_net(single_features,known)[0][:,0]
        # Interior A has only NW available; B has N and W and their lower median.
        n=torch.roll(partial[:,2],1,1);w=torch.roll(partial[:,2],1,2)
        med=torch.floor((n+w)/2) if stage else torch.roll(n,1,2)
        mu,scale=cal(partial,lev,stage)
        # A differentiable mixture gives both predictors gradients from the
        # same residual-scale objective. Full codec evaluation refits the
        # original per-volume coefficients and measures the actual streams.
        def prediction_loss(delta):
            prediction=med+delta
            mixed_error=(.5*(prediction+mu)-y).abs()/64
            return mixed_error*torch.exp(-scale)+.075*((prediction-y).abs()+(mu-y).abs())/64
        loss=scale+.75*prediction_loss(correction)+.25*prediction_loss(single_correction)
        loss=(loss*select).sum()/select.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(cal.parameters(),3.);torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        torch.nn.utils.clip_grad_norm_(single_net.parameters(),1.)
        opt.step()
        loss_sum+=loss.detach()
        if (step+1)%600==0:
            entry=dict(step=step+1,loss=float(loss_sum/600),seconds=perf_counter()-training_start)
            if not np.isfinite(entry['loss']):raise ValueError('Nonfinite joint training loss')
            history.append(entry);loss_sum.zero_();print('ixi joint',entry,flush=True)
    outputs={};changed={}
    for mode,net in nets.items():
        r=originals[mode].copy()
        weights={k:v.detach().cpu() for k,v in net.state_dict().items()}
        changed[mode]=sum(int((w!=r['state_dict'][k]).sum()) for k,w in weights.items())
        r['state_dict']=weights
        out=HERE/f'{ds}-{name}-{mode}.pt'
        torch.save(r,out);outputs[out.name]=digest(out.read_bytes())
    fitted={k:v.detach().half().cpu() for k,v in cal.state_dict().items()}
    initial_cal=torch.load(path,map_location='cpu',weights_only=True)
    changed['calibrator']=sum(int((w!=initial_cal[k]).sum()) for k,w in fitted.items())
    if not all(changed.values()):raise ValueError('A requested network was not updated')
    torch.save(fitted,checkpoint);outputs[checkpoint.name]=digest(checkpoint.read_bytes())
    save(manifest,dict(initial=initial,initial_m2=before,initial_calibrator=digest(path.read_bytes()),
                       modalities=modes,steps=updates,seed=42,training_subjects=splits['train'],
                       split_sha256=digest((IXI/'predeclared_split.json').read_bytes()),history=history,
                       seconds_including_patches=perf_counter()-start,device=torch.cuda.get_device_name(),
                       m2_learning_rate=3e-6,calibrator_learning_rate=1e-5,changes=changed,outputs=outputs))
    return name
