"""Fit the preregistered IXI global coefficients and one widened TRABIT M2."""
from collections import defaultdict
from tempfile import TemporaryDirectory

from run_study import *
from analysis_metrics import fit_single


def fit_ixi_global():
    manifest=freeze_cases()
    cfg=CONF['C11']
    training=manifest['ixi_global_train']
    assert set(training)<=set(domain.partitions()['ixi']['train'])
    for mode in SERIES['ixi']:
        dst=STUDY/'checkpoints'/f'ixi-global-{mode}.npy'
        evidence=dst.with_suffix('.json')
        if evidence.exists():
            assert read(evidence)['sha256']==digest(dst)
            continue
        groups=defaultdict(list)
        for case in training:
            a,_=load_file('ixi',case,mode)
            refs={m:domain.proxy(load_file('ixi',case,m)[0])
                  for m in domain_codec.ref_names('ixi',mode,False) if m}
            net=Predictor(cfg,mode,'cuda',refs,domain.proxy(a)!=0)
            q=domain.proxy(a)
            step=1<<net.settings['levels']
            for p,x,spread,detail,residual,k,phase,hints,base,level,stage,z,k_base in phases(net,q[:,::step,::step],q):
                ids=vc.groups(p,phase,detail,net.settings)
                for g in np.unique(ids):
                    sample=np.flatnonzero(ids==g)
                    sample=sample[::max(16,len(sample)//16)]
                    groups[int(g)].append((p[sample],x[sample],spread[sample],detail[sample],residual[sample]))
            print('global training statistics',mode,case,flush=True)
        settings=dict(net.settings,fit_stride=1)
        coefs=np.zeros((18*2*(len(settings['edges'])+1),100),'<i2')
        for group,entries in groups.items():
            coefs[group]=fit_single([entries],settings)
        np.save(dst,coefs,allow_pickle=False)
        write(evidence,dict(sha256=digest(dst),subjects=training,groups=len(groups),
                            samples=sum(len(e[0]) for rows in groups.values() for e in rows),
                            settings=settings,note='Deterministic within-frame training-only thinning; no test volume contributes.'))


def train_wide():
    sys.path.insert(0,str(TRABIT_M2))
    import tune_weights
    from medlossless.codec_mri_flat import MriFlatModel
    p=STUDY/'checkpoints/wide-selected.pt'
    result=p.with_suffix('.json')
    if result.exists():
        assert digest(p)==read(result)['sha256']
        return
    manifest=freeze_cases()
    split=read(CACHE/'split.json')
    validation=manifest['trabit_capacity_validation']
    assert set(validation)<=set(split['validation'])
    profile=read(TRABIT_M2/'selected-profile.json')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    model=MriFlatModel('m2flat',93,4096.).cuda()
    count=sum(v.numel() for v in model.parameters())
    assert count==412149
    schedule_settings=((3200,.001),(8400,.0001),(4400,.00005))
    descriptors=tune_weights.schedule(CACHE,split['train'],sum(n for n,_ in schedule_settings),'balanced')
    cfg=CONF['E3'].copy()
    validation_rows=[]
    training_rows=[]
    begin=seen=updates=0
    start=perf_counter()
    # Validation checkpoints are ranked by complete files on the locked development scans.
    for steps,lr in schedule_settings:
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1e-6)
        loss_sum=torch.zeros((),device='cuda')
        measured=0
        for offset,item in enumerate(descriptors[begin:begin+steps],1):
            sample=tune_weights.sample(CACHE,item,profile)
            if sample is not None:
                model.train()
                opt.zero_grad(set_to_none=True)
                mean,target,k=tune_weights.run_prediction(model,sample,'cuda')
                error=2*(target-mean)/torch.as_tensor(k,device='cuda',dtype=mean.dtype).exp2()
                loss=(torch.sqrt(error.square()+.25)-.5).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),.3,error_if_nonfinite=True)
                opt.step()
                updates+=1
                seen+=target.numel()
                loss_sum+=loss.detach()
                measured+=1
            sched.step()
            if offset%800==0 or offset==steps:
                row=dict(step=begin+offset,updates=updates,targets=seen,loss=float(loss_sum/max(1,measured)),
                         seconds=perf_counter()-start)
                print('wide M2',row,flush=True)
                training_rows.append(row)
                loss_sum.zero_()
                measured=0
        begin+=steps
        ckpt=STUDY/'checkpoints'/f'wide-{begin}.pt'
        torch.save(dict(variant='m2flat',seed=SEED,step=begin,config=dict(hidden=93,value_scale=4096.),
                        state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}),ckpt)
        p.write_bytes(ckpt.read_bytes())
        bytes_by_scan={}
        with ProcessPoolExecutor(1,initializer=initialize_process) as decoder:
            for scan in validation:
                mode='T1'
                vol,_=load_file('trabit',scan,mode)
                net=Predictor(cfg,mode,'cuda',{},None)
                stream,ledger,_,_=encode(vol,net,mode)
                folder=STUDY/'bitstreams/capacity_validation'/str(begin)/str(scan)
                folder.mkdir(parents=True,exist_ok=True)
                path=folder/'T1.stream'
                path.write_bytes(stream)
                with TemporaryDirectory(dir=STUDY/'caches') as temp:
                    recon,_=decoder.submit(decode_paths,[str(path)],'cuda',Path(temp)).result()
                    assert hashes(vol)['sha256']==recon[0]['sha256']
                    assert recon[0]['dtype']==vol.dtype.str and recon[0]['shape']==list(vol.shape)
                bytes_by_scan[str(scan)]=len(stream)
        validation_rows.append(dict(step=begin,complete_bytes=sum(bytes_by_scan.values()),scans=bytes_by_scan))
        write(STUDY/'logs/wide-training.json',dict(training=training_rows,validation=validation_rows))
    chosen=min(validation_rows,key=lambda row:row['complete_bytes'])
    p.write_bytes((STUDY/'checkpoints'/f'wide-{chosen["step"]}.pt').read_bytes())
    write(result,dict(seed=SEED,width=93,parameters=count,budget_difference=273,train=split['train'],
                      validation=validation,selected=chosen,training_schedule=[list(x) for x in schedule_settings],
                      scope='Same M2 mean output and causal phase training, independent geometric scale. The wider model uses 16000 scheduled full phases and a single mean head. The production two-stage model used additional scale-supervised patch training.',
                      sha256=digest(p)))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['global','wide'])
    args=p.parse_args()
    initialize_process()
    prepare_template()
    with group_lock(args.mode,'training'):
        (fit_ixi_global if args.mode=='global' else train_wide)()
