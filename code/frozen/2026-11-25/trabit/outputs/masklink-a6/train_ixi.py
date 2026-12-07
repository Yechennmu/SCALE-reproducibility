"""Refine the IXI A6 calibrator and validate on existing development splits."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import math
import os

from codec_a6 import HERE, RELEASE, atomic_data, digest, impl, initialize, presets, read, write
from train import batches, targets

OUT=HERE/'ixi-refit'
BASELINE='a6-cal10800'
STEPS=(3000,6000)
np=impl.np
torch=impl.torch


def lock_protocol():
    plan=read(impl.DOMAINS/'development-plan.json')
    selection=plan['selection']['ixi']
    confirmation=plan['confirmation']['ixi']
    splits=impl.domain.partitions()['ixi']
    if (set(selection)&set(confirmation) or not set(selection+confirmation)<=set(splits['validation'])
            or set(splits['train'])&set(splits['validation'])):
        raise ValueError('IXI training and development case lists overlap')
    protocol=dict(release_sha256=digest(RELEASE),seed=42,steps=list(STEPS),
                  train_cases=len(splits['train']),train_case_sha256=impl.sha_bytes(
                      '\n'.join(splits['train']).encode()),selection=selection,confirmation=confirmation,
                  criterion='Lowest summed physical bytes on the three selection cases. Confirm the selected profile versus A6 on three further cases.',
                  training_loss='Laplace proxy using straight-through approximations to the intensity and scale quantizers, with a small auxiliary absolute error loss.',
                  geometry='Unmodified A6 codec. Evaluation on independent full T2 and PD volumes.')
    write(OUT/'protocol.json',protocol,immutable=True)
    return protocol


def checkpoint(step):
    return OUT/f'step-{step}.pt'


def train():
    if all(checkpoint(step).exists() and checkpoint(step).with_suffix('.json').exists() for step in STEPS):
        return
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    rng=np.random.default_rng(42)
    bank,levels,per_volume=batches('ixi')
    release=presets()['ixi']
    start_file=Path(release['assets']['calibrator']['path'])
    model=impl.domain_codec.Calibrator().cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(start_file,map_location='cpu',weights_only=True))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.000075,weight_decay=.0001)
    amp=torch.amp.GradScaler('cuda')
    quant=release['settings']['quant_step']
    bins=release['settings']['scale_bins']
    seen=set()
    start=perf_counter()
    log=[]
    metrics=[]
    for step in range(1,STEPS[-1]+1):
        level=int(rng.choice(4,p=[.73,.20,.055,.015]))
        phase=int(rng.random()<.65)
        ids=rng.choice(levels[level],24)
        seen.update(map(int,ids//per_volume))
        block=torch.from_numpy(np.asarray(bank[ids])).cuda().float()
        partial,observed,mask,_=targets(block,phase)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr']=.00001+.000065*(1+math.cos(math.pi*step/STEPS[-1]))/2
        with torch.autocast('cuda',dtype=torch.float16):
            center,scale=model(partial,level,phase)
        integer_center=torch.floor(center/quant+.5)*quant
        centered=center+(integer_center-center).detach()
        index=torch.floor(5.+bins*scale+.5).clamp(0,10)
        quant_scale=scale+((index-5.)/bins-scale).detach()
        error=(centered-observed).abs()/64.
        loss=((quant_scale+error*torch.exp(-quant_scale)+.075*(center-observed).abs()/64.)*mask).sum()/mask.sum().clamp_min(1)
        amp.scale(loss).backward()
        amp.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        amp.step(optimizer)
        amp.update()
        metrics.append(loss.detach())
        if step%600==0:
            value=float(torch.stack(metrics).mean())
            if not math.isfinite(value):
                raise ValueError('Training loss became nonfinite')
            entry=dict(step=step,loss=value,train_volumes=len(seen),seconds=perf_counter()-start)
            metrics.clear()
            log.append(entry)
            print('IXI train',entry,flush=True)
        if step in STEPS:
            path=checkpoint(step)
            tmp=path.with_suffix('.part')
            torch.save({k:v.detach().half().cpu() for k,v in model.state_dict().items()},tmp)
            os.replace(tmp,path)
            write(path.with_suffix('.json'),dict(sha256=digest(path),init_sha256=digest(start_file),log=log))


def profile(tag):
    preset=deepcopy(presets()['ixi'])
    if tag!=BASELINE:
        path=OUT/f'{tag}.pt'
        sha=digest(path)
        if read(path.with_suffix('.json'))['sha256']!=sha:
            raise ValueError(f'Candidate checkpoint differs for {tag}')
        preset['assets']['calibrator']=dict(path=str(path),sha256=sha,bytes=path.stat().st_size)
        preset['settings'].update(calibrator=path.name,calibrator_sha256=sha)
    return preset


def encode_ixi(job):
    split,case,mode,tag=job
    source=impl.domain.load_volume('ixi',case,mode)
    selected=profile(tag)
    mask=impl.domain.proxy(source)!=0
    predictor=impl.Predictor(selected['config'],mode,'cuda',{},mask,preset=selected)
    payload,_,_,_=impl.encode(source,predictor,mode)
    stream=OUT/split/tag/case/f'{mode}.stream'
    atomic_data(stream,payload)
    return dict(path=str(stream),sha256=impl.sha_bytes(source),shape=list(source.shape),
                dtype=source.dtype.str,voxels=source.size,bytes=len(payload),stream_sha256=impl.sha_bytes(payload))


def decode_ixi(path,tag,mode):
    payload=Path(path).read_bytes()
    reconstructed,_=impl.decode(payload,'cuda',{},presets={'ixi':profile(tag)},expected_stream=('ixi',mode))
    return dict(sha256=impl.sha_bytes(reconstructed),shape=list(reconstructed.shape),
                dtype=reconstructed.dtype.str,stream_sha256=impl.sha_bytes(payload))


def evaluate(enc,dec,split,cases,tags):
    scores={}
    for tag in tags:
        records=[]
        for case in cases:
            for mode in ('T2','PD'):
                proof=OUT/split/tag/case/f'{mode}.proof.json'
                if proof.exists():
                    row=read(proof)
                    if digest(Path(row['path']))!=row['stream_sha256'] or row['decode']['sha256']!=row['sha256']:
                        raise ValueError(f'Cached reconstruction evidence changed for {case}/{mode}')
                else:
                    row=enc.submit(encode_ixi,(split,case,mode,tag)).result()
                    rebuilt=dec.submit(decode_ixi,row['path'],tag,mode).result()
                    if any(rebuilt[key]!=row[key] for key in ('sha256','shape','dtype','stream_sha256')):
                        raise ValueError(f'Independent lossless check failed for {case}/{mode}')
                    row.update(case=case,mode=mode,decode=rebuilt)
                    write(proof,row)
                    print('IXI development verified',split,tag,case,mode,round(8*row['bytes']/row['voxels'],6),flush=True)
                records.append(row)
        size=sum(r['bytes'] for r in records)
        voxels=sum(r['voxels'] for r in records)
        scores[tag]=dict(cases=cases,volumes=len(records),bytes=size,voxels=voxels,bpv=8*size/voxels)
    return scores


if __name__=='__main__':
    plan=lock_protocol()
    initialize()
    train()
    candidates=[BASELINE,*[f'step-{s}' for s in STEPS]]
    with ProcessPoolExecutor(1,initializer=initialize) as encoder, ProcessPoolExecutor(1,initializer=initialize) as decoder:
        selection=evaluate(encoder,decoder,'selection',plan['selection'],candidates)
        best=min(candidates,key=lambda t:selection[t]['bytes'])
        confirmation=evaluate(encoder,decoder,'confirmation',plan['confirmation'],list(dict.fromkeys([BASELINE,best])))
    confirmed=best if confirmation[best]['bytes']<confirmation[BASELINE]['bytes'] else BASELINE
    write(OUT/'development-summary.json',dict(selection=selection,confirmation=confirmation,
          selection_winner=best,confirmed=confirmed,confirmed_checkpoint=profile(confirmed)['assets']['calibrator']))
