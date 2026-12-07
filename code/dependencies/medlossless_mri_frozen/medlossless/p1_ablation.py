"""P1 C0 mu/sigma replacement ablation with independent decode."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from .bitstream_p1 import pack_container, pack_frame, parse_container, read_frame
from .codec_g0 import default_coder, decode_image, encode_image
from .codec_learned import _fine_to_coarse, build_features, checkpoint_sha256, load_checkpoint
from .polyphase import level_shapes, neighbors, stage_positions
from .predictor import median_prediction, pairwise_variation, residuals

COMBOS=('a','b','c','d')
STAGE_NAMES=('L1A','L1B','L2A','L2B','L3A','L3B')

def stages(shapes):
    for level, shape in reversed(list(enumerate(shapes[:-1]))):
        for stage, positions in zip(('A','B'),stage_positions(shape)):
            yield level, shape, stage, positions

def predict_c0(model, known, positions, stage, coder):
    values, valid=neighbors(known,positions,stage)
    prediction=median_prediction(values,valid)
    features=build_features(values,valid,prediction,None,'c0',model.value_scale)
    device=next(model.parameters()).device
    with torch.inference_mode():
        means=[]; scales=[]
        for begin in range(0,len(features),65536):
            mean,scale=model(torch.from_numpy(features[begin:begin+65536]).to(device))
            means.append(mean.cpu().numpy()); scales.append(scale.cpu().numpy())
    mean_float=np.concatenate(means) if means else np.empty(0,np.float32)
    scale_float=np.concatenate(scales) if scales else np.empty(0,np.float32)
    return prediction,np.floor(mean_float.astype(np.float64)+0.5).astype(np.int64),scale_float,values,valid

def g0_scale(known,positions,stage):
    values,valid=neighbors(known,positions,stage)
    magnitude,pairs=pairwise_variation(values,valid)
    return np.maximum(0.5,np.divide(magnitude,pairs))

def metadata(volume,bits,model_path,coder,combo):
    return {'shape':list(volume.shape),'dtype':volume.dtype.str,'bits_stored':int(bits),'signed_offset':1<<(bits-1) if volume.dtype.kind=='i' else 0,
            'rescale_slope':'1','rescale_intercept':'0','group':8,'levels':3,'variant':'c0',
            'model_id':'P1-c0-ablation-v1','model_sha256':checkpoint_sha256(model_path),'scale_hash':coder.fingerprint,'value_scale':'4096.0',
            'ablation':combo,'anchor_codec_ids':[],'coarse_codec_ids':[]}

def encode_case(volume,bits,model_path,combo):
    model,_=load_checkpoint(str(model_path)); coder=default_coder(); meta=metadata(volume,bits,model_path,coder,combo); layers=[]
    for index,image in enumerate(volume):
        if index%8==0:
            codec,payload=encode_image(image,meta['signed_offset']); meta['anchor_codec_ids'].append(codec); layers.append(pack_frame(payload)); continue
        levels=_fine_to_coarse(image,3); previous=_fine_to_coarse(volume[index-1],3); frames=[]; codec,coarse=encode_image(levels[-1],meta['signed_offset']); meta['coarse_codec_ids'].append(codec); frames.append(pack_frame(coarse)); work=None
        for level,shape,stage,pos in stages(level_shapes(image.shape,3)):
            if stage=='A': work=np.empty(shape,dtype=image.dtype); work[::2,::2]=levels[level+1]
            prediction,mean_q,c0_sigma,_,_=predict_c0(model,work,pos,stage,coder)
            sigma=g0_scale(work,pos,stage) if combo in ('c','d') else c0_sigma
            mean_q=np.zeros_like(mean_q) if combo in ('b','d') else mean_q
            target=levels[level][tuple(pos.T)]
            symbols=residuals(target,prediction).astype(np.int64)-mean_q
            frames.append(pack_frame(coder.encode(symbols.astype(np.int32),coder.build_indexes(sigma))))
            work[tuple(pos.T)]=target
        layers.append(b''.join(frames))
    return pack_container(meta,layers)[0]

def decode_case(data,model_path):
    meta,offsets,stream=parse_container(data); model,_=load_checkpoint(str(model_path)); coder=default_coder(); volume=np.empty(meta['shape'],dtype=np.dtype(meta['dtype'])); combo=meta['ablation']
    for index,(start,end) in enumerate(zip(offsets,offsets[1:])):
        frames=[]; cursor=start
        while cursor<end:
            payload,cursor=read_frame(stream,cursor,end); frames.append(payload)
        shapes=level_shapes(meta['shape'][1:],3)
        if index%8==0:
            volume[index]=decode_image(meta['anchor_codec_ids'][index//8],frames[0],shapes[0],volume.dtype,meta['signed_offset'],meta['bits_stored']); continue
        image=decode_image(meta['coarse_codec_ids'][index-index//8-1],frames[0],shapes[-1],volume.dtype,meta['signed_offset'],meta['bits_stored']); previous=_fine_to_coarse(volume[index-1],3); work=None
        for frame_index,(level,shape,stage,pos) in enumerate(stages(shapes),1):
            if stage=='A': work=np.empty(shape,dtype=volume.dtype); work[::2,::2]=image
            prediction,mean_q,c0_sigma,_,_=predict_c0(model,work,pos,stage,coder)
            sigma=g0_scale(work,pos,stage) if combo in ('c','d') else c0_sigma
            mean_q=np.zeros_like(mean_q) if combo in ('b','d') else mean_q
            symbols=coder.decode(frames[frame_index],coder.build_indexes(sigma)).astype(np.int64); pixels=prediction+symbols+mean_q
            work[tuple(pos.T)]=pixels.astype(volume.dtype)
            if stage=='B': image=work
        volume[index]=work
    return volume

def sha(array):
    return hashlib.sha256(np.asarray(array,dtype=array.dtype.newbyteorder('<'),order='C').tobytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest='op',required=True)
    run=sub.add_parser('run'); run.add_argument('--run-dir',type=Path,required=True); run.add_argument('--cache-dir',type=Path,required=True); run.add_argument('--cohort',type=Path,required=True); run.add_argument('--model',type=Path,required=True); run.add_argument('--repo',type=Path,required=True)
    dec=sub.add_parser('decode-combo'); dec.add_argument('--in',dest='source',type=Path,required=True); dec.add_argument('--out',dest='destination',type=Path,required=True); dec.add_argument('--model',type=Path,required=True)
    args=parser.parse_args()
    if args.op=='decode-combo':
        restored=decode_case(args.source.read_bytes(),args.model); args.destination.parent.mkdir(parents=True,exist_ok=True); np.save(args.destination,restored,allow_pickle=False); return
    rows=[row for row in csv.DictReader(args.cohort.open()) if row['split']=='val' and row['status']=='included']; records=[]
    for row in rows:
        case=row['anonymous_id']; original=np.load(args.cache_dir/(case+'.npy'),mmap_mode='r',allow_pickle=False); bits=int(row['BitsStored'])
        for combo in COMBOS:
            stream=encode_case(original,bits,args.model,combo); path=args.run_dir/'ablation_streams'/combo/(case+'.mll'); path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(stream); rec=args.run_dir/'ablation_decoded'/combo/(case+'.npy')
            started=time.perf_counter(); completed=subprocess.run([sys.executable,'-m','medlossless.p1_ablation','decode-combo','--in',str(path),'--out',str(rec),'--model',str(args.model)],cwd=str(args.repo),capture_output=True,text=True,check=False); decode_seconds=time.perf_counter()-started
            if completed.returncode: raise RuntimeError(completed.stderr)
            restored=np.load(rec,allow_pickle=False); mismatch=int(np.count_nonzero(restored!=original)); max_error=int(np.max(np.abs(restored.astype(np.int64)-np.asarray(original,dtype=np.int64))))
            records.append({'anonymous_id':case,'combo':combo,'total_bytes':len(stream),'bpv':8*len(stream)/original.size,'decode_seconds':decode_seconds,'mismatch_voxels':mismatch,'max_abs_error':max_error,'pixel_sha256_match':sha(restored)==sha(original)})
    with (args.run_dir/'ablation_case_metrics.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]),lineterminator='\n'); writer.writeheader(); writer.writerows(records)
    summary={}
    for combo in COMBOS:
        items=[r for r in records if r['combo']==combo]; summary[combo]={'patient_mean_bpv':float(np.mean([r['bpv'] for r in items])),'weighted_bpv':float(8*sum(r['total_bytes'] for r in items)/sum(int(np.prod(np.load(args.cache_dir/(r['anonymous_id']+'.npy'),mmap_mode='r',allow_pickle=False).shape)) for r in items)),'all_lossless':all(r['mismatch_voxels']==0 and r['max_abs_error']==0 and r['pixel_sha256_match'] for r in items)}
    (args.run_dir/'ablation_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n'); print(json.dumps(summary,sort_keys=True))
if __name__=='__main__': main()
