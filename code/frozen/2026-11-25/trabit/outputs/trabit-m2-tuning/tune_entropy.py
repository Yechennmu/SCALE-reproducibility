"""Search fixed-coder Rice and rANS parameters using complete validation streams."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'trabit-m2-search'),str(HERE.parent/'trabit-m2')]
from benchmark_slices import get_source
from prepare_trabit import save_json
from train_trabit import positions_for


def unpack_stream(path, source, profile, checkpoint, model):
    from entropy_geometry import components
    from medlossless.bitstream_mri import ZERO_LAYER, read_frame
    from medlossless.codec_mri_flat import COUNT
    from medlossless.learned_model_mri_conv import causal_mask
    from medlossless.no_anchor_rice import mix_scale, quantize_scale
    from residual_coding import decode_residual
    from slice_codec import IndexedReader, reset_at

    data=path.read_bytes()
    layers=[]
    with path.open('rb',buffering=0) as file:
        stream=IndexedReader(file,checkpoint,loaded_model=model)
        if not stream.meta.get('mask_template'):
            raise ValueError(f'{path}: expected the original fixed mask template')
        if not np.array_equal(source!=0,stream.template):
            raise ValueError(f'{path}: reference mask differs')
        for z,image in enumerate(source):
            codec=stream.meta['coarse_codec_ids'][z]
            start,end=stream.offsets[z:z+2]
            if codec == ZERO_LAYER:
                layers.append((codec,b'',[]))
                continue
            coarse,cursor=read_frame(memoryview(data),start,end)
            phases=[]
            group='reset' if reset_at(z,profile['interval']) else 'mixed'
            for level in reversed(range(profile['levels'])):
                step=1 << level
                view=image[::step,::step]
                for stage in ('A','B'):
                    coords=positions_for(view.shape,stage)
                    r,c=coords.T
                    coords=coords[view[r,c]!=0]
                    if not len(coords):
                        continue
                    payload,cursor=read_frame(memoryview(data),cursor,end)
                    if COUNT.unpack_from(payload)[0]!=len(coords):
                        raise ValueError(f'{path} {z}: frame symbol count differs')
                    known=np.where(causal_mask(view.shape,stage).numpy(),view,0)
                    previous=source[z-1] if group=='mixed' else None
                    geometry=profile[f'geometry_{group}'][level][stage=='B']
                    same,last=components(known,previous,coords,stage,level,geometry)
                    weight,factor,lo,hi=profile[f'rice_{group}']['phases'][level][stage=='B']
                    k=quantize_scale(mix_scale(same,last,weight),factor,lo,hi)
                    method=tuple(profile[f'residual_{group}'][level][stage=='B'])
                    residual=decode_residual(payload[COUNT.size:],k,method)
                    phases.append(((group,level,stage),same,last,residual.astype(np.int16),
                                   len(payload)-COUNT.size))
                    if not np.array_equal(phases[-1][3],residual):
                        raise ValueError('int16 profiling residual overflow')
            if cursor!=end:
                raise ValueError(f'{path}: unexpected bytes after frame sequence')
            layers.append((codec,bytes(coarse),phases))
    return layers


def coding_lengths(symbols, methods):
    from residual_coding import rans_parameters

    low=int(symbols.min())
    high=int(symbols.max())
    shifted=symbols-low
    domain=np.arange(low,high+1,dtype=np.int32)[None]
    result={}
    for method in methods:
        if method == ('rice',):
            signed=np.where(domain>=0,2*domain,-2*domain-1)
            k=np.arange(11)[:,None]
            result[method]=(1+k+(signed>>k)).astype(np.float32)
            continue
        coder,mapping=rans_parameters(*method)
        meta=coder.model
        cdf=meta.quantized_cdf.numpy()
        offsets=meta.offset.numpy()[mapping,None]
        limit=meta.cdf_length.numpy()[mapping,None]-2
        value=domain-offsets
        outside=(value<0)|(value>=limit)
        choice=np.where(outside,limit,value)
        masses=cdf[mapping[:,None],choice+1]-cdf[mapping[:,None],choice]
        raw=np.maximum(0,np.where(value<0,-2*value-1,2*(value-limit)))
        result[method]=(16-np.log2(masses)+outside*(4+4*np.ceil(np.log2(raw+1)/4))).astype(np.float32)
    return shifted,result


def nearby(origin, reset):
    weight,factor,lo,hi=origin
    weights=[0.] if reset else sorted(set(round(np.clip(weight+d,0,1),4)
                                         for d in (-.22,-.14,-.07,-.035,0,.035,.07,.14,.22)))
    factors=[round(factor*scale,7) for scale in (.65,.8,.9,.95,.975,1,1.025,1.05,1.1,1.2,1.4)]
    floors=set(range(max(0,lo-2),min(10,lo+2)+1))
    ceilings=set(range(max(0,hi-2),min(10,hi+3)+1))
    return weights,factors,[(a,b) for a,b in product(sorted(floors),sorted(ceilings)) if a<=b]


def optimize(frames, params, current, group):
    from medlossless.no_anchor_rice import mix_scale, quantize_scale
    from residual_coding import FACTORS, encode_residual

    counts=np.array([len(frame[3]) for frame in frames])
    offsets=np.r_[0,np.cumsum(counts)[:-1]]
    same=np.concatenate([item[1] for item in frames])
    has_prior=frames[0][2] is not None
    last=np.concatenate([item[2] for item in frames]) if has_prior else None
    symbols=np.concatenate([item[3] for item in frames]).astype(np.int32)
    methods=[current] if current==('rice',) else [(current[0],value) for value in FACTORS]
    hop=max(1,len(same)//18000)
    indices=np.arange(0,len(same),hop)
    a=same[indices]
    b=last[indices] if has_prior else None
    transformed,costs=coding_lengths(symbols[indices],methods)
    weights,factors,bounds=nearby(params,group=='reset')
    rank=[]
    for weight in weights:
        mix=mix_scale(a,b,weight)
        for factor in factors:
            k=quantize_scale(mix,factor,0,10)
            for lo,hi in bounds:
                selected=np.clip(k,lo,hi)
                for method,lookup in costs.items():
                    bits=lookup[selected,transformed].sum(dtype=np.float64)
                    rank.append((float(bits),(weight,factor,lo,hi),method))
    actual={}
    baseline_key=(tuple(params),current)
    checked=[baseline_key]
    fingerprints=set()
    for _,candidate,method in sorted(rank):
        w,f,lo,hi=candidate
        proxy=quantize_scale(mix_scale(a,b,w),f,lo,hi)
        key=(sha256(proxy.tobytes()).digest(),method)
        if key not in fingerprints:
            checked.append((candidate,method))
            fingerprints.add(key)
        if len(checked)>=9:
            break
    for candidate,method in dict.fromkeys(checked):
        w,f,lo,hi=candidate
        k=quantize_scale(mix_scale(same,last,w),f,lo,hi)
        if method == ('rice',):
            zz=np.where(symbols>=0,2*symbols,-2*symbols-1)
            bits=1+k+(zz>>k)
            size=int(((np.add.reduceat(bits,offsets)+7)//8).sum())
        else:
            size=sum(len(encode_residual(symbols[start:start+n],k[start:start+n],method))
                     for start,n in zip(offsets,counts))
        actual[candidate,method]=size
    expected=sum(item[4] for item in frames)
    if actual[baseline_key]!=expected:
        raise ValueError(f'Baseline framing disagrees: {actual[baseline_key]} vs {expected}')
    selected=min(actual,key=lambda row:(actual[row],row!=baseline_key))
    return dict(params=selected[0],method=selected[1],bytes=actual[selected],baseline_bytes=expected,
                screened=len(rank),exact_trials=[dict(params=row[0],method=row[1],bytes=size)
                                              for row,size in actual.items()],frames=len(frames),symbols=len(symbols))


def rebuild(source,layers,profile):
    from medlossless.bitstream_mri import pack_frame
    from medlossless.codec_mri_flat import COUNT
    from medlossless.no_anchor_rice import mix_scale, quantize_scale
    from residual_coding import encode_residual
    from slice_codec import pack_volume

    sequence=[]
    for codec,coarse,phases in layers:
        if not coarse:
            sequence.append((codec,b''))
            continue
        contents=[pack_frame(coarse)]
        for (group,level,stage),same,last,residual,_ in phases:
            i=stage=='B'
            weight,factor,lo,hi=profile[f'rice_{group}']['phases'][level][i]
            method=tuple(profile[f'residual_{group}'][level][i])
            k=quantize_scale(mix_scale(same,last,weight),factor,lo,hi)
            contents.append(pack_frame(COUNT.pack(len(k))+encode_residual(residual,k,method)))
        sequence.append((codec,b''.join(contents)))
    return pack_volume(source,sequence,profile,profile['interval'],[],True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--streams',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--profile',type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.codec_root.resolve()))
    torch.set_num_threads(1)
    from slice_codec import verified_model

    origin=HERE.parent/'trabit-m2-search'
    if args.profile:
        profile=json.loads(args.profile.read_text())
        checkpoint=args.profile.parent/profile['checkpoint']
    else:
        profile=json.loads((origin/'selected-profiles.json').read_text())['lowest_rate']
        checkpoint=origin/profile['checkpoint']
    split=json.loads((args.cache/'split.json').read_text())
    args.run.mkdir(parents=True,exist_ok=True)
    model=profile['checkpoint_sha256'],verified_model(checkpoint,profile['checkpoint_sha256'])
    frames=defaultdict(list)
    volumes={}
    for case in split['validation']:
        source=get_source(args.cache,case)
        path=args.streams/f'{case:08d}-interval-{profile["interval"]}.tm2'
        layers=unpack_stream(path,source,profile,checkpoint,model)
        volumes[case]=(source,layers,path.stat().st_size)
        for _,_,phases in layers:
            for phase in phases:
                frames[phase[0]].append(phase)
        print(f'Loaded full validation bitstream for {case}',flush=True)
    tuned=json.loads(json.dumps(profile))
    phase_results=[]
    for key,phase in sorted(frames.items()):
        group,level,stage=key
        i=stage=='B'
        result=optimize(phase,profile[f'rice_{group}']['phases'][level][i],
                        tuple(profile[f'residual_{group}'][level][i]),group)
        tuned[f'rice_{group}']['phases'][level][i]=result['params']
        tuned[f'residual_{group}'][level][i]=result['method']
        phase_results.append(dict(group=group,level=level,stage=stage,**result))
        print(f'{group} {level} {stage}: {result["baseline_bytes"]:,} -> {result["bytes"]:,}',flush=True)
    rows=[]
    for case,(source,layers,size) in volumes.items():
        coded=rebuild(source,layers,tuned)
        path=args.run/f'{case:08d}-interval-{profile["interval"]}.tm2'
        path.write_bytes(coded)
        rows.append(dict(scan_id=case,voxels=int(source.size),baseline_bytes=size,tuned_bytes=len(coded)))
    if sum(row['tuned_bytes'] for row in rows)>=sum(row['baseline_bytes'] for row in rows):
        tuned=profile
    save_json(args.run/'entropy-search.json',dict(profile=tuned,phase_results=phase_results,cases=rows,
              validation_bytes=sum(row['tuned_bytes'] for row in rows),
              baseline_bytes=sum(row['baseline_bytes'] for row in rows)))
    print('Full volume bytes:',sum(row['tuned_bytes'] for row in rows),flush=True)


if __name__=='__main__':
    main()
