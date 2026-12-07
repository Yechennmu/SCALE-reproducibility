"""Lossless TRABIT volume coder using phase-major reconstruction and two-sided 3-D prediction."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'trabit-masklink-tuning'
sys.path.insert(0,str(PREV))
import tuned_codec as prev
from tuned_codec import pilot, flat, np, imagecodecs, verified_model
from prediction import context, CURRENT, PREVIOUS
from range_tuned import AdaptiveRange
from medlossless.codec_g0 import decode_image
from medlossless.polyphase import med_neighbors
from medlossless.predictor import med_prediction
from slice_codec import rice_indexes, stage_profiles, encode_coarse
import torch
import json
import struct
from time import perf_counter

WORK=pilot.ROOT/'work/trabit-masklink-round3'
PROFILE=pilot.read_json(pilot.TRAINED/'selected-profile.json')
CHECKPOINT=pilot.TRAINED/PROFILE['checkpoint']
BASE=pilot.read_json(PREV/'protocol.json')['selection']['extended']['config']
MAGIC=b'TRBCAR03'
LENGTH=struct.Struct('<I')
def pack(b):
    return LENGTH.pack(len(b))+b

class Reader:
    def __init__(self,b):
        self.b=memoryview(b)
        self.at=0
    def packet(self):
        n=LENGTH.unpack_from(self.b,self.at)[0]
        self.at+=4
        out=self.b[self.at:self.at+n]
        if len(out)!=n:
            raise ValueError('Truncated packet')
        self.at+=n
        return out

def block_round(values, tolerance, payload):
    size=128
    n=len(values)
    count=(n+size-1)//size
    shifts=np.arange(64)*.0137
    if payload is None:
        padded=np.pad(values,(0,count*size-n),mode='edge').reshape(count,size)
        choice=np.zeros(count,dtype='u1')
        pending=np.arange(count)
        for index,shift in enumerate(shifts):
            if not len(pending): break
            v=padded[pending]+shift
            safe=np.min(abs((v-np.floor(v))-.5),axis=1)>tolerance
            choice[pending[safe]]=index
            pending=pending[~safe]
        if len(pending): raise ValueError('No safe quantization shift')
    else:
        choice=np.frombuffer(payload,dtype='u1')
        if len(choice)!=count or np.any(choice>=len(shifts)): raise ValueError('Invalid rounding table')
    rounded=np.floor(values+np.repeat(shifts[choice],size)[:n]+.5).astype('i4')
    return rounded,choice.tobytes()


class Network:
    def __init__(self,device):
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        self.block_guard=False
        self.device=device
        self.model=verified_model(CHECKPOINT,PROFILE['checkpoint_sha256']).to(device)
        self.seconds=0.
        self.m2_seconds=0.
        self.calibration_seconds=0.
        self.calls=0
    def load_calibrator(self,cfg):
        if getattr(self,'calibrator_digest',None)==cfg['calibrator_sha256']:
            return
        if Path(cfg['calibrator']).name!=cfg['calibrator']:
            raise ValueError('Invalid calibration checkpoint name')
        from calibrator import Calibrator
        path=HERE/cfg['calibrator']
        if pilot.digest(path.read_bytes())!=cfg['calibrator_sha256']:
            raise ValueError('Calibration checkpoint differs')
        model=Calibrator()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.calibrator_digest=cfg['calibrator_sha256']
        self.calibrator=model.eval().to(self.device,memory_format=torch.channels_last)

    @torch.inference_mode()
    def calibrated(self,volume,z,pos,level,stage,cfg,guard):
        # Data for later slices contain only the sites completed in preceding phases.
        planes=np.zeros((5,*volume.shape[1:]),dtype='<i2')
        lo=max(0,z-2); hi=min(len(volume),z+3)
        planes[lo-z+2:hi-z+2]=volume[lo:hi]
        start=perf_counter()
        t=torch.from_numpy(planes[None]).to(self.device,dtype=torch.float32,memory_format=torch.channels_last)
        mean,scale=self.calibrator(t,level,int(stage=='B'))
        coords=torch.as_tensor(pos.copy(),device=self.device).T
        values=torch.stack((mean[0,coords[0],coords[1]],scale[0,coords[0],coords[1]])).cpu().numpy().astype('f8')
        duration=perf_counter()-start
        self.seconds+=duration
        self.calibration_seconds+=duration
        self.calls+=1
        values[0]/=cfg['quant_step']
        values[1]=5.+cfg['scale_bins']*values[1]
        if self.block_guard:
            c=(len(pos)+127)//128
            mu,h1=block_round(values[0],.016/cfg['quant_step'],None if guard is None else guard[:c])
            ix,h2=block_round(values[1],.0002,None if guard is None else guard[c:])
            return mu*cfg['quant_step'],ix.clip(0,10).astype('u1'),h1+h2
        rounded=np.floor(values+.5).astype('i4')
        if guard is None:
            dist=abs(values-np.floor(values)-.5)
            where=np.flatnonzero((dist<np.array([[.016/cfg['quant_step']],[.00012]])).ravel())
            extra=np.column_stack((where,rounded.ravel()[where])).astype('<i4').tobytes()
        else:
            pairs=np.frombuffer(guard,dtype='<i4').reshape(-1,2)
            rounded.ravel()[pairs[:,0]]=pairs[:,1]
            extra=None
        return rounded[0]*cfg['quant_step'],rounded[1].clip(0,10).astype('u1'),extra

    @torch.inference_mode()
    def predict(self,plane,pos,stage,zero,step,guard=None):
        features,mask=flat.phase_features(plane,stage,(zero,zero),None,self.model.value_scale)
        start=perf_counter()
        mean=self.model.flat_outputs(torch.from_numpy(features[None]).to(self.device),
            torch.from_numpy(mask).to(self.device),pos)[0].cpu().numpy().astype('f8')
        duration=perf_counter()-start
        self.seconds+=duration
        self.m2_seconds+=duration
        self.calls+=1
        # Record sparse rounding decisions near half steps for cross-device decoding.
        scaled=mean/step
        rounded=np.floor(scaled+.5).astype('i4')
        if self.block_guard:
            rounded,hints=block_round(scaled,.016/step,guard)
        elif guard is None:
            near=np.flatnonzero(abs(scaled-np.floor(scaled)-.5)<.012/step)
            hints=np.column_stack((near,rounded[near])).astype('<i4').tobytes()
        else:
            pairs=np.frombuffer(guard,dtype='<i4').reshape(-1,2)
            rounded[pairs[:,0]]=pairs[:,1]
            hints=None
        med=med_prediction(*med_neighbors(plane,pos,stage))
        return (med+step*rounded).astype('i4'),hints

def slice_order(n,spacing):
    order=list(range(0,n,spacing))
    while spacing>1:
        order.extend(range(spacing//2,n,spacing))
        spacing//=2
    return order

def gather(volume,z,pos,offsets,p):
    if z<0 or z>=len(volume):
        return np.broadcast_to(p[:,None],(len(p),len(offsets)))
    o=np.asarray(offsets)
    y=pos[:,0,None]+o[:,0]
    x=pos[:,1,None]+o[:,1]
    h,w=volume.shape[1:]
    v=volume[z,y.clip(0,h-1),x.clip(0,w-1)]
    return np.where((y>=0)&(x>=0)&(y<h)&(x<w)&(v!=0),v,p[:,None]).astype('i4')

def design(volume,z,pos,stage,p,finished,full_shape):
    # volume contains only exactly reconstructed sites. Unavailable neighbors are zero.
    plane=volume[z]
    zeros=np.zeros_like(plane)
    base,_,spread,detail=context(plane,pos,stage,(zeros,zeros),None,p,plane.shape)
    current=gather(volume,z,pos,CURRENT[stage],p)
    blocks=[base[:,[0,1,2,3]],current-p[:,None]]
    off=[(0,0),*CURRENT[stage][:4]]
    offsets=list(dict.fromkeys([*PREVIOUS,*CURRENT[stage][:4]]))
    offsets_index={item:i for i,item in enumerate(offsets)}
    history={}
    for dz in (-2,-1,1,2):
        vals=gather(volume,z+dz,pos,offsets,p)
        history[dz]=vals
        blocks.append(vals-p[:,None])
    # Directional interpolation and patch-matched estimates use the same decoded lattice.
    for distance in (1,2):
        left,right=history[-distance],history[distance]
        opposite=[offsets_index[(-y,-x)] for y,x in offsets]
        right=right[:,opposite]
        mids=(left+right+1)//2
        gaps=abs(left-right)
        for band in (16,64):
            wt=1./(band+gaps)**2
            blocks.append((np.rint((mids*wt).sum(1)/wt.sum(1))-p)[:,None])
        for side in (-distance,distance):
            candidate=history[side]
            known=current[:,:4]
            scores=[]
            estimates=[]
            for dy,dx in PREVIOUS[:9]:
                delta=known-gather(volume,z+side,pos,[(a+dy,b+dx) for a,b in off[1:]],p)
                scores.append(np.abs(delta).mean(1))
                estimates.append(candidate[:,offsets_index[dy,dx]]+np.median(delta,axis=1))
            wt=1./(24.+np.stack(scores,1))**3
            blocks.append((np.rint((np.stack(estimates,1)*wt).sum(1)/wt.sum(1))-p)[:,None])
    return np.column_stack(blocks).astype('i4'),spread,detail

def phase_iter(source,net,cfg,level,stage,volume,mask,decoder=None,coef=None,counts=None):
    step=1<<level
    zero=np.zeros(volume.shape[1:],dtype='<i2')
    positions=flat._layout(tuple(mask.shape[1:]),cfg['levels'])[1]
    positions=next(pos for lev,_,st,pos in positions if lev==level and st==stage)
    order=slice_order(len(volume),cfg['spacing'])
    finished=set()
    for z in order:
        pos=positions[mask[z,::step,::step][tuple(positions.T)]]
        if not len(pos):
            finished.add(z)
            continue
        available=[dz for dz in (-1,1,-2,2) if z+dz in finished]
        # Number of fully decoded immediate bounding slices, shared between both ends.
        bracket=int(z-1 in finished)+int(z+1 in finished)
        group_phase=(2*min(level,2)+int(stage=='B'))*3+bracket
        guard=None if decoder is None else decoder.packet()
        cal_guard=None
        if cfg.get('calibrator') and guard is not None:
            gr=Reader(guard)
            guard,cal_guard=gr.packet(),gr.packet()
            if gr.at!=len(gr.b): raise ValueError('Invalid rounding hints')
        p,hints=net.predict(volume[z],pos,stage,zero,cfg['quant_step'],guard)
        if cfg.get('native'):
            from native import design_native, neighbors_in_frame
            x,spread,detail,local_scale=design_native(volume,z,pos,stage,p,cfg['radius'])
            if cfg.get('raster'):
                neighbors=neighbors_in_frame(volume.shape[1:],pos,stage)
        else:
            x,spread,detail=design(volume,z,pos,stage,p,finished,mask.shape[1:])
        # Conditioning scale is estimated on the current known plane and a fully causal
        # neighboring grid. Supply that grid directly at level zero.
        near=volume[z+available[0]] if available else None
        rice=PROFILE['rice_mixed']['phases'][level][stage=='B']
        geometry=PROFILE['geometry_mixed'][level][stage=='B']
        from entropy_geometry import components
        from medlossless.no_anchor_rice import mix_scale, quantize_scale
        same,last=components(volume[z],near,pos,stage,0,geometry)
        k=quantize_scale(mix_scale(same,last,rice[0]),*rice[1:]).astype('u1')
        if cfg.get('local_scale'):
            k=((k.astype('i4')+cfg['local_scale']*local_scale+(1+cfg['local_scale'])//2)//(1+cfg['local_scale'])).astype('u1')
        if cfg.get('calibrator'):
            mu,k,extra=net.calibrated(volume,z,pos,level,stage,cfg,cal_guard)
            x=np.column_stack((x,mu-p))
            if decoder is None:
                hints=pack(hints)+pack(extra)
        if decoder is None:
            y=source[z,::step,::step][tuple(pos.T)].astype('i4')
            if cfg.get('raster'):
                causal=np.where(neighbors>=0,y[neighbors]-p[:,None],0)
                x=np.column_stack((x,causal))
            yield p,x,spread,detail,y-p,k,group_phase,hints
        else:
            group=groups(p,group_phase,detail,cfg)
            if cfg.get('raster'):
                from native import unpack_raster
                y=unpack_raster(p,x,group,coef,neighbors,k,detail,decoder.packet(),counts)
            else:
                pred=prev.corrected(p,x,group,coef)
                y=pred+counts.frame(np.empty(len(p),'i4'),pred,k,detail,decoder.packet())
            if (y<-32768).any() or (y>32767).any() or (y==0).any():
                raise ValueError('Invalid reconstructed foreground intensity')
        volume[z,pos[:,0],pos[:,1]]=y
        finished.add(z)

def groups(p,phase,detail,cfg):
    return ((phase*(len(cfg['edges'])+1)+np.searchsorted(cfg['edges'],p,side='right'))*2+
            (detail>=2))

def extract(source,net,cfg):
    mask=net.model.trabit_mask
    if source.dtype.str!='<i2' or not np.array_equal(mask,source!=0):
        raise ValueError('Source differs from native voxel type or shared mask')
    coarse=source[:,::1<<cfg['levels'],::1<<cfg['levels']].copy()
    coarse_packets=[]
    for plane in coarse:
        mode,data=encode_coarse(plane,32768,'minimum')
        coarse_packets.append(bytes([mode])+data)
    entries=[]
    for level in reversed(range(cfg['levels'])):
        volume=np.zeros_like(source[:,::1<<level,::1<<level])
        volume[:,::2,::2]=coarse
        for stage in ('A','B'):
            entries.extend(phase_iter(source,net,cfg,level,stage,volume,mask))
        coarse=volume
    if not np.array_equal(coarse,source):
        raise ValueError('Extraction failed to visit all voxels')
    return coarse_packets,entries

def fit(entries,cfg):
    width=entries[0][1].shape[1]
    coef=np.zeros((18*2*(1+len(cfg['edges'])),width))
    stride=cfg['fit_stride']
    for phase in sorted({entry[6] for entry in entries}):
        subset=[e for e in entries if e[6]==phase]
        p,x,spread,detail,symbols=(np.concatenate([e[j][::stride] for e in subset]) for j in range(5))
        ids=groups(p,phase,detail,cfg)
        order=np.argsort(ids,kind='stable')
        unique,starts=np.unique(ids[order],return_index=True)
        for g,idx in zip(unique,np.split(order,starts[1:])):
            scale=cfg['floor']+cfg['spread']*spread[idx]
            a=x[idx]/scale[:,None]
            b=symbols[idx]/scale
            val=np.zeros(width)
            for _ in range(cfg['iterations']):
                w=np.minimum(1,cfg['huber']/np.maximum(abs(b-a@val),1e-8))
                val=np.linalg.solve((a.T*w)@a+cfg['ridge']*np.eye(width),a.T@(b*w))
            coef[g]=val
    return np.clip(np.rint(coef*128),-2048,2048).astype('<i2')

def encode(source,net,cfg):
    if cfg.get('calibrator'): net.load_calibrator(cfg)
    net.block_guard=bool(cfg.get('block_guard'))
    if cfg.get('slice_order'):
        from slices import extract_slices
        coarse,entries=extract_slices(source,net,cfg)
    else:
        coarse,entries=extract(source,net,cfg)
    coef=fit(entries,cfg)
    header=dict(config=cfg,shape=list(source.shape),checkpoint=PROFILE['checkpoint_sha256'],width=coef.shape[1])
    packets=[pack(json.dumps(header,separators=(',',':'),sort_keys=True).encode()),pack(coef.tobytes())]
    packets.extend(pack(b) for b in coarse)
    counts=AdaptiveRange(cfg['entropy'])
    try:
        for p,x,spread,detail,symbols,k,phase,hints in entries:
            ids=groups(p,phase,detail,cfg)
            if cfg.get('raster'):
                from native import pack_raster
                payload=pack_raster(p,x,ids,coef,symbols+p,k,detail,counts)
            else:
                estimate=prev.corrected(p,x,ids,coef)
                payload=counts.frame(symbols+p-estimate,estimate,k,detail)
            packets.extend((pack(hints),pack(payload)))
    finally:
        counts.close()
    return MAGIC+imagecodecs.brotli_encode(b''.join(packets),level=11)

def decode(data,net):
    if not data.startswith(MAGIC):
        raise ValueError('Invalid stream magic')
    reader=Reader(imagecodecs.brotli_decode(data[len(MAGIC):]))
    header=json.loads(bytes(reader.packet()))
    mask=net.model.trabit_mask
    if list(mask.shape)!=header['shape'] or header['checkpoint']!=PROFILE['checkpoint_sha256']:
        raise ValueError('Invalid stream geometry or checkpoint')
    cfg=header['config']
    if cfg.get('calibrator'): net.load_calibrator(cfg)
    expected_width=(88 if cfg.get('native') else 76)+int(bool(cfg.get('calibrator')))+(12 if cfg.get('raster') else 0)
    if header['width']!=expected_width or cfg['spacing'] not in (1,2,4) or cfg['levels']!=4:
        raise ValueError('Unsupported coefficient width or layout')
    coef=np.frombuffer(reader.packet(),dtype='<i2').reshape(18*2*(1+len(cfg['edges'])),header['width'])
    coarse=np.empty_like(mask[:,::1<<cfg['levels'],::1<<cfg['levels']],dtype='<i2')
    for z in range(len(mask)):
        b=reader.packet()
        coarse[z]=decode_image(b[0],b[1:],coarse.shape[1:],np.dtype('<i2'),32768,16)
    counts=AdaptiveRange(cfg['entropy'])
    try:
        net.block_guard=bool(cfg.get('block_guard'))
        if cfg.get('slice_order'):
            from slices import decode_slices
            coarse=decode_slices(coarse,net,cfg,reader,coef,counts)
        for level in ([] if cfg.get('slice_order') else reversed(range(cfg['levels']))):
            volume=np.zeros_like(mask[:,::1<<level,::1<<level],dtype='<i2')
            volume[:,::2,::2]=coarse
            for stage in ('A','B'):
                for _ in phase_iter(None,net,cfg,level,stage,volume,mask,reader,coef,counts):
                    raise RuntimeError('Unexpected decoder output')
            coarse=volume
    finally:
        counts.close()
    if reader.at!=len(reader.b) or not np.array_equal(coarse!=0,mask):
        raise ValueError('Unconsumed stream or mismatched support')
    return coarse

def configuration(spacing):
    return dict(levels=4,spacing=spacing,quant_step=8,entropy=BASE['entropy'],edges=[650,1050,1350],
                fit_stride=2,floor=32,spread=.02,huber=1,ridge=24,iterations=3)
