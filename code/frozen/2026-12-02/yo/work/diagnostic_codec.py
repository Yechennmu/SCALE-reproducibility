"""Experimental phase-major codec using the frozen predictors and libraries."""
from contextlib import contextmanager
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace
import json

from study_inputs import *
import adapter as domain_codec
from adapter import vc
from medlossless.rice_codec import rice_encode, rice_decode, MAX_K
from medlossless.no_anchor_rice import mix_scale, quantize_scale
from entropy_geometry import components as scale_components
from medlossless.polyphase import med_neighbors
from medlossless.predictor import med_prediction
from native import design_native, neighbors_in_frame, components as raster_components, lib
from tuned_codec import corrected
from prepare_diagnostics import DomainCalibrator, NORMALIZATION
import numpy as np
import torch
import zstandard as zstd

PACK = vc.pack
Reader = vc.Reader
MAGIC = b'MLAB0001'
SETTINGS = read(TRABIT/'protocol.json')['config']


def config(dataset, *, m2=True, intensity=True, scale=True, adapt='volume', entropy='arithmetic',
           history=None, references=True, arm=None, support='independent', probability='full'):
    if arm is None:
        arm = {'brats':'cal10800','ixi':'joint-cal10800'}.get(dataset,'final')
    return dict(dataset=dataset,m2=m2,intensity=intensity,scale=scale,adapt=adapt,entropy=entropy,
                history=history,references=references,arm=arm,support=support,probability=probability)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def assets(cfg, mode):
    dataset = cfg['dataset']
    files = {}
    if dataset == 'trabit':
        if cfg['m2']:
            weight = STUDY/'checkpoints/wide-selected.pt' if cfg['arm']=='wide' else vc.CHECKPOINT
            files['m2'] = weight
        if cfg['intensity'] or cfg['scale']:
            files['calibrator'] = TRABIT/SETTINGS['calibrator']
        if not cfg['m2'] or cfg['arm']=='wide':
            files['template'] = STUDY/'checkpoints/trabit-mask.packbits'
    else:
        if cfg['m2']:
            files['m2'] = domain_codec.model_weights(dataset,mode,False,cfg['arm'])[0]
        if cfg['intensity'] or cfg['scale']:
            files['calibrator'] = domain_codec.config(dataset,cfg['arm'])[1]
    if cfg['adapt']=='global':
        files['global_coefficients'] = STUDY/'checkpoints'/f'ixi-global-{mode}.npy'
    return files


def final_config(cfg, mode):
    settings = deepcopy(SETTINGS)
    if cfg['dataset']!='trabit':
        settings = domain_codec.config(cfg['dataset'],cfg['arm'])[0].copy()
    return settings


class Predictor:
    def __init__(self,cfg,mode,device,ref_volumes,support,preset=None):
        ds = cfg['dataset']
        if preset is None:
            identity = assets(cfg,mode)
            opts = final_config(cfg,mode)
        else:
            identity = {key:Path(info['path']) for key,info in preset['assets'].items()}
            opts = preset['settings']
        self.identity = {k:digest(p) for k,p in identity.items()}
        self.device = device
        self.seconds = {'m2':0.,'calibrator':0.,'features':0.,'scale':0.}
        self.cfg = cfg
        self.reference_names = (None,None)
        self.source_reference_names = (None,None)
        self.refs = (None,None)
        self.m2 = None
        self.calibrator = None
        if ds=='trabit':
            if cfg['m2'] and cfg['arm']=='final':
                self.m2 = vc.Network(device)
                template = self.m2.model.trabit_mask
            else:
                raw = zstd.ZstdDecompressor().decompress(identity['template'].read_bytes())
                template = np.unpackbits(np.frombuffer(raw,'u1'),bitorder='little',count=176*208*176).reshape(176,208,176).astype(bool)
                if cfg['m2']:
                    self.m2 = vc.Network(device)
                    model,_ = domain_codec.load_checkpoint(identity['m2'])
                    model.trabit_zero_reference_cache = {}
                    self.m2.model = model.eval().to(device)
            self.mask = np.asarray(template,dtype=bool)
            self.calibrator = self.m2
        else:
            self.mask = support
            if cfg['m2']:
                # Supply zero references when a frozen multi-modal M2 is intervened on.
                self.source_reference_names = (None,None) if cfg['arm']=='source' else domain_codec.ref_names(ds,mode,False)
                input_refs = {m:ref_volumes[m] if cfg['references'] else np.broadcast_to(np.int16(0),support.shape)
                              for m in self.source_reference_names if m}
                self.reference_names = self.source_reference_names if cfg['references'] else (None,None)
                self.refs = tuple(input_refs.get(m) for m in self.reference_names)
                cal_path = domain_codec.config(ds,cfg['arm'])[1]
                self.m2 = domain_codec.Network(device,ds,mode,cfg['arm'],False,input_refs,cal_path)
            self.calibrator = self.m2
        if cfg['intensity'] or cfg['scale']:
            if self.calibrator is None:
                torch.backends.cudnn.allow_tf32=False
                torch.backends.cuda.matmul.allow_tf32=False
                torch.backends.cudnn.benchmark=False
                torch.backends.cudnn.deterministic=True
                if self.identity['calibrator']!=opts['calibrator_sha256']:
                    raise ValueError('Calibrator differs from configured checkpoint')
                if 'normalization' in identity:
                    model = DomainCalibrator(NORMALIZATION.unpack(identity['normalization'].read_bytes()))
                else:
                    model = domain_codec.Calibrator()
                model.load_state_dict(torch.load(identity['calibrator'],map_location='cpu',weights_only=True))
                model.eval().to(device,memory_format=torch.channels_last)
                self.calibrator = SimpleNamespace(calibrator=model)
            else:
                self.calibrator.block_guard = True
                self.calibrator.load_calibrator(opts)
        self.settings = opts
        if self.m2 is not None:
            self.m2.block_guard = True

    def predict(self,plane,z,level,stage,pos,zero,guard):
        start = perf_counter()
        base = med_prediction(*med_neighbors(plane,pos,stage)).astype('i4')
        if self.m2 is None:
            result,hints = base,b''
        elif self.cfg['dataset']=='trabit':
            result,hints = self.m2.predict(plane,pos,stage,zero,self.settings['quant_step'],guard)
        else:
            result,hints = self.m2.predict_at(plane,pos,stage,zero,self.settings['quant_step'],guard,level,z)
        self.seconds['m2'] += perf_counter()-start
        return base,result,hints

    def calibrate(self,volume,z,pos,level,stage,active,guard):
        # Optimize absent heads out of the rounding payload while preserving the trained trunk.
        start = perf_counter()
        planes = np.zeros((5,*volume.shape[1:]),dtype='<i2')
        for dz in active:
            if 0<=z+dz<len(volume):
                planes[2+dz] = volume[z+dz]
        model = self.calibrator.calibrator
        with torch.inference_mode():
            tensor = torch.from_numpy(planes[None]).to(self.device,dtype=torch.float32,memory_format=torch.channels_last)
            mean,scale = model(tensor,level,int(stage=='B'))
            ij = torch.as_tensor(pos.copy(),device=self.device).T
            values = torch.stack((mean[0,ij[0],ij[1]],scale[0,ij[0],ij[1]])).cpu().numpy().astype('f8')
        h = Reader(guard) if guard is not None else None
        outputs = {}
        hints = []
        if self.cfg['intensity']:
            q = self.settings['quant_step']
            mu,b = vc.block_round(values[0]/q,.016/q,None if h is None else h.packet())
            outputs['intensity'] = mu*q
            hints.append(PACK(b))
        if self.cfg['scale']:
            k,b = vc.block_round(5.+self.settings['scale_bins']*values[1],.0002,None if h is None else h.packet())
            outputs['scale'] = k.clip(0,10).astype('u1')
            hints.append(PACK(b))
        if h is not None and h.at!=len(h.b):
            raise ValueError('Unconsumed neural rounding information')
        self.seconds['calibrator'] += perf_counter()-start
        return outputs,b''.join(hints)


def restrict_features(x,history):
    if history is None:
        return
    for i,dz in enumerate((-1,1,-2,2)):
        if dz>0 or -dz>history:
            x[:,16+17*i:16+17*(i+1)] = 0
    x[:,84:88] = 0


def frame_inputs(net,volume,z,level,stage,pos,zero,finished,guard):
    cfg,settings = net.cfg,net.settings
    reader = Reader(guard) if guard is not None else None
    base,p,hints = net.predict(volume[z],z,level,stage,pos,zero,None if reader is None else reader.packet())
    stored_calibrator_hints = None if reader is None else reader.packet()
    active = (0,-1,1,-2,2) if cfg['history'] is None else tuple(range(-min(2,cfg['history']),1))
    available = [dz for dz in (-1,1,-2,2) if dz in active and z+dz in finished]
    bracket = int(-1 in available)+int(1 in available)
    phase = (2*min(level,2)+int(stage=='B'))*3+bracket
    start = perf_counter()
    x,spread,detail,_ = design_native(volume,z,pos,stage,p,settings['radius'])
    restrict_features(x,cfg['history'])
    if cfg['history']==4:
        # Extend the explicit statistical predictor with two causal center samples.
        columns=[]
        for dz in (-3,-4):
            v=volume[z+dz][tuple(pos.T)] if z+dz in finished else p
            columns.append(np.where(v!=0,v-p,0))
        x=np.column_stack((x,*columns))
    neighbors = neighbors_in_frame(volume.shape[1:],pos,stage)
    net.seconds['features'] += perf_counter()-start
    calibrator_hints = b''
    outputs={}
    if cfg['intensity'] or cfg['scale']:
        outputs,calibrator_hints=net.calibrate(volume,z,pos,level,stage,active,stored_calibrator_hints)
    elif stored_calibrator_hints:
        raise ValueError('Unexpected calibrator rounding information')
    if cfg['intensity']:
        x=np.column_stack((x,outputs['intensity']-p))
    start=perf_counter()
    rice=vc.PROFILE['rice_mixed']['phases'][level][stage=='B']
    geometry=vc.PROFILE['geometry_mixed'][level][stage=='B']
    near=volume[z+available[0]] if available else None
    same,last=scale_components(volume[z],near,pos,stage,0,geometry)
    k_base=quantize_scale(mix_scale(same,last,rice[0]),*rice[1:]).astype('u1')
    k=outputs.get('scale',k_base)
    net.seconds['scale']+=perf_counter()-start
    if reader is not None and reader.at!=len(reader.b):
        raise ValueError('Unconsumed rounding information')
    return base,p,x,spread,detail,neighbors,k,k_base,phase,PACK(hints)+PACK(calibrator_hints)


def phases(net,coarse,source=None,state=None,reader=None,coef=None):
    mask,settings = net.mask,net.settings
    background = net.cfg.get('constant_value', 0)
    for level in reversed(range(settings['levels'])):
        step=1<<level
        current_mask=mask[:,::step,::step]
        volume=np.zeros(current_mask.shape,'<i2')
        volume[:,::2,::2]=coarse
        zero=np.zeros(volume.shape[1:],'<i2')
        for stage in ('A','B'):
            positions=next(p for lev,_,s,p in vc.flat._layout(tuple(mask.shape[1:]),settings['levels'])[1]
                           if lev==level and s==stage)
            finished=set()
            for z in vc.slice_order(len(volume),settings['spacing']):
                active = current_mask[z][tuple(positions.T)]
                pos = positions[active]
                if len(pos):
                    guard=None if reader is None else reader.packet()
                    base,p,x,spread,detail,neighbors,k,k_base,phase,hints=frame_inputs(
                        net,volume,z,level,stage,pos,zero,finished,guard)
                    if reader is None:
                        y=source[z,::step,::step][tuple(pos.T)].astype('i4')
                        x=np.column_stack((x,np.where(neighbors>=0,y[neighbors]-p[:,None],0)))
                        if x.min()>=-32768 and x.max()<=32767:
                            x=x.astype('<i2')
                        yield p,x,spread,detail,y-p,k,phase,hints,base,level,stage,z,k_base
                    else:
                        idx=np.zeros(len(p),'i4') if net.cfg['adapt']=='one_group' else vc.groups(p,phase,detail,settings)
                        y=decode_frame(state,reader.packet(),p,x,idx,coef,neighbors,k,detail)
                    volume[z,pos[:,0],pos[:,1]]=y
                if background:
                    # Restore known constants at their normal causal position.
                    omitted = positions[~active]
                    volume[z,omitted[:,0],omitted[:,1]] = background
                finished.add(z)
        coarse=volume
    if source is not None and not np.array_equal(coarse,source):
        raise ValueError('Experimental phase coverage failed')
    return coarse


@contextmanager
def entropy_state(cfg,settings,measure=False):
    state=None
    if cfg['entropy']=='arithmetic':
        if cfg['probability']=='full' and not measure:
            state=vc.AdaptiveRange(settings['entropy'])
        else:
            from probability import ControlledRange
            mode='full-audit' if cfg['probability']=='full' else cfg['probability']
            state=ControlledRange(settings['entropy'],mode)
    try:
        yield state
    finally:
        if state is not None:
            state.close()


def encode_frame(state,p,x,idx,coef,y,k,detail):
    static = raster_components(p,x,idx,coef)[2]
    estimate = corrected(p,x,idx,coef).astype('i4')
    delta=(y-estimate).astype('<i2').astype('i4')
    if state is None:
        payload=rice_encode(delta,k.clip(0,MAX_K))
    else:
        mapped=(delta+static).astype('<i2').astype('i4')
        payload=state.frame(mapped-static,static,k,detail)
    return payload,estimate,static


def decode_frame(state,payload,p,x,idx,coef,neighbors,k,detail):
    idx,dot,static=raster_components(p,x,idx,coef)
    if state is None:
        delta=rice_decode(payload,k.clip(0,MAX_K),len(p)).astype('i4')
        # The recovery DLL receives centered residuals instead of wrapped targets.
        residual=delta
    else:
        residual=state.frame(np.empty(len(p),'i4'),static,k,detail,payload)
        residual=(residual+static).astype('<i2').astype('i4')-static
    y=np.empty(len(p),'i4')
    lib.recover(residual.ctypes.data,p.ctypes.data,static.ctypes.data,dot.ctypes.data,
                coef.ctypes.data,idx.ctypes.data,neighbors.ctypes.data,len(p),coef.shape[1],neighbors.shape[1],y.ctypes.data)
    return y


def mask_pack(mask):
    return zstd.ZstdCompressor(level=9).compress(np.packbits(mask,bitorder='little').tobytes())


def mask_unpack(data,shape):
    count=int(np.prod(shape))
    raw=zstd.ZstdDecompressor().decompress(data,max_output_size=(count+7)//8)
    return np.unpackbits(np.frombuffer(raw,'u1'),count=count,bitorder='little').reshape(shape).astype(bool)


def unwrap_brotli(data):
    # imagecodecs' default estimate rejects highly compressible payloads.
    try:
        return vc.imagecodecs.brotli_decode(data)
    except vc.imagecodecs.BrotliError:
        size=max(16384,len(data)*128)
        while size<=512*1024**2:
            try:
                return vc.imagecodecs.brotli_decode(data,out=size)
            except vc.imagecodecs.BrotliError:
                size*=2
        raise


def extract(a,net):
    q=domain.proxy(a)
    background = net.cfg.get('constant_value', 0)
    if np.any((q!=background)&~net.mask):
        raise ValueError('Support omits a voxel that differs from the declared constant')
    stride=1<<net.settings['levels']
    coarse=q[:,::stride,::stride].copy()
    start=perf_counter()
    if background:
        supports = net.mask[:, ::stride, ::stride]
        compressor = zstd.ZstdCompressor(level=3)
        packets = [compressor.compress(plane[active].tobytes()) for plane, active in zip(coarse, supports)]
    else:
        packets=[bytes([m])+b for m,b in (vc.encode_coarse(plane,32768,'minimum') for plane in coarse)]
    coarse_seconds=perf_counter()-start
    entries=list(phases(net,coarse,q))
    return packets,entries,coarse_seconds


def encode(a,net,mode,prepared=None,fit_cache=None,observe=False,audit=None):
    cfg,settings=net.cfg,net.settings
    start=perf_counter()
    if prepared is None:
        prepared=extract(a,net)
    coarse,entries,coarse_seconds=prepared
    width=100+int(cfg['intensity'])+2*int(cfg['history']==4)
    shape=(18*2*(len(settings['edges'])+1),width)
    fit_start=perf_counter()
    if cfg['adapt']=='global':
        coef=np.load(assets(cfg,mode)['global_coefficients'],allow_pickle=False)
    elif cfg['adapt']=='off' or not entries:
        coef=np.zeros(shape,'<i2')
    elif fit_cache is not None and 'coef' in fit_cache:
        coef=fit_cache['coef']
    else:
        if cfg['adapt']=='one_group':
            merged=[(*entry[:6],0,*entry[7:]) for entry in entries]
            # Pooled robust fit uses the same scale, loss, iterations and stratum sampling.
            from analysis_metrics import fit_single
            coef=fit_single([merged],settings).reshape(1,width)
        else:
            coef=vc.fit(entries,settings)
        if fit_cache is not None:
            fit_cache['coef']=coef
    fit_seconds=perf_counter()-fit_start
    packed_coef=coef.tobytes() if cfg['adapt'] in ('volume','one_group') else b''
    headers=dict(config=cfg,mode=mode,shape=list(a.shape),dtype=a.dtype.str,assets=net.identity,
                 refs=[sha_bytes(x) if x is not None else None for x in net.refs],width=width)
    head=json.dumps(headers,separators=(',',':'),sort_keys=True).encode()
    q=domain.proxy(a)
    mask=mask_pack(net.mask) if cfg['dataset']!='trabit' and cfg['support']!='shared' else b''
    extra=domain_codec.float_extra(a,q)
    packets=[PACK(head),PACK(packed_coef),*(PACK(b) for b in coarse)]
    stats=None
    if observe:
        from analysis_metrics import VolumeMetrics
        stats=VolumeMetrics()
    entropy_start=perf_counter()
    frame_bytes=hints_bytes=0
    for_frame=0
    event_statistics=None
    with entropy_state(cfg,settings,measure=observe and cfg['entropy']=='arithmetic') as state:
        for p,x,spread,detail,symbols,k,phase,hints,base,level,stage,z,k_base in entries:
            x=x.astype('i4',copy=False)
            ids=np.zeros(len(p),'i4') if cfg['adapt']=='one_group' else vc.groups(p,phase,detail,settings)
            y=symbols+p
            payload,estimate,static=encode_frame(state,p,x,ids,coef,y,k,detail)
            frame_bytes+=len(payload)
            hints_bytes+=len(hints)
            packets.extend((PACK(hints),PACK(payload)))
            for_frame+=1
            if stats is not None:
                stats.update(p,x,base,y,estimate,static,k,k_base,detail,level,stage,z,cfg)
            if audit is not None:
                audit.update(p, x, base, y, estimate, static, k, detail, settings)
        if hasattr(state,'stats'):
            event_statistics=state.stats()
    entropy_seconds=perf_counter()-entropy_start
    start_brotli=perf_counter()
    inner=b''.join(packets)
    outer=vc.imagecodecs.brotli_encode(inner,level=11)
    data=MAGIC+PACK(mask)+PACK(extra)+outer
    ledger=dict(header_bytes=len(head),mask_bytes=len(mask),float_bytes=len(extra),
                coefficient_raw_bytes=len(packed_coef),coefficient_count=len(packed_coef)//2,
                coefficient_bits=16,coefficient_divisor=128,coarse_bytes=sum(map(len,coarse)),
                entropy_bytes=frame_bytes,rounding_bytes=hints_bytes,frames=for_frame,
                inner_bytes=len(inner),brotli_bytes=len(outer),physical_bytes=len(data),
                coarse_seconds=coarse_seconds,fit_seconds=fit_seconds,entropy_seconds=entropy_seconds,
                brotli_seconds=perf_counter()-start_brotli,codec_seconds=perf_counter()-start,
                timings=net.seconds.copy(),probability_events=event_statistics)
    if audit is not None:
        # Brotli captures joint redundancy. This is a conditional byte difference.
        without_coefficients = b''.join((packets[0], PACK(b''), *packets[2:]))
        ledger['coefficient_brotli_marginal_bytes'] = len(outer) - len(
            vc.imagecodecs.brotli_encode(without_coefficients, level=11))
    return data,ledger,None if stats is None else stats.result(),coef


def decode(data,device,ref_volumes,shared_mask=None,presets=None,expected_stream=None):
    if not data.startswith(MAGIC):
        raise ValueError('Experimental stream magic mismatch')
    top=Reader(data[len(MAGIC):])
    mask=top.packet()
    extra=top.packet()
    reader=Reader(unwrap_brotli(top.b[top.at:]))
    hdr=json.loads(bytes(reader.packet()))
    cfg=hdr['config']
    background = cfg.get('constant_value', 0)
    preset=None
    if presets is not None:
        preset=presets.get(cfg['dataset'])
        if preset is None or cfg!=preset['config'] or hdr['mode'] not in preset['modalities']:
            raise ValueError('Stream is outside the configured release')
    if expected_stream is not None and (cfg['dataset'],hdr['mode'])!=expected_stream:
        raise ValueError('Stream dataset or modality does not match its test slot')
    support=None if cfg['dataset']=='trabit' else mask_unpack(mask,hdr['shape']) if shared_mask is None else shared_mask
    net=Predictor(cfg,hdr['mode'],device,ref_volumes,support,preset)
    if hdr['assets']!=net.identity or hdr['shape']!=list(net.mask.shape):
        raise ValueError('Stream asset hashes or grid differ')
    if hdr['refs']!=[sha_bytes(x) if x is not None else None for x in net.refs]:
        raise ValueError('Required references differ')
    payload=reader.packet()
    shape=(18*2*(len(net.settings['edges'])+1),hdr['width'])
    if cfg['adapt']=='global':
        coef=np.load(assets(cfg,hdr['mode'])['global_coefficients'],allow_pickle=False)
    elif cfg['adapt']=='off':
        coef=np.zeros(shape,'<i2')
    else:
        coef=np.frombuffer(payload,'<i2').reshape((1,hdr['width']) if cfg['adapt']=='one_group' else shape)
    if cfg['adapt']=='one_group':
        coef=np.broadcast_to(coef,shape).copy()
    stride=1<<net.settings['levels']
    coarse=np.empty_like(net.mask[:,::stride,::stride],dtype='<i2')
    if background:
        decoder = zstd.ZstdDecompressor()
        for plane, active in zip(coarse, net.mask[:, ::stride, ::stride]):
            size = 2 * np.count_nonzero(active)
            raw = decoder.decompress(reader.packet(), max_output_size=size)
            if len(raw) != size:
                raise ValueError('Coarse support differs from its integer payload')
            plane.fill(background)
            plane[active] = np.frombuffer(raw, dtype='<i2')
    else:
        for z in range(len(coarse)):
            b=reader.packet()
            coarse[z]=vc.decode_image(b[0],b[1:],coarse.shape[1:],np.dtype('<i2'),32768,16)
    with entropy_state(cfg,net.settings) as state:
        process=phases(net,coarse,state=state,reader=reader,coef=coef)
        try:
            next(process)
        except StopIteration as done:
            q=done.value
        else:
            raise RuntimeError('Unexpected decoder yield')
    if reader.at!=len(reader.b) or np.any((q!=background)&~net.mask):
        raise ValueError('Unconsumed packets or support mismatch')
    return domain_codec.restore(q,hdr['dtype'],extra),q
