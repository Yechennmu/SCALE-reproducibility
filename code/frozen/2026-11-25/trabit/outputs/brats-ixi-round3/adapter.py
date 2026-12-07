"""Domain model routing and reversible cross-dataset envelope."""
from data import *
import sys
sys.path.insert(0,str(ROUND))
import volume_codec as vc
from calibrator import Calibrator
from medlossless.codec_mri_flat import load_checkpoint
from medlossless.predictor import med_prediction
from medlossless.polyphase import med_neighbors
import torch,zstandard as zstd
from time import perf_counter
import phase_stream as stream

TRABIT_CFG=read(ROUND/'protocol.json')['config']
BRATS_PROVENANCE=Path('C:/Users/chenye/Documents/Codex/2026-12-01/masklink-brats-tuning/outputs/independent_split.json')
MAGIC=b'MRI3DOM1'
def base_weights(ds,mode,standalone=False):
    if ds=='brats':
        j=read(BRATS_PROVENANCE);key='t1' if mode=='t1ce' else mode
        return Path(j['checkpoint_paths'][key]),j['checkpoint_sha256'][key]
    key=mode+'-single' if standalone else mode
    r=read(IXI/'frozen_configuration.json')['weights'][key]
    return IXI/r['path'],r['sha256']
def ref_names(ds,mode,standalone):
    if standalone:return (None,None)
    if ds=='brats':
        return {'t1':(None,None),'t1ce':(None,None),'t2':('t1',None),'flair':('t1','t2')}[mode]
    return (None,'T2') if mode=='PD' else (None,None)

def model_weights(ds,mode,standalone,arm):
    if arm=='source':
        return vc.CHECKPOINT,vc.PROFILE['checkpoint_sha256']
    if arm.startswith('joint-'):
        key=mode+'-single' if standalone else mode
        path=HERE/f'{ds}-{arm}-{key}.pt'
        return path,read(HERE/f'{ds}-{arm}.json')['outputs'][path.name]
    return base_weights(ds,mode,standalone)
def config(ds,arm):
    cfg=TRABIT_CFG.copy()
    path=ROUND/cfg['calibrator'] if arm in ('source','zero') else HERE/f'{ds}-{arm}.pt'
    cfg.update(calibrator=path.name,calibrator_sha256=digest(path.read_bytes()))
    return cfg,path

class Network(vc.Network):
    def __init__(self,device,ds,mode,arm,standalone,refs,cal_path):
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        self.device=device
        self.block_guard=True
        self.seconds=self.m2_seconds=self.calibration_seconds=0.
        self.calls=0
        weight,expected=model_weights(ds,mode,standalone,arm)
        if digest(weight.read_bytes())!=expected:raise ValueError('M2 weights differ')
        self.weight=weight
        self.m2_sha=expected
        model,_=load_checkpoint(weight)
        self.model=model.eval().to(device)
        self.ref_names=(None,None) if arm=='source' else ref_names(ds,mode,standalone)
        self.references=[refs[k] if k else None for k in self.ref_names]
        if all(v is None for v in self.references):
            self.model.trabit_zero_reference_cache={}
        self.cal_path=cal_path
    def load_calibrator(self,cfg):
        if getattr(self,'calibrator_digest',None)==cfg['calibrator_sha256']:return
        if digest(self.cal_path.read_bytes())!=cfg['calibrator_sha256']:raise ValueError('Calibrator differs')
        model=Calibrator()
        model.load_state_dict(torch.load(self.cal_path,map_location='cpu',weights_only=True),strict=True)
        self.calibrator=model.eval().to(self.device,memory_format=torch.channels_last)
        self.calibrator_digest=cfg['calibrator_sha256']
    @torch.inference_mode()
    def predict_at(self,plane,pos,stage,zero,step,guard,level,z):
        refs=tuple(zero if v is None else v[z,::1<<level,::1<<level] for v in self.references)
        features,mask=vc.flat.phase_features(plane,stage,refs,None,self.model.value_scale)
        start=perf_counter()
        mean=self.model.flat_outputs(torch.from_numpy(features[None]).to(self.device),torch.from_numpy(mask).to(self.device),pos)[0].cpu().numpy().astype('f8')
        dt=perf_counter()-start
        self.seconds+=dt; self.m2_seconds+=dt;self.calls+=1
        rounded,hints=vc.block_round(mean/step,.016/step,guard)
        return (med_prediction(*med_neighbors(plane,pos,stage))+step*rounded).astype('i4'),hints

def float_extra(a,q):
    if a.dtype==np.dtype('<i2'):return b''
    xor=np.bitwise_xor(a.view('<u4'),q.astype('<f4').view('<u4'))
    return zstd.ZstdCompressor(level=9).compress(xor.tobytes()) if xor.any() else b''
def restore(q,dtype,extra):
    if dtype=='<i2':
        if len(extra):raise ValueError('Unexpected int16 side information')
        return q
    if dtype!='<f4':raise ValueError('Unsupported dtype')
    v=q.astype('<f4')
    if len(extra):
        xor=np.frombuffer(zstd.ZstdDecompressor().decompress(extra,max_output_size=v.nbytes),dtype='<u4').reshape(v.shape)
        v.view('<u4')[:]^=xor
    return v
def encode(a,net,cfg,ds,mode,standalone):
    q=proxy(a);mask=q!=0
    net.model.trabit_mask=mask
    packed=zstd.ZstdCompressor(level=9).compress(np.packbits(mask,bitorder='little').tobytes())
    extra=float_extra(a,q)
    meta=dict(dataset=ds,modality=mode,standalone=standalone,shape=list(a.shape),dtype=a.dtype.str,ref_names=net.ref_names,
              reference_hashes=[digest(v) if v is not None else None for v in net.references])
    payload=stream.encode(q,net,cfg)
    return MAGIC+vc.pack(json.dumps(meta,separators=(',',':')).encode())+vc.pack(packed)+vc.pack(extra)+payload,len(packed),len(extra)
def decode(b,net,cfg):
    if not b.startswith(MAGIC):raise ValueError('Invalid cross-dataset stream')
    r=vc.Reader(b[len(MAGIC):]);meta=json.loads(bytes(r.packet()))
    if meta['reference_hashes']!=[digest(v) if v is not None else None for v in net.references]:raise ValueError('Decoded reference differs')
    count=int(np.prod(meta['shape']))
    m=zstd.ZstdDecompressor().decompress(r.packet(),max_output_size=(count+7)//8)
    net.model.trabit_mask=np.unpackbits(np.frombuffer(m,'u1'),count=count,bitorder='little').reshape(meta['shape']).astype(bool)
    extra=r.packet()
    q=stream.decode(bytes(r.b[r.at:]),net)
    return restore(q,meta['dtype'],extra),q
