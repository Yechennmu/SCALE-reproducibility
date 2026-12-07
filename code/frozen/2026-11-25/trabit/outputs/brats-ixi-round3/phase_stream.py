"""Round-three phase-major codec. Reference slots are supplied by the target-domain M2."""
from data import ROUND
import sys
sys.path.insert(0,str(ROUND))
from volume_codec import flat,np,prev,imagecodecs,pack,Reader,struct,json,AdaptiveRange,encode_coarse,decode_image,slice_order,MAGIC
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
        p,hints=net.predict_at(volume[z],pos,stage,zero,cfg['quant_step'],guard,level,z)
        if cfg.get('native'):
            from native import design_native, neighbors_in_frame
            x,spread,detail,local_scale=design_native(volume,z,pos,stage,p,cfg['radius'])
            if cfg.get('raster'):
                neighbors=neighbors_in_frame(volume.shape[1:],pos,stage)
        else:
            x,spread,detail=design(volume,z,pos,stage,p,finished,mask.shape[1:])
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
            if x.min()>=-32768 and x.max()<=32767: x=x.astype('i2')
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
    header=dict(config=cfg,shape=list(source.shape),checkpoint=net.m2_sha,width=coef.shape[1])
    packets=[pack(json.dumps(header,separators=(',',':'),sort_keys=True).encode()),pack(coef.tobytes())]
    packets.extend(pack(b) for b in coarse)
    counts=AdaptiveRange(cfg['entropy'])
    try:
        for p,x,spread,detail,symbols,k,phase,hints in entries:
            x=x.astype('i4',copy=False)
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
    if list(mask.shape)!=header['shape'] or header['checkpoint']!=net.m2_sha:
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

