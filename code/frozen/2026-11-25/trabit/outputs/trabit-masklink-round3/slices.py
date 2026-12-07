"""Slice-major triangular prediction, with optional two-pass spatial refinement."""
from volume_codec import *
from native import design_native,neighbors_in_frame,unpack_raster

def visit(source,coarse,net,cfg,reader=None,coef=None,counts=None):
    mask=net.model.trabit_mask
    restored=np.zeros(mask.shape,dtype='<i2')
    done=[]
    layout=flat._layout(mask.shape[1:],cfg['levels'])[1]
    for z in slice_order(len(mask),cfg['spacing']):
        if not mask[z].any():
            done.append(z)
            continue
        left=sorted((j for j in done if j<z),reverse=True)[:2]
        right=sorted(j for j in done if j>z)[:2]
        refs=[(left+[None,None])[1],(left+[None])[0],z,*(right+[None,None])[:2]]
        bracket=int(bool(left))+int(bool(right))
        layer=coarse[z]
        for level,shape,stage,positions in layout:
            step=1<<level
            if stage=='A':
                vol=np.zeros((5,*shape),dtype='<i2')
                for j,idx in enumerate(refs):
                    if j!=2 and idx is not None:
                        vol[j]=restored[idx,::step,::step]
                vol[2,::2,::2]=layer
                zero=np.zeros(shape,dtype='<i2')
            pos=positions[mask[z,::step,::step][tuple(positions.T)]]
            if stage=='B':
                color=pos[:,0]%2
            else:
                color=(pos[:,0]//2+pos[:,1]//2)%2
            splits=[pos[color==j] for j in range(2)] if cfg['subphases']==2 else [pos]
            for sites in splits:
                if not len(sites): continue
                fg=None if reader is None else Reader(reader.packet())
                p,h1=net.predict(vol[2],sites,stage,zero,cfg['quant_step'],None if fg is None else fg.packet())
                mu,k,h2=net.calibrated(vol,2,sites,level,stage,cfg,None if fg is None else fg.packet())
                if fg and fg.at!=len(fg.b): raise ValueError('Trailing rounding hints')
                x,spread,detail,_=design_native(vol,2,sites,stage,p,cfg['radius'])
                x=np.column_stack((x,mu-p))
                group_phase=(2*min(level,2)+int(stage=='B'))*3+bracket
                adjacent=neighbors_in_frame(shape,sites,stage)
                if reader is None:
                    y=source[z,::step,::step][tuple(sites.T)].astype('i4')
                    x=np.column_stack((x,np.where(adjacent>=0,y[adjacent]-p[:,None],0)))
                    yield p,x,spread,detail,y-p,k,group_phase,pack(h1)+pack(h2)
                else:
                    idx=groups(p,group_phase,detail,cfg)
                    y=unpack_raster(p,x,idx,coef,adjacent,k,detail,reader.packet(),counts)
                vol[2,sites[:,0],sites[:,1]]=y
            layer=vol[2]
        restored[z]=layer
        done.append(z)
    return restored

def extract_slices(source,net,cfg):
    if source.dtype.str!='<i2' or not np.array_equal(source!=0,net.model.trabit_mask):
        raise ValueError('Native source or mask mismatch')
    coarse=source[:,::1<<cfg['levels'],::1<<cfg['levels']]
    packets=[]
    for plane in coarse:
        mode,data=encode_coarse(plane,32768,'minimum')
        packets.append(bytes([mode])+data)
    return packets,list(visit(source,coarse,net,cfg))

def decode_slices(coarse,net,cfg,reader,coef,counts):
    iterator=visit(None,coarse,net,cfg,reader,coef,counts)
    try:
        next(iterator)
    except StopIteration as end:
        return end.value
    raise RuntimeError('Unexpected decoder output')
