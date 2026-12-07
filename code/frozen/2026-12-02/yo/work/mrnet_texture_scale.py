"""Per-volume statistical scale model for the fixed directional intensity predictor."""
from mrnet_lattice import (np, codec, ZIP, UNZIP, design, predicted, causal, tile_ids,
                           NCLASS, native, library)
from mrnet_cdf_fit import Fit, adjust, NCTX, NBIN

LOG=np.rint(8*np.log2(1+np.arange(2049))).astype("i2")
MEANS=.5*2**(np.arange(36)/4)
GRAY_EDGES=(3,7,14,30,60,120,200)


def average3(x):
    h,w=x.shape
    pad=np.pad(x,1,mode="edge")
    return (sum(pad[i:i+h,j:j+w] for i in range(3) for j in range(3))+4)//9


def texture(known,z,base):
    k=known[z].astype("i4")
    h,w=k.shape
    pad=np.pad(k,2,mode="edge")
    def at(r,c): return pad[2+r:2+r+h,2+c:2+c+w]
    left,right=k,at(0,1)
    ave=(left+right+1)//2
    dx=abs(left-right)
    vertical=(abs(at(-1,0)-at(1,0))+abs(at(-1,1)-at(1,1))+1)//2
    diagonal=np.minimum(abs(at(-1,0)-at(1,1)),abs(at(1,0)-at(-1,1)))
    bend_x=(abs(2*left-at(0,-1)-right)+abs(2*right-left-at(0,2))+1)//2
    bend_y=(abs(2*left-at(-1,0)-at(1,0))+abs(2*right-at(-1,1)-at(1,1))+1)//2
    other=known[max(0,z-1)].astype("i4")
    next_plane=known[min(len(known)-1,z+1)].astype("i4")
    along_z=(abs(k-other)+abs(k-next_plane)+1)//2
    brightness=LOG[base]
    return np.stack([np.full_like(base,8),brightness,np.maximum(brightness-24,0),
         np.maximum(brightness-40,0),LOG[255-base],LOG[dx],LOG[vertical],LOG[diagonal],
         LOG[abs(base-ave)],LOG[bend_x],LOG[bend_y],LOG[average3(bend_x)],
         LOG[average3(bend_y)],LOG[average3(dx)],LOG[average3(along_z)]],axis=-1).astype("i2")


def fit_model(batches):
    x=np.concatenate([b[0] for b in batches]).astype("f8")/8
    y=np.concatenate([b[1] for b in batches]).astype("f8")
    activity=np.concatenate([b[2] for b in batches])
    model=np.zeros((5,x.shape[1]),"<i2")
    for group in range(5):
        use=activity==group
        if np.count_nonzero(use)<4*x.shape[1]: use=np.ones(len(x),bool)
        if not use.any(): continue
        a=x[use]
        error=y[use]
        # Quasi-likelihood for E[|error| | decoded features], with a log link.
        beta=np.zeros(x.shape[1])
        beta[0]=np.log(max(.5,error.mean()))
        ridge=np.eye(len(beta))*max(2,len(a)*.0008)
        for _ in range(8):
            ratio=error*np.exp(-(a@beta).clip(-2,6))
            grad=a.T@(ratio-1)-ridge@beta
            hess=(a.T*np.maximum(.15,ratio))@a+ridge
            step=np.linalg.solve(hess,grad)
            beta+=step/max(1,np.max(abs(a@step),initial=0)/1.25)
        units=beta*(4/np.log(2))
        units[0]+=4
        model[group]=np.rint(units*128).clip(-32767,32767)
    return model


def quantized_scales(x,model):
    return ((x.astype("i4")@model.astype("i4").T+512)//1024).clip(-10,45).astype("i2")


def offsets(sums,counts,shrink):
    return np.rint(4*np.log2((sums+shrink)/(counts+shrink))).clip(-16,16).astype("i1")


def fit_offsets(q,base,activity,tile,error,mask):
    bands=np.searchsorted(GRAY_EDGES,base)
    level=np.take_along_axis(q,activity[...,None],axis=2)[...,0]
    ratio=error[mask]/MEANS[level[mask].clip(0,35)]
    key=bands[mask]
    brightness=offsets(np.bincount(key,weights=ratio,minlength=8),np.bincount(key,minlength=8),24)
    ratio=error[mask]/MEANS[(level[mask]+brightness[key]).clip(0,35)]
    nt=int(tile.max())+1
    local=offsets(np.bincount(tile[mask],weights=ratio,minlength=nt),np.bincount(tile[mask],minlength=nt),16)
    return brightness.tobytes()+local.tobytes()


def scales(q,base,tile,extra):
    brightness=np.frombuffer(extra,"i1",8)
    tiles=np.frombuffer(extra,"i1",offset=8)
    return np.ascontiguousarray((q+brightness[np.searchsorted(GRAY_EDGES,base),None]+tiles[tile,None]).clip(0,35),"i2")


def means(raw,known):
    n=design(known,0)[1].shape[2]
    co=np.frombuffer(UNZIP.decompress(raw,max_output_size=2*(n+8)*NCLASS),"<i2")
    return co[:NCLASS*n].reshape(NCLASS,n),co[NCLASS*n:].reshape(NCLASS,8)


def encode_plane(known,target,priors,tables,old,ordered_mask=False):
    r=codec.Reader(old)
    packed_means,packed_mask=bytes(r.packet()),bytes(r.packet())
    active=target!=0
    if not np.array_equal(codec.mask_unpack(packed_mask,known.shape),active):
        raise ValueError("Frozen detail support differs from target")
    if ordered_mask:
        from mrnet_mask_order import encode
        packed_mask=encode(active,known,packed_mask)
    c1,c2=means(packed_means,known)
    batches=[]
    slices=[]
    prev=np.zeros(known.shape[1:],"i4")
    for z,obs in enumerate(target):
        center,x,g,_=design(known,z)
        base=predicted(center,x,g,c1)
        err=obs-base
        ar,band=causal(err,prev)
        final=predicted(base,ar,g,c2)
        prev=err
        t=texture(known,z,base)
        abserr=abs(obs-final)
        idx=np.flatnonzero(active[z])[::4]
        batches.append((t.reshape(-1,t.shape[-1])[idx],abserr.ravel()[idx],band.ravel()[idx]))
        slices.append((t,base,final,band,abserr))
    model=fit_model(batches)
    counts=Fit()
    tile=tile_ids(known.shape[1:])
    side=[]
    pending=[]
    for z,(t,base,final,band,abserr) in enumerate(slices):
        q=quantized_scales(t,model)
        m=active[z]
        meta=fit_offsets(q,base,band,tile,abserr,m)
        side.append(meta)
        q=scales(q,base,tile,meta)
        index=np.take_along_axis(q,band[...,None],axis=2)[...,0][m]
        vals,centers=target[z][m].astype("i4"),final[m]
        counts.add(tables[z],index,centers,vals)
        pending.append((index,centers,vals))
    calibration=counts.finish()
    packets=[packed_means,packed_mask,ZIP.compress(model.tobytes()),ZIP.compress(calibration),ZIP.compress(b"".join(side))]
    for z,(ss,centers,vals) in enumerate(pending):
        table=adjust(tables[z],calibration)
        low=table[ss,centers,vals-1]
        freq=table[ss,centers,vals]-low
        buf=np.empty(3*len(vals)+16,"u1")
        start=native().pack_symbols(len(vals),low.ctypes.data,freq.ctypes.data,buf.ctypes.data,len(buf))
        if start<0: raise ValueError("Texture rANS encoding failed")
        packets.append(buf[start:].tobytes())
    return b"".join(codec.PACK(p) for p in packets)


def decode_plane(known,payload,priors,tables,ordered_mask=False):
    r=codec.Reader(payload)
    c1,c2=means(bytes(r.packet()),known)
    mask_packet=bytes(r.packet())
    if ordered_mask:
        from mrnet_mask_order import decode
        mask=np.ascontiguousarray(decode(mask_packet,known),"u1")
    else:
        mask=np.ascontiguousarray(codec.mask_unpack(mask_packet,known.shape),"u1")
    model=np.frombuffer(UNZIP.decompress(bytes(r.packet()),max_output_size=150),"<i2").reshape(5,15)
    calibration=UNZIP.decompress(bytes(r.packet()),max_output_size=NCTX*NBIN)
    tile=tile_ids(known.shape[1:])
    stride=int(8+tile.max()+1)
    meta=UNZIP.decompress(bytes(r.packet()),max_output_size=len(known)*stride)
    if len(meta)!=len(known)*stride: raise ValueError("Bad local scale header")
    prev=np.zeros(known.shape[1:],"i4")
    target=np.empty(known.shape,"u1")
    for z,obs in enumerate(target):
        center,x,g,_=design(known,z)
        base=predicted(center,x,g,c1)
        q=quantized_scales(texture(known,z,base),model)
        ss=scales(q,base,tile,meta[z*stride:(z+1)*stride])
        table=adjust(tables[z],calibration)
        data=np.frombuffer(r.packet(),"u1")
        status=library().refine(data.ctypes.data,len(data),*base.shape,
                    *[a.ctypes.data for a in (mask[z],base,g,c2,prev,ss,table,obs)])
        if status: raise ValueError(f"Texture rANS recovery failed ({status})")
        prev=obs-base
    if r.at!=len(r.b): raise ValueError("Trailing texture payload")
    both=np.empty((*known.shape[:2],2*known.shape[2]),"u1")
    both[:,:,::2],both[:,:,1::2]=known,target
    return both
