"""Losslessly refine an A6 anchor grid one spatial direction at a time."""
from mrnet_uint8 import (a6, codec, ct, np, make_preset, Frames, install, native,
                         prior_bytes, cdf_for, load, hash_array)
from functools import lru_cache
from pathlib import Path
from struct import Struct
import json
import sys
import zstandard as zstd

HERE = Path(__file__).resolve().parent
SCRATCH = HERE / "mrnet-lattice"
OUT = HERE.parent / "outputs/mrnet-coronal-lattice"
MAGIC = b"MLMRAX01"
HEADER = Struct("<8sB3H")
ZIP = zstd.ZstdCompressor(level=12)
UNZIP = zstd.ZstdDecompressor()
OFFSETS = ((0,-1),(-1,0),(-1,-1),(-1,1),(0,-2),(-2,0))
NCLASS = 36


@lru_cache(1)
def library():
    dll = ct.CDLL(str(SCRATCH / "mrnet_lattice.dll"))
    dll.refine.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,ct.c_int]+[ct.c_void_p]*8
    return dll


def anchor_encode(volume, prior):
    preset = make_preset(0)
    mask = volume != 0
    net = codec.Predictor(preset["config"],"coronal","cuda",{},mask,preset=preset)
    with install(Frames(mask,preset["settings"],prior)):
        stream, *_ = codec.encode(volume.astype("<i2"),net,"coronal")
    return stream


def anchor_decode(stream, shape, prior):
    if not stream.startswith(codec.MAGIC):
        raise ValueError("Invalid A6 anchor")
    mask = codec.mask_unpack(bytes(codec.Reader(stream[len(codec.MAGIC):]).packet()),shape)
    preset = make_preset(0)
    with install(Frames(mask,preset["settings"],prior)):
        rec,_ = codec.decode(stream,"cuda",{},presets={"mrnet":preset},expected_stream=("mrnet","coronal"))
    if rec.shape != shape or rec.min()<0 or rec.max()>255:
        raise ValueError("Invalid anchor reconstruction")
    return rec.astype("u1")


def design(known,z):
    plane=known[z].astype("i4")
    h,w=plane.shape
    padded=np.pad(plane,((3,3),(4,4)),mode="edge")
    def at(r,c):
        return padded[3+r:3+r+h,4+c:4+c+w]
    left,right=plane,at(0,1)
    center=(left+right+1)//2
    # Pairs symmetrically bracket the missing column, including oblique directions.
    pairs=[(0,1),(0,2),(0,3),(1,0),(-1,0),(2,0),(-2,0),
           (1,1),(-1,1),(1,2),(-1,2),(2,1),(-2,1),(3,0),(-3,0)]
    x=[np.ones_like(center),right-left]
    for r,c in pairs:
        x.append((at(r,-c)+at(-r,1+c)+1)//2-center)
    across=abs(left-right)
    down=(abs(at(1,0)-at(-1,0))+abs(at(1,1)-at(-1,1))+1)//2
    # Compare the two diagonal interpolation directions on already available samples.
    d1,d2=abs(at(-1,0)-at(1,1)),abs(at(1,0)-at(-1,1))
    diag1=(at(-1,0)+at(1,1)+1)//2
    diag2=(at(1,0)+at(-1,1)+1)//2
    x.extend([np.where(d1<d2,diag1,diag2)-center,
              (diag1*(d2+3)+diag2*(d1+3))//(d1+d2+6)-center])
    for zp in (max(0,z-1),min(len(known)-1,z+1)):
        other=known[zp].astype("i4")
        near=(other+np.pad(other[:,1:],((0,0),(0,1)),mode="edge")+1)//2
        x.append(near-center)
    intensity=np.searchsorted([8,35,110],center)
    rough=np.searchsorted([6,23],across+down)
    orientation=(across*2>down).astype("i4")+(across>down*2)
    group=((intensity*3+rough)*3+orientation).astype("u1")
    return center,np.stack(x,-1),group,across+down


def fit_regression(samples, width):
    x=np.concatenate([a for a,_,_,_ in samples]).astype(float)
    d=np.concatenate([b for _,b,_,_ in samples])
    g=np.concatenate([g for _,_,g,_ in samples])
    noise=np.concatenate([s for _,_,_,s in samples])
    coef=np.zeros((NCLASS,width),"<i2")
    for idx in range(NCLASS):
        take=g==idx
        if np.count_nonzero(take)<width*2:
            continue
        a=x[take]
        y=d[take]
        w=1/(3+noise[take]*.14)**2
        reg=np.eye(width)*(1+.0009*len(a))
        beta=np.linalg.solve((a.T*w)@a+reg,a.T@(w*y))
        w*=np.minimum(1,(4+noise[take]*.2)/np.maximum(.1,abs(y-a@beta)))
        beta=np.linalg.solve((a.T*w)@a+reg,a.T@(w*y))
        coef[idx]=np.rint(256*beta).clip(-4096,4096).astype("<i2")
    return coef


def sample(x,d,g,rough,active):
    i=np.flatnonzero(active.ravel())[::3]
    return x.reshape(-1,x.shape[-1])[i],d.ravel()[i],g.ravel()[i],rough.ravel()[i]


def predicted(center,x,g,coef):
    return (center+((x*coef[g]).sum(axis=-1)+128)//256).clip(0,255).astype("i4")


def causal(error,prev):
    h,w=error.shape
    padded=np.pad(error,((2,0),(2,1)))
    values=[padded[2+r:2+r+h,2+c:2+c+w] for r,c in OFFSETS]
    activity=sum(abs(a) for a in values[:4])
    return np.stack([np.ones_like(error),*values,prev],-1),np.searchsorted([5,13,29,69],activity,side="left")


def scale_context(base,rough):
    return 6*np.searchsorted([3,7,14,30,60,120,200],base)+np.searchsorted([3,8,16,32,64],rough)


def scales(side, ctx, tile):
    levels=np.frombuffer(side,"u1",48*5).reshape(48,5)
    offsets=np.frombuffer(side,"i1",offset=240)
    return np.ascontiguousarray((levels[ctx].astype("i2")+offsets[tile,None]).clip(0,35),"i2")


def fit_scales(error,ctx,activity,tile,active):
    key=(ctx*5+activity)[active]
    count=np.bincount(key,minlength=240).reshape(48,5)
    total=np.bincount(key,weights=error[active],minlength=240).reshape(48,5)
    mean=(total.sum(1)+12*(error[active].mean() if active.any() else 1))/(count.sum(1)+12)
    value=(total+18*mean[:,None])/(count+18)
    level=np.rint(4*np.log2(2*value.clip(.5,None))).clip(0,35).astype("u1")
    ratio=error[active]/(.5*2**(level.ravel()[key].astype(float)/4))
    counts=np.bincount(tile[active],minlength=tile.max()+1)
    sums=np.bincount(tile[active],weights=ratio,minlength=len(counts))
    delta=np.rint(4*np.log2((sums+12)/(counts+12))).clip(-16,16).astype("i1")
    return level.tobytes()+delta.tobytes()


def tile_ids(shape):
    r,c=np.indices(shape)
    return (r//12)*((shape[1]+15)//16)+c//16


def refine_encode(known,target,priors,calibrate,*,features=design,tables=None):
    active=target!=0
    sample_base=[]
    for z in range(len(known)):
        center,x,g,rough=features(known,z)
        sample_base.append(sample(x,target[z]-center,g,rough,active[z]))
    c1=fit_regression(sample_base,x.shape[-1])
    bases=[]
    sample_ar=[]
    prev=np.zeros(known.shape[1:],"i4")
    for z in range(len(known)):
        center,x,g,rough=features(known,z)
        base=predicted(center,x,g,c1)
        bases.append((base,g,rough))
        error=target[z]-base
        xx,_=causal(error,prev)
        sample_ar.append(sample(xx,error,g,rough,active[z]))
        prev=error
    c2=fit_regression(sample_ar,8)
    prefix=codec.PACK(ZIP.compress(c1.tobytes()+c2.tobytes()))
    prefix+=codec.PACK(codec.mask_pack(active))
    packets=[]
    side=[]
    tile=tile_ids(known.shape[1:])
    prev=np.zeros_like(prev)
    pending=[]
    if calibrate:
        from mrnet_cdf_fit import Fit, adjust
        fit=Fit()
    for z,(base,g,rough) in enumerate(bases):
        obs=target[z].astype("i4")
        error=obs-base
        xx,activity=causal(error,prev)
        center=predicted(base,xx,g,c2)
        prev=error
        ctx=scale_context(base,rough)
        mask=active[z]
        meta=fit_scales(abs(obs-center),ctx,activity,tile,mask)
        side.append(meta)
        qq=scales(meta,ctx,tile)
        ss=np.take_along_axis(qq,activity[...,None],axis=-1)[...,0][mask]
        v=obs[mask]
        centers=center[mask]
        if calibrate:
            fit.add(cdf_for(priors[z]) if tables is None else tables[z],ss,centers,v)
        pending.append((ss,centers,v))
    if calibrate:
        calibration=fit.finish()
        prefix+=codec.PACK(ZIP.compress(calibration))
    for z,(ss,centers,v) in enumerate(pending):
        table=cdf_for(priors[z]) if tables is None else tables[z]
        if calibrate:
            table=adjust(table,calibration)
        low=table[ss,centers,v-1]
        freq=table[ss,centers,v]-low
        buf=np.empty(3*len(v)+16,"u1")
        start=native().pack_symbols(len(v),low.ctypes.data,freq.ctypes.data,buf.ctypes.data,len(buf))
        if start<0: raise ValueError("rANS encode failed")
        packets.append(codec.PACK(buf[start:].tobytes()))
    return prefix+codec.PACK(ZIP.compress(b"".join(side)))+b"".join(packets)


def refine_decode(known,stream,priors,calibrate,*,features=design,tables=None,detail_only=False):
    r=codec.Reader(stream)
    nc=features(known,0)[1].shape[-1]
    raw=UNZIP.decompress(bytes(r.packet()),max_output_size=(nc+8)*NCLASS*2)
    co=np.frombuffer(raw,"<i2")
    c1,c2=co[:nc*NCLASS].reshape(NCLASS,nc),co[nc*NCLASS:].reshape(NCLASS,8)
    mask=np.ascontiguousarray(codec.mask_unpack(bytes(r.packet()),known.shape),"u1")
    if calibrate:
        from mrnet_cdf_fit import adjust, NCTX, NBIN
        calibration=UNZIP.decompress(bytes(r.packet()),max_output_size=NCTX*NBIN)
    tile=tile_ids(known.shape[1:])
    stride=240+tile.max()+1
    side=UNZIP.decompress(bytes(r.packet()),max_output_size=len(known)*stride)
    if len(side)!=len(known)*stride: raise ValueError("Bad scale payload")
    out=np.empty(known.shape,"u1")
    prev=np.zeros(known.shape[1:],"i4")
    for z in range(len(known)):
        center,x,g,rough=features(known,z)
        base=predicted(center,x,g,c1)
        qq=scales(side[z*stride:(z+1)*stride],scale_context(base,rough),tile)
        data=np.frombuffer(r.packet(),"u1")
        table=cdf_for(priors[z]) if tables is None else tables[z]
        if calibrate: table=adjust(table,calibration)
        status=library().refine(data.ctypes.data,len(data),*base.shape,
            *[a.ctypes.data for a in (mask[z],base,g,c2,prev,qq,table,out[z])])
        if status: raise ValueError(f"Refinement decoder rejected slice {z}: {status}")
        prev=out[z]-base
    if r.at!=len(r.b): raise ValueError("Trailing refinement payload")
    if detail_only: return out
    full=np.empty((*known.shape[:2],known.shape[2]*2),"u1")
    full[:,:,::2],full[:,:,1::2]=known,out
    return full


def encode(src,order):
    if src.dtype!=np.uint8 or src.ndim!=3 or src.shape[1:]!=(256,256):
        raise ValueError("Expected MRNet uint8 Coronal stack")
    prior=prior_bytes(src)
    pp=np.frombuffer(prior,"u1").reshape(len(src),255)
    anchor=np.ascontiguousarray(src[:,::2,::2])
    chunks=[ZIP.compress(prior),anchor_encode(anchor,prior)]
    calibrate=order.endswith("-cdf")
    order=order.removesuffix("-cdf")
    if order=="rows":
        first=src[:,:,::2].swapaxes(1,2)
        second=src
    elif order=="cols":
        first=src[:,::2,:]
        second=src.swapaxes(1,2)
    else: raise ValueError("Unknown order")
    for target in (first,second):
        chunks.append(refine_encode(np.ascontiguousarray(target[:,:,::2]),
                                    np.ascontiguousarray(target[:,:,1::2]),pp,calibrate))
    return HEADER.pack(MAGIC,int(order=="cols")+2*calibrate,*src.shape)+b"".join(codec.PACK(a) for a in chunks)


def decode(stream):
    magic,order,d,h,w=HEADER.unpack_from(stream)
    if magic!=MAGIC or order>3 or not d or (h,w)!=(256,256): raise ValueError("Bad header")
    calibrate,order=divmod(order,2)
    r=codec.Reader(stream[HEADER.size:])
    prior=UNZIP.decompress(bytes(r.packet()),max_output_size=255*d)
    pp=np.frombuffer(prior,"u1").reshape(d,255)
    anchor=anchor_decode(bytes(r.packet()),(d,h//2,w//2),prior)
    if order==0: anchor=anchor.swapaxes(1,2)
    first=refine_decode(np.ascontiguousarray(anchor),bytes(r.packet()),pp,calibrate)
    full=refine_decode(np.ascontiguousarray(first.swapaxes(1,2)),bytes(r.packet()),pp,calibrate)
    if r.at!=len(r.b): raise ValueError("Trailing volume payload")
    return np.ascontiguousarray(full.swapaxes(1,2) if order else full)


def main():
    op,order,*cases=sys.argv[1:]
    a6.impl.vc.pilot.initialize()
    if op=="encode-file":
        src,dest=map(Path,cases)
        stream=encode(np.load(src,allow_pickle=False),order)
        with dest.open("xb") as f:
            f.write(stream)
        return
    if op=="decode-file":
        arr=decode(Path(order).read_bytes())
        with Path(cases[0]).open("xb") as f: np.save(f,arr,allow_pickle=False)
        return
    for case in cases:
        path=SCRATCH/f"{case}-{order}.stream"
        if op=="encode":
            data=encode(load(case),order)
            a6.atomic_data(path,data)
            print("encoded",case,order,len(data),flush=True)
        elif op=="verify":
            data=path.read_bytes()
            rec=decode(data)
            src=load(case)
            if rec.dtype!=src.dtype or not np.array_equal(rec,src): raise ValueError(case)
            proof=dict(case=case,order=order,bytes=len(data),voxels=src.size,shape=list(src.shape),
                       bpv=8*len(data)/src.size,voxel_sha256=hash_array(rec),stream_sha256=codec.sha_bytes(data),exact=True)
            OUT.mkdir(exist_ok=True,parents=True)
            a6.write(OUT/f"{case}-{order}.json",proof)
            print("verified",case,order,proof["bpv"],flush=True)
        else: raise ValueError(op)


if __name__=="__main__": main()
