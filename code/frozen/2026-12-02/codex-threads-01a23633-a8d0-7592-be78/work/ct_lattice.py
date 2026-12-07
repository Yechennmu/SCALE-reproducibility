"""Lossless signed-16 CT raster refinement, with coded per-volume predictors and distributions."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from struct import Struct
import numpy as np
import zstandard as zstd

HERE = Path(__file__).resolve().parent
HEAD = Struct("<8sIII")
MAGIC = b"CTGRID01"
SCALE_MAGIC = b"CTGRID02"
LENGTH = Struct("<I")
ZIP = zstd.ZstdCompressor(level=9)
Z3 = zstd.ZstdCompressor(level=3)
UNZIP = zstd.ZstdDecompressor()
SHIFTS = np.maximum(0,np.frexp(np.arange(65536))[1].astype("i4")-3)
TOKENS = (np.arange(65536)>>SHIFTS) + 4*SHIFTS


def pack(data):
    return LENGTH.pack(len(data))+data


class Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.at = 0

    def packet(self):
        size, = LENGTH.unpack_from(self.data, self.at)
        self.at += 4
        end = self.at + size
        if end > len(self.data):
            raise ValueError("Truncated CT lattice packet")
        value = self.data[self.at:end]
        self.at = end
        return value

    def finished(self):
        if self.at != len(self.data):
            raise ValueError("Unused CT lattice data")


@lru_cache(1)
def library():
    dll = ct.CDLL(str(HERE/"ct_refine.dll"))
    ptr, integer = ct.c_void_p, ct.c_int
    dll.samples.argtypes = [ptr,ptr,integer,integer,ptr,integer,ptr,ptr,ptr]
    dll.samples.restype = None
    dll.extract.argtypes = [ptr,ptr,integer,integer,ptr,ptr,ptr]
    dll.extract.restype = None
    dll.raster.argtypes = [integer,ptr,ptr,integer,integer,ptr,ptr,ptr]
    dll.raster.restype = None
    dll.refine_plane.argtypes = [integer,ptr,ptr,ptr,integer,integer,ptr,ptr,ptr,ptr,ptr,integer]
    dll.refine_with_scale.argtypes = [*dll.refine_plane.argtypes,ptr,ptr]
    dll.contexts_from_features.argtypes = [ptr,integer,ptr,ptr]
    dll.contexts_from_features.restype = None
    dll.pack_ref.argtypes = [ptr,ptr,integer,ptr,ptr,integer]
    return dll


def address(array):
    return array.ctypes.data


def prev(images,z):
    return address(images[z-1]) if z else None


def fit(blocks, classes, width):
    design, targets, groups = map(np.concatenate, zip(*blocks))
    co = np.zeros((classes,width),"<i2")
    for group in range(classes):
        ix = groups == group
        n = int(ix.sum())
        if n < 2*width:
            continue
        x = design[ix].astype("f8")
        y = targets[ix]
        weights = np.ones(n)
        ridge = np.eye(width)*(.02*n+10)
        for _ in range(3):
            wx = x.T*weights
            beta = np.linalg.solve(wx@x+ridge,wx@y)
            err = np.abs(y-x@beta)
            weights = np.minimum(1,(np.median(err)+1.5)/err.clip(.01,None))
        co[group] = np.rint(256*beta).clip(-4096,4096)
    return co


def fit_anchor(images,active):
    blocks = []
    for z,image in enumerate(images):
        x = np.empty((*image.shape,28),"i4")
        base = np.empty(image.shape,"i4")
        g = np.empty(image.shape,"u1")
        library().extract(address(image),prev(images,z),*image.shape,address(x),address(base),address(g))
        ix = np.flatnonzero(active[z])[::2]
        blocks.append((x.reshape(-1,28)[ix],image.ravel()[ix].astype("i4")-base.ravel()[ix],g.ravel()[ix]))
    return fit(blocks,36,28)


def anchors(reader, images, active):
    writing = reader is None
    if writing:
        co = fit_anchor(images,active)
        parts = [pack(Z3.compress(co.tobytes()))]
    else:
        co = read_array(reader, (36,28), "<i2")
    for z,mask in enumerate(active):
        n = int(mask.sum())
        values = np.empty(n,"<u2") if writing else read_array(reader,(n,),"<u2")
        library().raster(int(not writing),address(images[z]),prev(images,z),*mask.shape,
                         address(co),address(mask),address(values))
        if writing:
            parts.append(pack(Z3.compress(values.tobytes())))
    return b"".join(parts) if writing else images


def read_array(reader, shape, dtype):
    size = int(np.prod(shape))*np.dtype(dtype).itemsize
    raw = UNZIP.decompress(reader.packet(),max_output_size=max(1,size))
    if len(raw)!=size:
        raise ValueError("Unexpected uncompressed array length")
    return np.frombuffer(raw,dtype).reshape(shape)


def fit_refinement(images,active):
    blocks=[]
    stride=max(1,images.size//200000)
    rng=np.random.default_rng(42)
    for z,image in enumerate(images):
        mask=active[z].copy()
        mask[::2,::2]=0
        eligible=np.flatnonzero(mask)
        sample_count=(len(eligible)+stride-1)//stride
        ix=np.sort(rng.choice(eligible,size=sample_count,replace=False)).astype("i4")
        x=np.empty((len(ix),47),"i4")
        y=np.empty(len(ix),"i4")
        g=np.empty(len(ix),"u1")
        library().samples(address(image),prev(images,z),*image.shape,address(ix),len(ix),address(x),address(y),address(g))
        blocks.append((x,y,g))
    return fit(blocks,108,47)


def cdf_table(hist):
    # Scale sparse rows towards the observed per-volume pooled distribution.
    broad=(hist.sum(axis=0)+1).astype("f8")
    prior=24*broad/broad.sum()
    prob=hist+prior[None,:]
    scaled=prob/prob.sum(axis=1)[:,None]*(32768-64)
    cumulative=np.concatenate((np.zeros((len(hist),1)),np.cumsum(scaled,axis=1)),axis=1)
    return (np.rint(cumulative)+np.arange(65)).astype("<u2")


def scale_fit(planes):
    total=sum(len(v) for v,_,_ in planes)
    stride=max(1,total//200000)
    features=np.concatenate([f[::stride] for _,_,f in planes])
    symbols=np.concatenate([v[::stride] for v,_,_ in planes])
    group=features[:,16]*3+features[:,17]
    y=4*np.log2(1+(symbols.astype("i4")+1)//2)
    result=np.zeros((24,17),"<i2")
    for g in range(24):
        selected=group==g
        if selected.sum()<40:
            selected=group//3==g//3
        if selected.sum()<40:
            selected=np.ones(len(y),dtype=bool)
        if not np.any(selected):
            continue
        x=np.column_stack([np.ones(selected.sum()),features[selected,:16]])
        regularization=np.eye(17)*(.1+len(x)*.0001)
        beta=np.linalg.solve(x.T@x+regularization,x.T@y[selected])
        result[g]=np.rint(64*beta).clip(-32768,32767)
    return result


def encode_level(images,active,learned):
    co=fit_refinement(images,active)
    hist=np.zeros((256,64),"i8")
    planes=[]
    for z,image in enumerate(images):
        count=int(active[z].sum()-active[z,::2,::2].sum())
        v=np.empty(count,"u2")
        ctx=np.empty(count,"u2")
        f=np.empty((count,18),"u1") if learned else None
        rc=library().refine_with_scale(0,address(image),prev(images,z),address(active[z]),*image.shape,
                                      address(co),address(v),address(ctx),None,None,0,
                                      address(f) if learned else None,None)
        if rc!=count:
            raise ValueError(f"Expected {count} encoded values, got {rc}")
        planes.append((v,ctx,f))
    scale=scale_fit(planes) if learned else None
    for v,ctx,f in planes:
        if learned:
            library().contexts_from_features(address(f),len(v),address(scale),address(ctx))
        hist+=np.bincount(ctx.astype("i4")*64+TOKENS[v],minlength=256*64).reshape(hist.shape)
    cdf=cdf_table(hist)
    side=co.tobytes()+np.diff(cdf,axis=1).tobytes()
    if learned:
        side+=scale.tobytes()
    parts=[pack(ZIP.compress(side))]
    for v,ctx,_ in planes:
        buf=np.empty(len(v)*5+16,"u1")
        pos=library().pack_ref(address(v),address(ctx),len(v),address(cdf),address(buf),len(buf))
        if pos<0:
            raise ValueError(f"rANS encoding failed ({pos})")
        parts.append(pack(buf[pos:].tobytes()))
    return b"".join(parts)


def decode_level(reader, images, active, learned):
    table_end=108*47+256*64
    side=read_array(reader,(table_end+(24*17 if learned else 0),),"<u2")
    co=side[:108*47].view("<i2")
    freq=side[108*47:table_end].reshape(256,64)
    scale=side[table_end:].view("<i2") if learned else None
    if not np.all(freq.sum(axis=1)==32768) or np.any(freq==0):
        raise ValueError("Invalid signed CT residual frequencies")
    cdf=np.zeros((256,65),"<u2")
    np.cumsum(freq,axis=1,out=cdf[:,1:])
    for z,image in enumerate(images):
        payload=np.frombuffer(reader.packet(),"u1")
        rc=library().refine_with_scale(1,address(image),prev(images,z),address(active[z]),*image.shape,
                                       address(co),None,None,address(cdf),address(payload),len(payload),
                                       None,address(scale) if learned else None)
        if rc!=int(active[z].sum()-active[z,::2,::2].sum()):
            raise ValueError(f"CT refinement failed on slice {z} ({rc})")
    return images


def encode(source,learned=True):
    if source.ndim!=3 or source.dtype.str!="<i2" or 0 in source.shape:
        raise ValueError("Expected a nonempty signed int16 stack")
    mask=source!=-2048
    parts=[HEAD.pack(SCALE_MAGIC if learned else MAGIC,*source.shape),pack(ZIP.compress(np.packbits(mask,bitorder="little").tobytes()))]
    stride=16
    images=np.ascontiguousarray(source[:,::stride,::stride])
    active=np.ascontiguousarray(mask[:,::stride,::stride],"u1")
    parts.append(anchors(None,images,active))
    for stride in (8,4,2,1):
        images=np.ascontiguousarray(source[:,::stride,::stride])
        active=np.ascontiguousarray(mask[:,::stride,::stride],"u1")
        parts.append(encode_level(images,active,learned))
    return b"".join(parts),[len(part) for part in parts]


def decode(payload):
    magic,d,h,w=HEAD.unpack_from(payload)
    if magic not in (MAGIC,SCALE_MAGIC) or not (1<=d<=2048 and 1<=h<=4096 and 1<=w<=4096 and d*h*w<=2**30):
        raise ValueError("Invalid CT grid or shape")
    reader=Reader(memoryview(payload)[HEAD.size:])
    packed=read_array(reader,((d*h*w+7)//8,),"u1")
    mask=np.unpackbits(packed,count=d*h*w,bitorder="little").reshape(d,h,w)
    active=np.ascontiguousarray(mask[:,::16,::16])
    grid=anchors(reader,np.zeros(active.shape,"<i2"),active)
    for stride in (8,4,2,1):
        active=np.ascontiguousarray(mask[:,::stride,::stride])
        images=np.zeros(active.shape,"<i2")
        images[:,::2,::2]=grid
        grid=decode_level(reader,images,active,magic==SCALE_MAGIC)
    reader.finished()
    return grid
