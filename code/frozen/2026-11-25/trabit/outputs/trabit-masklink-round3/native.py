from pathlib import Path
import ctypes as ct
import numpy as np
from prediction import context
from range_tuned import AdaptiveRange
from tuned_codec import corrected

lib=ct.CDLL(str(Path(__file__).resolve().with_name('stencil.dll')))
ptr=ct.c_void_p
i32=ct.c_int
lib.features.argtypes=[ptr,i32,i32,i32,i32,i32,ptr,ptr,i32,ptr,i32,ptr,i32]
lib.recover.argtypes=[ptr,ptr,ptr,ptr,ptr,ptr,ptr,i32,i32,i32,ptr]
WIDTH=88  # 4 base + 12 current + 4*(13 raw + 4 patch estimates) + 4 directional
def design_native(vol,z,pos,stage,p,radius):
    if not vol.flags.c_contiguous: raise ValueError('Expected dense reconstructed grid')
    pos32=np.ascontiguousarray(pos,'i4')
    x=np.empty((len(p),WIDTH),'i4')
    scale=np.empty(len(p),'u1')
    lib.features(vol.ctypes.data,*vol.shape,z,int(stage=='B'),pos32.ctypes.data,p.ctypes.data,len(p),
                 x.ctypes.data,WIDTH,scale.ctypes.data,radius)
    zero=np.zeros(vol.shape[1:],dtype=vol.dtype)
    base,_,spread,detail=context(vol[z],pos,stage,(zero,zero),None,p,vol.shape[1:])
    x[:,:4]=base[:,:4]
    return x,spread,detail,scale

def neighbors_in_frame(shape,pos,stage):
    if stage=='B':
        offsets=[(0,-2),(-1,-1),(-1,1),(-2,0),(0,-4),(-2,-2),(-2,2),(-3,1),(-3,-1),(-1,3),(-1,-3),(-4,0)]
    else:
        offsets=[(0,-2),(-2,0),(-2,-2),(-2,2),(0,-4),(-4,0),(-2,-4),(-2,4),(-4,-2),(-4,2)]
    arr=np.asarray(offsets)
    h,w=shape
    indices=np.full((h,w),-1,'i4')
    indices[tuple(pos.T)]=np.arange(len(pos),dtype='i4')
    y=pos[:,0,None]+arr[:,0]
    x=pos[:,1,None]+arr[:,1]
    ids=np.where((y>=0)&(x>=0)&(y<h)&(x<w),indices[y.clip(0,h-1),x.clip(0,w-1)],-1)
    if ids.shape[1]<12:
        ids=np.pad(ids,((0,0),(0,12-ids.shape[1])),constant_values=-1)
    return np.ascontiguousarray(ids,'i4')

def components(p,x,idx,coef):
    idx=np.ascontiguousarray(idx,'i4')
    base_width=coef.shape[1]-12
    dot=(x[:,:base_width]*coef[idx,:base_width]).sum(1,dtype='i8')
    static=np.clip(p+((dot+64)//128),-32768,32767).astype('i4')
    return idx,dot,static

def pack_raster(p,x,idx,coef,y,k,detail,state):
    _,_,static=components(p,x,idx,coef)
    full=corrected(p,x,idx,coef)
    # Center the residual around the static prediction for the existing arithmetic alphabet.
    mapped=(y-full+static).astype('i2').astype('i4')
    return state.frame(mapped-static,static,k,detail)

def unpack_raster(p,x,idx,coef,neighbors,k,detail,payload,state):
    idx,dot,static=components(p,x,idx,coef)
    residual=state.frame(np.empty(len(p),'i4'),static,k,detail,payload)
    y=np.empty(len(p),'i4')
    lib.recover(residual.ctypes.data,p.ctypes.data,static.ctypes.data,dot.ctypes.data,
                coef.ctypes.data,idx.ctypes.data,neighbors.ctypes.data,len(p),coef.shape[1],neighbors.shape[1],y.ctypes.data)
    return y
