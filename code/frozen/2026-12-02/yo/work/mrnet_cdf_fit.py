"""Small transmitted per-volume calibration of the conditional rANS CDF."""
from functools import lru_cache
import numpy as np

NBIN = 22
NCTX = 36


@lru_cache(1)
def layout():
    width=np.array([int(round(8*2**(i/4))) for i in range(36)])[:,None,None]
    center=np.arange(256)[None,:,None]
    value=np.arange(1,256)[None,None,:]
    delta=value-center
    # Distances are expressed in units of the existing pixelwise scale.
    band=sum(abs(delta)*256>threshold*width for threshold in (4,8,12,18,26,38,58,95))
    symbol=np.where(delta==0,0,1+band+9*(delta<0))
    symbol=np.where(value==255,19,np.where(value==1,20,np.where(value==2,21,symbol))).astype("u1")
    context=(np.arange(36)[:,None]//6)*6+np.searchsorted([6,18,55,140,225],np.arange(256))[None,:]
    return symbol,context


def multiplier(params):
    return np.rint(65536*2**(np.frombuffer(params,"i1").astype(float)/16)).astype("i8").reshape(NCTX,NBIN)


class Fit:
    def __init__(self):
        self.observed=np.zeros((NCTX,NBIN),float)
        self.rows=[]

    def add(self,table,scale,center,y):
        bins,group=layout()
        cls=group[scale,center]
        code=bins[scale,center,y-1]
        self.observed+=np.bincount(cls*NBIN+code,minlength=NCTX*NBIN).reshape(NCTX,NBIN)
        counts=np.bincount(scale.astype("i4")*256+center,minlength=36*256)
        used=np.flatnonzero(counts)
        s,p=np.divmod(used,256)
        categories=bins[s,p].astype("i4")+NBIN*np.arange(len(used))[:,None]
        hist=np.bincount(categories.ravel(),weights=np.diff(table[s,p],axis=-1).ravel(),
                         minlength=len(used)*NBIN).reshape(-1,NBIN)/32768
        self.rows.append((group[s,p],counts[used],hist))

    def finish(self):
        gain=np.ones_like(self.observed)
        for _ in range(4):
            expected=np.zeros_like(gain)
            for group,n,probs in self.rows:
                normalized=probs*gain[group]
                normalized*= (n / normalized.sum(axis=1))[:,None]
                for b in range(NBIN):
                    expected[:,b]+=np.bincount(group,weights=normalized[:,b],minlength=NCTX)
            gain*=((self.observed+36)/(expected+36))**.83
            gain=np.clip(gain,.09,11.)
        return np.rint(16*np.log2(gain)).clip(-56,56).astype("i1").tobytes()


def adjust(table,params):
    bins,group=layout()
    gains=multiplier(params)
    mass=np.diff(table,axis=-1).astype("i8")*gains[group[:,:,None],bins]
    total=np.cumsum(mass,axis=-1)
    result=np.zeros_like(table)
    result[:,:,1:]=total*(32768-255)//total[:,:,-1:]+np.arange(1,256)
    return result
