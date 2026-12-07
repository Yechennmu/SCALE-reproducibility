"""Prediction errors, rank counts, and reproducible training-only robust fits."""
from collections import defaultdict
import numpy as np


def fit_single(volumes,settings):
    stride=settings['fit_stride']
    x=np.concatenate([e[1][::stride] for entries in volumes for e in entries])
    spreads=np.concatenate([e[2][::stride] for entries in volumes for e in entries])
    residuals=np.concatenate([e[4][::stride] for entries in volumes for e in entries])
    scale=settings['floor']+settings['spread']*spreads
    a=x/scale[:,None]
    b=residuals/scale
    val=np.zeros(a.shape[1])
    ridge=settings['ridge']*np.eye(len(val))
    for _ in range(settings['iterations']):
        w=np.minimum(1,settings['huber']/np.maximum(abs(b-a@val),1e-8))
        val=np.linalg.solve((a.T*w)@a+ridge,a.T@(b*w))
    return np.clip(np.rint(val*128),-2048,2048).astype('<i2')


class ErrorCounts:
    def __init__(self):
        self.histogram=np.zeros(65536,'i8')
        self.n=self.total=self.absolute=self.square=self.zeros=self.negative=0

    def update(self,delta):
        delta=delta.astype('i8',copy=False)
        absolute=np.abs(delta)
        self.n+=delta.size
        self.total+=int(delta.sum())
        self.absolute+=int(absolute.sum())
        self.square+=int(delta@delta)
        self.zeros+=int(np.count_nonzero(delta==0))
        self.negative+=int(np.count_nonzero(delta<0))
        hist=np.bincount(np.minimum(absolute,65535))
        self.histogram[:len(hist)]+=hist

    def row(self):
        if not self.n:
            return dict(n=0)
        n=self.n
        cuts=np.searchsorted(np.cumsum(self.histogram),np.ceil(n*np.array([.5,.90,.95,.99])))
        return dict(n=n,mean=self.total/n,mae=self.absolute/n,rmse=(self.square/n)**.5,
                    standard_deviation=max(0,self.square/n-(self.total/n)**2)**.5,
                    zero_fraction=self.zeros/n,negative_fraction=self.negative/n,
                    positive_fraction=(n-self.zeros-self.negative)/n,
                    p50=int(cuts[0]),p90=int(cuts[1]),p95=int(cuts[2]),p99=int(cuts[3]))


class VolumeMetrics:
    def __init__(self):
        self.groups=defaultdict(ErrorCounts)
        self.rank=np.zeros(17,'i8')
        self.rank_zero=0
        self.rank_le3=0
        self.scale_stats=np.zeros((2,11,3),'i8')

    def update(self,p,x,base,y,estimate,static,k,k_base,detail,level,stage,z,cfg):
        # Keep integer predictions in original intensity units before residual wrap.
        preds={'MED':base,'MED+M2':p,'static':static,'final':estimate}
        if cfg['intensity']:
            preds['neural_head']=x[:,x.shape[1]-13]+p
        for name,pred in preds.items():
            delta=y-pred
            self.groups[(name,'all')].update(delta)
            self.groups[(name,f'L{level}{stage}')].update(delta)
        err=np.abs(y-estimate)
        for which,idx in enumerate((k_base,k)):
            for i in np.unique(idx):
                values=err[idx==i].astype('i8')
                self.scale_stats[which,i]+=len(values),int(values.sum()),int(values@values)
        if cfg['entropy']=='arithmetic':
            mapped=(y-estimate+static).astype('<i2').astype('i4')
            nz=mapped!=0
            values=np.abs(mapped[nz])
            center=np.clip(np.where(mapped[nz]<0,-static[nz],static[nz]),1,32768)
            rank=np.where(values>=2*center-1,values-1,np.where(values<center,2*(center-values)-1,2*(values-center)))
            exp=np.frexp(rank+1)[1]-1
            self.rank+=np.bincount(exp,minlength=len(self.rank))
            self.rank_zero+=int(np.count_nonzero(~nz))
            self.rank_le3+=int(np.count_nonzero(rank<=3))

    def result(self):
        return dict(residual=[dict(prediction=p,stratum=s,**hist.row()) for (p,s),hist in self.groups.items()],
                    rank=self.rank.tolist(),zero_mapped=self.rank_zero,rank_le3=self.rank_le3,
                    scale=self.scale_stats.tolist())
