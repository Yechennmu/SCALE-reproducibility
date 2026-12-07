"""Build a controlled copy of the frozen arithmetic coder for event-level analysis."""
import ctypes as ct
from functools import lru_cache
import re
import subprocess

from study_inputs import *
import numpy as np

SOURCE = ROOT/'work/trabit-masklink-tuning/build/range.c'
DLL = STUDY/'checkpoints/probability.dll'
MATCHED_DLL = STUDY/'checkpoints/probability_frozen_prior.dll'
MODES = {'fixed':1,'static':2,'reset':3,'no-scale':4,'no-structure':5,
         'no-activity':6,'freeze-neutral':7,'full-audit':0}


def build(matched_only=False):
    work = STUDY/('caches/build-probability-frozen-prior' if matched_only else 'caches/build-probability')
    destination = MATCHED_DLL if matched_only else DLL
    work.mkdir(parents=True,exist_ok=True)
    source=SOURCE.read_text(encoding='ascii')
    source=source.replace('#include <limits.h>','#include <limits.h>\n#include <string.h>\n#include <math.h>')
    source=source.replace('Count global[EVENTS];','int mode;\n    double bits[4], events[4];\n    Count global[EVENTS];',1)
    source=source.replace('API int model_bytes(void)', '''
API void set_mode(Model *m, int mode) { m->mode=mode; }
API void measurements(Model *m, double *out) {
    for (int i=0; i<4; ++i) { out[i]=m->bits[i]; out[4+i]=m->events[i]; }
}
API int model_bytes(void)''',1)
    source=source.replace('Count *a, *b, *c, *d; } Context;',
                          'Count *a, *b, *c, *d; int scale, mag, structure, activity; } Context;',1)
    source=source.replace('if (prob < 1) prob=1;', '''
    if (ctx->m->mode==1 || ctx->m->mode==2) {
        /* Fixed preregistered prior. Mode 2 adds reconstructed context. */
        if (eid==0) prob=4000;
        else if (eid==1) prob=3968;
        else if (eid>=3 && eid<=17) prob=3072;
        else prob=2048;
        if (ctx->m->mode==2) {
            if(eid==0) prob=3584+12*ctx->mag;
            if(eid==1) prob=3840+7*ctx->mag;
            if(eid>=3 && eid<=17) prob=3456-70*ctx->scale-28*ctx->activity;
        }
    }
    if (prob < 1) prob=1;''',1)
    old='''update(a, value,ctx->m->history); update(b, value,ctx->m->history);
    update(c, value,ctx->m->history); update(d, value,ctx->m->history);'''
    assert source.count(old)==1
    source=source.replace(old,'''
    int group = eid==0 ? 0 : eid==1 ? 1 : eid<24 ? 2 : 3;
    ctx->m->bits[group] -= log2((value ? PROB-prob : prob)/(double)PROB);
    ctx->m->events[group] += 1;
    if(ctx->m->mode!=1 && ctx->m->mode!=2 && ctx->m->mode!=7) {
        update(a, value,ctx->m->history); update(b, value,ctx->m->history);
        update(c, value,ctx->m->history); update(d, value,ctx->m->history);
    }''',1)
    source=source.replace('int activity=32;', '''
    if (m->mode==3) {
        memset(m->global,0,sizeof(m->global)); memset(m->scale,0,sizeof(m->scale));
        memset(m->near,0,sizeof(m->near)); memset(m->detail,0,sizeof(m->detail));
    }
    int activity=32;''',1)
    source=source.replace('Context ctx={m,m->global,m->scale[s],m->near[s][mag],m->detail[s][mag][detail]};',
        '''int sctx=m->mode==4 ? 0 : s;
        int structure=m->mode==5 ? 0 : features[i]/2;
        int detailctx=structure*m->activity_bins+(m->mode==6 ? 0 : activity_group);
        Context ctx={m,m->global,m->scale[sctx],m->near[sctx][mag],m->detail[sctx][mag][detailctx],
                     s,mag,structure,activity_group};''',1)
    assert 'int sctx=' in source
    (work/'probability.c').write_text(source,encoding='ascii')
    build_tools=Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
    if not build_tools.exists():
        raise FileNotFoundError(build_tools)
    script=work/'compile.cmd'
    script.write_text(f'@echo off\ncall "{build_tools}"\nif errorlevel 1 exit /b %errorlevel%\n'
                      f'cl /nologo /O2 /MT /LD probability.c /link /OUT:"{destination}" /IMPLIB:probability.lib\n',
                      encoding='ascii')
    subprocess.run(['cmd','/c','compile.cmd'],cwd=work,check=True)
    write(STUDY/('reproducibility/probability_frozen_prior_build.json' if matched_only else 'reproducibility/probability_build.json'),
          dict(parent_source=digest(SOURCE),source=digest(work/'probability.c'),dll=digest(destination),
               initialization='Fixed priors for G0 and G1 specified in probability.c. Full, reset, and grouped context variants use the frozen neutral hierarchical prior.'))


@lru_cache
def library(frozen_prior):
    lib=ct.CDLL(str(MATCHED_DLL if frozen_prior else DLL))
    lib.model_new.restype=ct.c_void_p
    lib.model_new.argtypes=[ct.c_int]*6
    lib.model_free.argtypes=[ct.c_void_p]
    lib.set_mode.argtypes=[ct.c_void_p,ct.c_int]
    lib.measurements.argtypes=[ct.c_void_p,ct.c_void_p]
    lib.frame.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int]+[ct.c_void_p]*4
    return lib


class ControlledRange:
    def __init__(self,cfg,mode):
        self.lib=library(mode=='freeze-neutral')
        self.p=self.lib.model_new(*(cfg[k] for k in ('history','strength','mag_step','scale_weight','activity_bins','smooth')))
        if not self.p:
            raise ValueError('Range state allocation failed')
        self.lib.set_mode(self.p,MODES[mode])

    def close(self):
        self.lib.model_free(self.p)

    def frame(self,signed,prediction,indexes,features,payload=None):
        n=len(signed)
        values,pred,k,detail=(np.ascontiguousarray(v,dtype=d)
                             for v,d in zip((signed,prediction,indexes,features),('i4','i4','u1','u1')))
        read=payload is not None
        data=np.frombuffer(payload,'u1') if read else np.empty(64*n+16,'u1')
        result=self.lib.frame(self.p,data.ctypes.data,len(data),int(read),n,values.ctypes.data,
                              pred.ctypes.data,k.ctypes.data,detail.ctypes.data)
        if result<0:
            raise ValueError(f'Controlled range error {result}')
        return values if read else data[:result].tobytes()

    def stats(self):
        out=np.empty(8,'f8')
        self.lib.measurements(self.p,out.ctypes.data)
        return [dict(event=label,bits=float(out[i]),events=int(out[i+4]))
                for i,label in enumerate(('zero','sign','exponent','mantissa'))]


def validate():
    from ablation_codec import vc, SETTINGS
    rng=np.random.default_rng(42)
    settings=SETTINGS['entropy']
    original=vc.AdaptiveRange(settings)
    enc={mode:ControlledRange(settings,mode) for mode in MODES}
    dec={mode:ControlledRange(settings,mode) for mode in MODES}
    proofs=[]
    for frame in range(4):
        p=rng.integers(-32768,32768,6000,dtype='i4')
        y=rng.integers(-32768,32768,6000,dtype='i4')
        p[:6]=[-32768,32767,0,0,32767,-32768]
        y[:6]=[32767,-32768,-32768,32767,0,0]
        k=rng.integers(0,11,len(y),dtype='u1')
        detail=rng.integers(0,8,len(y),dtype='u1')
        target=y-p
        baseline=original.frame(target,p,k,detail)
        for mode,state in enc.items():
            coded=state.frame(target,p,k,detail)
            if mode=='full-audit':
                assert coded==baseline
            assert np.array_equal(dec[mode].frame(np.empty_like(y),p,k,detail,coded),target)
            proofs.append(dict(mode=mode,frame=frame,events=len(y),bytes=len(coded),exact=True))
    original.close()
    for x in (*enc.values(),*dec.values()):
        x.close()
    write(STUDY/'results/range_edge_cases.json',proofs)


if __name__=='__main__':
    if '--matched-only' not in sys.argv:
        build()
    build(matched_only=True)
    validate()
