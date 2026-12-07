"""Configured native range state with the original IXI frame ABI."""
import ctypes as ct
from pathlib import Path
import numpy as np

LIB = ct.CDLL(str(Path(__file__).resolve().with_name('range.dll')))
LIB.model_new.restype = ct.c_void_p
LIB.model_new.argtypes = [ct.c_int]*6
LIB.model_free.argtypes = [ct.c_void_p]
LIB.frame.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int] + [ct.c_void_p]*4

class AdaptiveRange:
    def __init__(self, cfg):
        self.state = LIB.model_new(*(cfg[key] for key in ('history','strength','mag_step','scale_weight','activity_bins','smooth')))
        if not self.state:
            raise ValueError('Invalid range configuration or allocation failure')

    def close(self):
        if self.state:
            LIB.model_free(self.state)
            self.state = None

    def frame(self,signed,prediction,indexes,features,payload=None):
        n = len(signed)
        values,pred,k,detail = (np.ascontiguousarray(v,dtype=d) for v,d in
                                zip((signed,prediction,indexes,features),('i4','i4','u1','u1')))
        read = payload is not None
        data = np.frombuffer(payload,dtype='u1') if read else np.empty(64*n+16,dtype='u1')
        count = LIB.frame(self.state,data.ctypes.data,len(data),int(read),n,values.ctypes.data,
                          pred.ctypes.data,k.ctypes.data,detail.ctypes.data)
        if count < 0:
            raise ValueError(f'Range frame error {count}')
        return values if read else data[:count].tobytes()
