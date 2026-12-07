"""Numerical correction and range wrapper adapted from the verified IXI experiment.

The original features, fit, and native range wrapper are preserved. The TRABIT
integration supplies one modality and a reconstructed or source previous slice.
"""
import ctypes as ct
from pathlib import Path
import numpy as np
from medlossless.polyphase import neighbors

DIRECTORY = Path(__file__).resolve().parent

SHAPE = (2 * 3 * 2 * 3, 9)


DIVISOR = 128


def features(work, positions, stage, refs, prior, p0, vals, valid, modality, full_shape):
    stride = 1
    while tuple((n + stride - 1) // stride for n in full_shape) != work.shape:
        stride *= 2
        if stride > 2 * max(full_shape):
            raise ValueError('Unmatched refinement grid')
    p0 = p0.astype(np.int64)
    v = np.where(valid, vals, p0[:, None]).astype(np.int64)
    mean = (v.sum(axis=1) + 2) // 4
    spread = v.max(axis=1) - v.min(axis=1)
    a, b, c, d = v.T if stage == 'B' else v[:, [0, 3, 1, 2]].T
    w1, w2 = 4 + abs(c-d), 4 + abs(a-b)
    edge = ((a+b)*w1 + (c+d)*w2 + w1+w2) // (2*(w1+w2))
    blank = np.zeros_like(p0)
    row, col = positions.T

    def guide(source):
        nv, _ = neighbors(source, positions, stage)
        center = source[row, col].astype(np.int64)
        nv = np.where(valid, nv, center[:,None]).astype(np.int64)
        weights = 1024 // (1 + np.minimum(abs(nv-center[:,None]), 1023))
        w = weights.sum(axis=1)
        interp = ((weights*v).sum(axis=1) + w//2) // w
        return center - (nv.sum(axis=1)+2)//4, interp-mean

    ref_detail, ref_interp = guide(refs[-1]) if modality else (blank, blank)
    if prior is None:
        temporal, prior_detail, prior_interp = blank, blank, blank
    else:
        plane = prior[::stride, ::stride]
        temporal = plane[row,col].astype(np.int64)-p0
        prior_detail, prior_interp = guide(plane)
    f = np.column_stack((np.full_like(p0, 16), mean-p0, edge-mean,
                         (a+b-c-d)//2, ref_detail, ref_interp, temporal, prior_detail, prior_interp))
    intensity = (p0 >= 16).astype(int) + (p0 >= 128)
    group = ((modality*3 + min(stride.bit_length()-1, 2))*2 + int(stage=='B'))*3 + intensity
    return f, group, spread


class Correction:
    def __init__(self, coefficients=None):
        self.coefficients = coefficients
        self.normal = np.zeros((SHAPE[0], SHAPE[1], SHAPE[1]))
        self.rhs = np.zeros(SHAPE)

    def observe(self, residual):
        f, g, spread = self.latest
        for group in np.unique(g):
            take = g == group
            local = 12. + spread[take] / 4
            design = f[take] / local[:,None]
            response = residual[take] / local
            # Robustify rare large misses relative to variation in known neighbours.
            weight = np.minimum(1., 2. / np.maximum(np.abs(response), 1.e-8))
            self.normal[group] += (design.T * weight) @ design
            self.rhs[group] += design.T @ (response * weight)

    def fit(self):
        coefs = np.linalg.solve(self.normal + 8*np.eye(SHAPE[1]), self.rhs[...,None])[...,0]
        return np.clip(np.rint(coefs * DIVISOR), -2048, 2048).astype('<i2')


DLL = DIRECTORY/'ixi_entropy_opt.dll'
LIB = ct.CDLL(str(DLL))
LIB.model_new.restype = ct.c_void_p
LIB.model_free.argtypes = [ct.c_void_p]
LIB.frame.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,
                      ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p]


class RangeModel:
    def __init__(self):
        self.state = LIB.model_new()
        if not self.state:
            raise MemoryError('Range model allocation failed')

    def close(self):
        if self.state:
            LIB.model_free(self.state)
            self.state = None

    def frame(self, signed, prediction, indexes, features, payload=None):
        n = len(signed)
        if any(arr.shape != (n,) for arr in (prediction,indexes,features)):
            raise ValueError('Shape mismatch in range model contexts')
        k = np.ascontiguousarray(indexes,dtype=np.uint8)
        pred = np.ascontiguousarray(prediction,dtype=np.int32)
        f = np.ascontiguousarray(features,dtype=np.uint8)
        values = np.ascontiguousarray(signed,dtype=np.int32)
        read = payload is not None
        data = np.frombuffer(payload,dtype=np.uint8) if read else np.empty(64*n+16,dtype=np.uint8)
        count = LIB.frame(self.state,data.ctypes.data,len(data),int(read),n,values.ctypes.data,
                          pred.ctypes.data,k.ctypes.data,f.ctypes.data)
        if count < 0:
            raise ValueError(f'Range coder failed with status {count} for {n} samples')
        return values if read else data[:count].tobytes()
