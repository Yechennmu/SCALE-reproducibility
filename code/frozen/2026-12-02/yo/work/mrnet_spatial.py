"""A transmitted per-frame linear correction from fully decoded polyphase neighbours."""
import numpy as np


def design(plane, pos, stage, p):
    # A targets odd/odd positions; B targets the two remaining checkerboards.
    # Each pair has already been decoded in an earlier stage by construction.
    rows, cols = pos.T
    height, width = plane.shape
    pairs = []
    for dr in range(0, 8):
        for dc in range(-7, 8):
            if (dr == 0 and dc <= 0) or dr*dr+dc*dc > 50:
                continue
            known = (dr%2 and dc%2) if stage == "A" else (dr+dc)%2
            if not known:
                continue
            vals = []
            for sign in (1, -1):
                yy, xx = rows+sign*dr, cols+sign*dc
                valid = (yy>=0) & (yy<height) & (xx>=0) & (xx<width)
                vals.append(np.where(valid, plane[yy.clip(0,height-1),xx.clip(0,width-1)], p))
            pairs.append((vals[0]+vals[1]+1)//2-p)
    return np.column_stack((np.ones(len(p),"i4"),*pairs)).astype("i4")


def coefficient_bytes(x):
    return 3*x.shape[1]*2


def fit(x, p, residual):
    groups = np.searchsorted([12,65],p)
    weights = np.zeros((3,x.shape[1]),dtype="<i2")
    for group in range(3):
        active = groups == group
        if active.sum() < 5*x.shape[1]:
            continue
        a = x[active].astype(float)
        target = residual[active].astype(float)
        scale = 3+np.mean(abs(a[:,1:]),axis=1)*.3
        reg = (12+len(a)*.0005)*np.eye(a.shape[1])
        w = scale**-2
        coef = np.linalg.solve((a.T*w)@a+reg,a.T@(target*w))
        w *= np.minimum(1., 1.5*scale/np.maximum(abs(target-a@coef),1e-6))
        coef = np.linalg.solve((a.T*w)@a+reg,a.T@(target*w))
        weights[group] = np.rint(coef*256).clip(-8192,8192).astype("<i2")
    return weights.tobytes()


def correct(x,p,side):
    coef = np.frombuffer(side,"<i2").reshape(3,x.shape[1])
    product = np.sum(x*coef[np.searchsorted([12,65],p)],axis=1)
    return ((product+128)//256).astype("i4")
