"""Single-sequence copy of the frozen IXI numerical features, with optional causal 3-D taps."""
import numpy as np
from medlossless.polyphase import neighbors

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


def context(work, positions, stage, refs, prior, prediction, shape):
    values, valid = neighbors(work, positions, stage)
    design, groups, spread = features(work, positions, stage, refs, prior, prediction,
                                      values, valid, 0, shape)
    zeros = np.count_nonzero((values == 0) & valid, axis=1)
    groups_of_zeros = ((zeros != 0).astype(np.uint8) + (zeros >= 2) + (zeros >= 4))
    return design, groups, spread, 2 * groups_of_zeros


def corrected(prediction, design, groups, coefficients):
    delta = ((design * coefficients[groups]).sum(axis=1) + DIVISOR // 2) // DIVISOR
    return np.clip(prediction + delta, -32768, 32767)



COLUMNS = [0, 1, 2, 3, 6, 7, 8]
# The current-plane offsets always fall on a completed phase.
CURRENT = {
    'A': [(-1,-1),(-1,1),(1,-1),(1,1),(-3,-1),(-3,1),(3,-1),(3,1),
          (-1,-3),(-1,3),(1,-3),(1,3)],
    'B': [(-1,0),(1,0),(0,-1),(0,1),(-2,-1),(-2,1),(2,-1),(2,1),
          (-1,-2),(1,-2),(-1,2),(1,2)]}
PREVIOUS = [(0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1),
            (-2,0),(2,0),(0,-2),(0,2)]
SECOND = PREVIOUS[:9]

def taps(image, positions, offsets, pred):
    if image is None:
        return np.zeros((len(pred),len(offsets)),dtype='i4')
    offsets = np.asarray(offsets)
    y = positions[:,0,None]+offsets[:,0]
    x = positions[:,1,None]+offsets[:,1]
    h,w = image.shape
    values = image[y.clip(0,h-1),x.clip(0,w-1)].astype('i4')
    valid = (y>=0)&(y<h)&(x>=0)&(x<w)&(values!=0)
    return np.where(valid,values-pred[:,None],0).astype('i4')

def design_at(work, positions, stage, refs, prior, second, p, shape, extended, older_planes=()):
    design, groups, spread, detail = context(work,positions,stage,refs,prior,p,shape)
    original = design[:,COLUMNS].astype('i4')
    if not extended:
        return original,groups,spread,detail
    stride=1
    while tuple((n+stride-1)//stride for n in shape)!=work.shape:
        stride*=2
    first_grid = None if prior is None else prior[::stride,::stride]
    second_grid = None if second is None else second[::stride,::stride]
    current = taps(work,positions,CURRENT[stage],p)
    prev = taps(first_grid,positions,PREVIOUS,p)
    older = taps(second_grid,positions,SECOND,p)
    blocks = [original,current,prev,older]
    if extended == 'deep':
        for plane in older_planes:
            grid = None if plane is None else plane[::stride,::stride]
            blocks.append(taps(grid,positions,SECOND,p))
        # Align the previous plane with known sites of this refinement phase.
        # Compare nine translations. Every current-plane patch site is causal.
        shifts = PREVIOUS[:9]
        scores, candidates, adjusted = [], [], []
        known = current[:,:4]
        for dy,dx in shifts:
            offsets = [(y+dy,x+dx) for y,x in CURRENT[stage][:4]]
            matched = taps(first_grid,positions,offsets,p)
            delta = known-matched
            center = prev[:,len(candidates)]
            scores.append(np.mean(np.abs(delta),axis=1))
            candidates.append(center)
            adjusted.append(center+np.median(delta,axis=1))
        score = np.stack(scores,axis=1)
        raw = np.stack(candidates,axis=1)
        aligned = np.stack(adjusted,axis=1)
        for band in (12.,48.):
            weight = 1/(band+score)**3
            norm = weight.sum(axis=1)
            blocks.append(np.column_stack((np.rint((weight*raw).sum(axis=1)/norm),
                                           np.rint((weight*aligned).sum(axis=1)/norm))).astype('i4'))
        direct = np.stack([prev[:,PREVIOUS.index(offset)] for offset in CURRENT[stage][:4]],axis=1)
        delta = known-direct
        blocks.append(np.column_stack((prev[:,0]+np.rint(np.median(delta,axis=1)),
            prev[:,0]+np.rint(np.mean(delta,axis=1)))).astype('i4'))
    return np.column_stack(blocks),groups,spread,detail

def used_columns(cfg):
    mode = cfg.get('extension')
    if mode=='first':
        return list(range(32))
    if mode=='compact':
        return list(range(11))+list(range(19,28))+[32]
    if mode=='deep':
        return list(range(65))
    if mode=='history':
        return list(range(59))
    if mode=='aligned':
        return list(range(41))+list(range(59,65))
    if mode=='full':
        return list(range(41))
    if mode is None:
        return list(range(7))
    raise ValueError(f'Unknown neighborhood {mode}')
