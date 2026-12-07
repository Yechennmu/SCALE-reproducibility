"""Causal Rice scale and quantizer for the frozen M2 profile."""

from functools import lru_cache
import itertools

import numpy as np


SAME_SLICE_NEIGHBORS = 12
PREVIOUS_SLICE_WEIGHT = 0.55
RICE_C = 0.60
K_MIN = 3
K_MAX = 9
MISSING = np.iinfo(np.int32).max
PREVIOUS_OFFSETS = np.asarray(list(itertools.product(range(-1, 2), repeat=2)))


@lru_cache(maxsize=2)
def current_offsets(stage):
    grid = itertools.product(range(-3, 4), repeat=2)
    if stage == "A":
        valid = ((y, x) for y, x in grid if y % 2 and x % 2)
    elif stage == "B":
        valid = ((y, x) for y, x in grid if (y + x) % 2)
    else:
        raise ValueError("unknown pyramid stage")
    closest = sorted(valid, key=lambda point: (point[0] ** 2 + point[1] ** 2, point))
    return np.asarray(closest[:SAME_SLICE_NEIGHBORS])


def pairwise_scale(image, positions, offsets):
    rows = positions[:, 0, None] + offsets[:, 0]
    cols = positions[:, 1, None] + offsets[:, 1]
    height, width = image.shape
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    values = np.full(rows.shape, MISSING, dtype=np.int32)
    values[valid] = image[rows[valid], cols[valid]]
    values.sort(axis=1)
    count = valid.sum(axis=1)
    ranks = np.arange(values.shape[1])
    values[ranks >= count[:, None]] = 0
    total = (values * (2 * ranks + 1 - count[:, None])).sum(axis=1)
    pairs = count * (count - 1) // 2
    return np.maximum(0.5, total / np.maximum(1, pairs)).astype(np.float32)


def neighborhood_scale(work, previous, positions, stage, level):
    same = pairwise_scale(work, positions, current_offsets(stage))
    if previous is None:
        return same
    stride = 1 << level
    last = pairwise_scale(previous[::stride, ::stride], positions, PREVIOUS_OFFSETS)
    return (1 - PREVIOUS_SLICE_WEIGHT) * same + PREVIOUS_SLICE_WEIGHT * last


def frozen_rice_k(scales):
    log_scale = np.log2(scales.astype(np.float64) * RICE_C)
    return np.clip(np.rint(log_scale), K_MIN, K_MAX).astype(np.int64)
