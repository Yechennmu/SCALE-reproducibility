"""Alternative causal scale estimators for the indexed TRABIT stream."""

from functools import lru_cache
from itertools import product

import numpy as np

from medlossless.no_anchor_rice import (current_offsets, mix_scale, pairwise_scale,
                                       profile_rice_k as original_rice, quantize_scale)


DEFAULT = ('pair', 12, 1)
GEOMETRIES = (DEFAULT, ('pair', 4, 1), ('pair', 8, 1), ('pair', 20, 1), ('pair', 28, 1),
              ('pair', 12, 0), ('pair', 12, 2), ('pair', 12, 3), ('pair', 20, 2),
              ('range', 4, 1), ('range', 12, 1), ('range', 20, 2),
              ('mad', 4, 1), ('mad', 8, 1), ('mad', 12, 1), ('mad', 20, 2))


@lru_cache(maxsize=32)
def offsets(stage, limit):
    if limit <= 12:
        return current_offsets(stage)[:limit]
    grid = list(product(range(-5, 6), repeat=2))
    allowed = ((y, x) for y, x in grid if (y % 2 and x % 2 if stage == 'A' else (y+x) % 2))
    return np.asarray(sorted(allowed, key=lambda item: (item[0]**2 + item[1]**2, item))[:limit])


@lru_cache(maxsize=8)
def prior_offsets(radius):
    return np.asarray(list(product(range(-radius, radius+1), repeat=2)))


def deviation(image, positions, neighbors, metric):
    if metric == 'pair':
        if len(neighbors) == 1:
            return np.full(len(positions), 0.5, dtype=np.float32)
        return pairwise_scale(image, positions, neighbors)
    rows = positions[:, 0, None] + neighbors[:, 0]
    cols = positions[:, 1, None] + neighbors[:, 1]
    height, width = image.shape
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    values = image[rows.clip(0,height-1), cols.clip(0,width-1)].astype(np.float32)
    if metric == 'range':
        difference = np.max(values, axis=1, where=valid, initial=-np.inf) - np.min(
            values, axis=1, where=valid, initial=np.inf)
    else:
        count = np.maximum(valid.sum(axis=1), 1)
        mean = np.sum(values, axis=1, where=valid) / count
        difference = np.sum(np.abs(values - mean[:, None]), axis=1, where=valid) / count
    return np.maximum(0.5, difference).astype(np.float32)


def components(image, previous, positions, stage, level, geometry):
    metric, count, radius = geometry
    same = deviation(image, positions, offsets(stage, count), metric)
    if previous is None or radius == 0:
        return same, None
    stride = 1 << level
    return same, deviation(previous[::stride, ::stride], positions, prior_offsets(radius), metric)


def rice_indexes(image, previous, positions, stage, level, rice_profile, geometry_table):
    if geometry_table is None:
        return original_rice(image, previous, positions, stage, level, rice_profile)
    stage_index = stage == 'B'
    weight, factor, k_min, k_max = rice_profile[level][stage_index]
    geometry = geometry_table[level][stage_index]
    same, last = components(image, previous if weight else None, positions, stage, level, geometry)
    return quantize_scale(mix_scale(same, last, weight), factor, k_min, k_max)


def check_geometry(table, levels):
    if table is None:
        return None
    if len(table) != levels or any(len(row) != 2 for row in table):
        raise ValueError('invalid TRABIT Rice geometry table')
    table = tuple(tuple(tuple(item) for item in row) for row in table)
    if any(item not in GEOMETRIES for row in table for item in row):
        raise ValueError('unsupported TRABIT Rice geometry')
    return table
