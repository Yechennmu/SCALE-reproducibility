"""Phase-causal local linear prediction from paired T1/T2/FLAIR pixels."""

from functools import lru_cache

import numpy as np

from .polyphase import med_neighbors, stage_positions
from .predictor import med_prediction


def contrast_radius(level):
    return max(1, (7 + (1 << level) - 1) // (1 << level))


@lru_cache(maxsize=16)
def _known_neighbors(shape, stage, radius, count):
    # Coordinates are static for each phase. A zero-valued decoded sample is valid.
    height, width = shape
    stage_targets = stage_positions(shape)[stage == "B"]
    slots = np.full((height, width), -1, dtype=np.int32)
    slots[stage_targets[:, 0], stage_targets[:, 1]] = np.arange(len(stage_targets))
    coordinates = np.zeros((len(stage_targets), count, 2), dtype=np.int32)
    available = np.zeros((len(stage_targets), count), dtype=bool)
    offsets = sorted(
        ((row, col) for row in range(-radius, radius + 1) for col in range(-radius, radius + 1)),
        key=lambda item: (item[0] ** 2 + item[1] ** 2, *item),
    )
    offsets = np.asarray(offsets, dtype=np.int32)
    for begin in range(0, len(stage_targets), 1024):
        targets = stage_targets[begin:begin + 1024]
        neighbors = targets[:, None, :] + offsets
        rows, cols = neighbors.transpose(2, 0, 1)
        known = ((rows % 2 == 0) & (cols % 2 == 0)) if stage == "A" else (rows % 2 == cols % 2)
        valid = known & (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        ranks = np.cumsum(valid, axis=1) - 1
        batch, entry = np.nonzero(valid & (ranks < count))
        selected = ranks[batch, entry]
        coordinates[begin + batch, selected] = neighbors[batch, entry]
        available[begin + batch, selected] = True
    return slots, coordinates, available


def local_contrast_predict(work, positions, stage, t1_slice, t2_slice, k_neighbors=16, *, radius=7):
    """Fit ridge-regularized OLS to the nearest known pairs and predict in int64."""
    if work.shape != t1_slice.shape or work.shape != t2_slice.shape:
        raise ValueError("local contrast requires matching reference shapes")
    if radius < 1 or k_neighbors < 1:
        raise ValueError("local contrast requires a positive radius and neighbor count")
    prediction = med_prediction(*med_neighbors(work, positions, stage))
    if not len(positions):
        return prediction
    slots, coordinates, available = _known_neighbors(work.shape, stage, radius, k_neighbors)
    indices = slots[positions[:, 0], positions[:, 1]]
    use = available[indices].sum(axis=1) >= 8
    if not use.any():
        return prediction
    pairs = coordinates[indices[use]]
    valid = available[indices[use]]
    rows, cols = pairs.transpose(2, 0, 1)
    design = np.stack((t1_slice[rows, cols], t2_slice[rows, cols], valid), axis=-1).astype(np.float64)
    design *= valid[..., None]
    response = np.where(valid, work[rows, cols], 0).astype(np.float64)
    transposed = design.transpose(0, 2, 1)
    coefficients = np.linalg.solve(transposed @ design + np.eye(3), transposed @ response[..., None])[..., 0]
    targets = positions[use]
    rows, cols = targets.T
    predicted = coefficients[:, 0] * t1_slice[rows, cols] + coefficients[:, 1] * t2_slice[rows, cols] + coefficients[:, 2]
    prediction[use] = np.rint(predicted).astype(np.int64)
    return prediction
