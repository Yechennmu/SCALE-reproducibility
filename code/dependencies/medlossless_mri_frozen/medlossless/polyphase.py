"""Causal two-stage refinement of a decimated integer image."""

from functools import lru_cache

import numpy as np


def _positions(mask):
    positions = np.argwhere(mask)
    positions.setflags(write=False)
    return positions


@lru_cache(maxsize=32)
def stage_positions(shape):
    """Return immutable row-major (row, col) indexes for stages A and B."""
    height, width = shape
    if min(height, width) < 1:
        raise ValueError("image dimensions must be positive")
    row_odd = (np.arange(height, dtype=np.int64)[:, None] % 2) == 1
    col_odd = (np.arange(width, dtype=np.int64)[None, :] % 2) == 1
    return _positions(row_odd & col_odd), _positions(row_odd ^ col_odd)


def level_shapes(shape, levels=3):
    """Return finest-to-coarsest shapes, including both endpoints."""
    height, width = map(int, shape)
    if min(height, width) < 1 or not isinstance(levels, int) or levels < 0:
        raise ValueError("positive dimensions and nonnegative levels required")
    shapes = [(height, width)]
    for _ in range(levels):
        height, width = (height + 1) // 2, (width + 1) // 2
        shapes.append((height, width))
    return shapes


def _check_image(image):
    if image.ndim != 2 or image.dtype.kind not in "iu" or not image.size:
        raise ValueError("expected a nonempty 2D integer image")


def decompose(image, levels=3):
    """Return the coarsest image and (shape, A indexes, B indexes) per level."""
    image = np.asarray(image)
    _check_image(image)
    layouts = []
    for shape in level_shapes(image.shape, levels)[:-1]:
        layouts.append((shape, *stage_positions(shape)))
        image = image[::2, ::2]
    return image, layouts


_OFFSETS = {
    "A": np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=np.int64),
    "B": np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int64),
}


def med_neighbors(level_img_known, positions, stage):
    """Gather causal JPEG-LS MED neighbors as ``(N, W, NW, valid)``.

    The two-stage polyphase order makes only coarse pixels available during
    stage A.  During stage B, coarse pixels and completed stage-A pixels are
    available.  The phase mask therefore supplies causal validity without
    reading any target pixels.
    """
    image = np.asarray(level_img_known)
    _check_image(image)
    positions = np.asarray(positions)
    if stage not in ("A", "B") or positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("expected stage A or B and (N, 2) positions")
    if positions.dtype.kind not in "iu" or np.any(positions < 0):
        raise ValueError("positions must be nonnegative integer coordinates")
    row_odd, col_odd = (positions % 2).astype(bool).T
    valid_phase = row_odd & col_odd if stage == "A" else row_odd ^ col_odd
    if not np.all(valid_phase):
        raise ValueError("med_neighbors: positions do not match the requested stage")
    height, width = image.shape
    if np.any(positions[:, 0] >= height) or np.any(positions[:, 1] >= width):
        raise ValueError("position outside image")
    offsets = np.array([[-1, 0], [0, -1], [-1, -1]], dtype=np.int64)
    locations = positions.astype(np.int64)[:, None, :] + offsets
    rows, cols = locations[:, :, 0], locations[:, :, 1]
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    row_even = (rows % 2) == 0
    col_even = (cols % 2) == 0
    coarse = row_even & col_even
    stage_a = (~row_even) & (~col_even)
    known_phase = coarse if stage == "A" else (coarse | stage_a)
    valid &= known_phase
    values = np.zeros(valid.shape, dtype=image.dtype)
    values[valid] = image[rows[valid], cols[valid]]
    return values, valid


def neighbors(level_img_known, positions, stage):
    """Gather causal neighbors and validity flags; padding values are zero."""
    image = np.asarray(level_img_known)
    _check_image(image)
    positions = np.asarray(positions)
    if stage not in _OFFSETS or positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("expected stage A or B and (N, 2) positions")
    if positions.dtype.kind not in "iu" or np.any(positions < 0):
        raise ValueError("positions must be nonnegative integer coordinates")
    height, width = image.shape
    if np.any(positions[:, 0] >= height) or np.any(positions[:, 1] >= width):
        raise ValueError("position outside image")
    row_odd, col_odd = (positions % 2).astype(bool).T
    valid_phase = row_odd & col_odd if stage == "A" else row_odd ^ col_odd
    if not np.all(valid_phase):
        raise ValueError("positions do not match the requested stage")
    locations = positions.astype(np.int64)[:, None, :] + _OFFSETS[stage]
    rows, cols = locations[:, :, 0], locations[:, :, 1]
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    values = np.zeros(valid.shape, dtype=image.dtype)
    values[valid] = image[rows[valid], cols[valid]]
    return values, valid


def compose(coarsest, layouts, phase_values):
    """Invert decomposition from per-stage values in finest-to-coarsest order."""
    image = np.asarray(coarsest)
    _check_image(image)
    if len(layouts) != len(phase_values):
        raise ValueError("phase values must be supplied at every level")
    for (shape, phase_a, phase_b), (values_a, values_b) in zip(
        reversed(layouts), reversed(phase_values)
    ):
        refined = np.empty(shape, dtype=image.dtype)
        if refined[::2, ::2].shape != image.shape:
            raise ValueError("incompatible coarsest shape")
        refined[::2, ::2] = image
        for positions, values in ((phase_a, values_a), (phase_b, values_b)):
            values = np.asarray(values)
            if values.shape != (len(positions),) or values.dtype != image.dtype:
                raise ValueError("phase values must match position count and image dtype")
            refined[positions[:, 0], positions[:, 1]] = values
        image = refined
    return image
