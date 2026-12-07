"""Extract a brain mask from T1 and serialize it as alternating uint16 runs."""

from math import prod
from operator import index

import numpy as np


MAX_RUN = 65535
RUN_DTYPE = np.dtype("<u2")


def extract_brain_mask(t1_volume: np.ndarray, threshold_ratio: float = 0.02) -> np.ndarray:
    """Keep positions strictly above the requested fraction of the T1 maximum."""
    t1 = np.asarray(t1_volume, dtype=np.float32)
    if t1.ndim != 3 or not t1.size:
        raise ValueError("expected a nonempty 3D T1 volume")
    if not 0 <= threshold_ratio <= 1:
        raise ValueError("threshold_ratio must be in [0, 1]")
    max_value = float(t1.max())
    if max_value < 1:
        return np.ones(t1.shape, dtype=bool)
    return t1 > (max_value * threshold_ratio)


def rle_encode_mask(mask: np.ndarray) -> bytes:
    """Write the initial bit, then alternating little-endian uint16 lengths."""
    mask = np.asarray(mask)
    if mask.ndim != 3 or not mask.size or mask.dtype != np.bool_:
        raise ValueError("expected a nonempty 3D boolean mask")
    flat = mask.ravel()
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    lengths = np.diff(boundaries, prepend=0, append=flat.size)
    if np.any(lengths > MAX_RUN):
        # An empty opposite run lets a long run continue without flipping value.
        chunks = []
        for length in lengths.tolist():
            full_chunks, remainder = divmod(length - 1, MAX_RUN)
            chunks.extend([MAX_RUN, 0] * full_chunks)
            chunks.append(remainder + 1)
        lengths = np.asarray(chunks)
    return bytes([int(flat[0])]) + lengths.astype(RUN_DTYPE).tobytes()


def rle_decode_mask(data: bytes, shape: tuple) -> np.ndarray:
    """Read alternating runs and verify they fill exactly the requested shape."""
    shape = tuple(index(dimension) for dimension in shape)
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("expected a nonempty 3D mask shape")
    if len(data) < 3 or len(data) % 2 != 1 or data[0] not in (0, 1):
        raise ValueError("invalid brain mask RLE header or length")

    lengths = np.frombuffer(data, dtype=RUN_DTYPE, offset=1)
    empty = np.flatnonzero(lengths == 0)
    if empty.size and (
        empty[0] == 0 or empty[-1] == len(lengths) - 1
        or np.any(lengths[empty - 1] != MAX_RUN)
    ):
        raise ValueError("invalid brain mask RLE continuation")
    if int(lengths.sum(dtype=np.uint64)) != prod(shape):
        raise ValueError("brain mask RLE lengths do not match shape")

    values = (np.arange(len(lengths)) % 2 != 0) ^ bool(data[0])
    return np.repeat(values, lengths).reshape(shape)


def extract_and_smooth_brain_mask(
    t1_volume: np.ndarray, threshold_ratio: float = 0.0, closing_radius: int = 3,
) -> np.ndarray:
    """Apply cubic closing with a zero exterior and retain the original foreground."""
    from scipy.ndimage import maximum_filter, minimum_filter

    radius = index(closing_radius)
    if radius < 0:
        raise ValueError("closing_radius must be nonnegative")
    mask = extract_brain_mask(t1_volume, threshold_ratio)
    if not radius:
        return mask
    # Padding retains the dilation outside the volume for the erosion at its border.
    padded = np.pad(mask, radius, constant_values=False)
    dilated = maximum_filter(padded, size=2 * radius + 1, mode="constant", cval=0)
    closed = minimum_filter(dilated, size=2 * radius + 1, mode="constant", cval=0)
    return mask | closed[radius:-radius, radius:-radius, radius:-radius]
