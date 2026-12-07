"""Integer medians and exact pairwise variation for a causal neighborhood."""

from itertools import combinations

import numpy as np


def _validated(values, valid):
    values = np.asarray(values)
    valid = np.asarray(valid)
    if values.ndim != 2 or values.shape[1] != 4 or valid.shape != values.shape:
        raise ValueError("expected matching (N, 4) values and validity arrays")
    if values.dtype.kind not in "iu" or valid.dtype != np.bool_:
        raise ValueError("expected integer values and a boolean mask")
    if values.size and (int(values.min()) < -(1 << 31) or int(values.max()) >= 1 << 32):
        raise ValueError("neighbor values must be representable by int32 or uint32")
    return values.astype(np.int64, copy=False), valid


def median_prediction(values, valid):
    """Take the lower-rounded median of valid pixels (zero if all are missing)."""
    values, valid = _validated(values, valid)
    counts = np.sum(valid, axis=1, dtype=np.int64)
    sorted_values = np.sort(np.where(valid, values, np.iinfo(np.int64).max), axis=1)
    rows = np.arange(len(values), dtype=np.int64)
    lower = np.where(counts, sorted_values[rows, np.maximum(counts - 1, 0) // 2], 0)
    upper = np.where(counts, sorted_values[rows, counts // 2], 0)
    return (lower + upper) // 2


def med_prediction(values, valid):
    """Return the JPEG-LS MED prediction for ``(N, W, NW)`` neighbors.

    Rows with fewer than three causal neighbors use the existing lower-rounded
    median fallback.  Values and all intermediate calculations stay in int64
    so int16 extrema cannot overflow.
    """
    values = np.asarray(values)
    valid = np.asarray(valid)
    if values.ndim != 2 or values.shape[1] != 3 or valid.shape != values.shape:
        raise ValueError("expected matching (N, 3) MED values and validity arrays")
    if values.dtype.kind not in "iu" or valid.dtype != np.bool_:
        raise ValueError("expected integer values and a boolean mask")
    if values.size and (int(values.min()) < -(1 << 31) or int(values.max()) >= 1 << 32):
        raise ValueError("neighbor values must be representable by int32 or uint32")
    values = values.astype(np.int64, copy=False)
    counts = np.sum(valid, axis=1, dtype=np.int64)
    prediction = np.zeros(len(values), dtype=np.int64)
    complete = counts == 3
    if np.any(complete):
        complete_values = values[complete]
        n_value, w_value, nw_value = complete_values.T
        prediction[complete] = np.where(
            nw_value >= np.maximum(n_value, w_value),
            np.minimum(n_value, w_value),
            np.where(
                nw_value <= np.minimum(n_value, w_value),
                np.maximum(n_value, w_value),
                n_value + w_value - nw_value,
            ),
        )
    fallback = ~complete & (counts > 0)
    if np.any(fallback):
        fallback_values = values[fallback]
        fallback_valid = valid[fallback]
        sorted_values = np.sort(
            np.where(fallback_valid, fallback_values, np.iinfo(np.int64).max), axis=1
        )
        fallback_counts = counts[fallback]
        rows = np.arange(len(fallback_values), dtype=np.int64)
        lower = sorted_values[rows, np.maximum(fallback_counts - 1, 0) // 2]
        upper = sorted_values[rows, fallback_counts // 2]
        prediction[fallback] = (lower + upper) // 2
    return prediction


def pairwise_variation(values, valid):
    """Return integer numerator and denominator of mean pairwise |difference|."""
    values, valid = _validated(values, valid)
    totals = np.zeros(len(values), dtype=np.int64)
    pairs = np.zeros(len(values), dtype=np.int64)
    for first, second in combinations(range(4), 2):
        use = valid[:, first] & valid[:, second]
        totals += np.where(use, np.abs(values[:, first] - values[:, second]), 0)
        pairs += use.astype(np.int64)
    return totals, np.maximum(pairs, 1)


def residuals(target, prediction):
    """Subtract in int64 and return int32 residuals without silent wraparound."""
    result = target.astype(np.int64) - prediction.astype(np.int64)
    limits = np.iinfo(np.int32)
    if np.any((result < limits.min) | (result > limits.max)):
        raise ValueError("residual is outside int32")
    return result.astype(np.int32)
