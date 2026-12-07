"""Causal flat-region candidates for MRI polyphase refinement."""

import numpy as np


def _flat_value(values, valid):
    limits = np.iinfo(np.int64)
    values = np.asarray(values, dtype=np.int64)
    minimum = np.where(valid, values, limits.max).min(axis=1)
    maximum = np.where(valid, values, limits.min).max(axis=1)
    return (valid.sum(axis=1) >= 2) & (minimum == maximum), minimum


def is_flat_3d(values, valid, prev_values=None, prev_valid=None):
    """Flag equal causal neighbors, optionally requiring the same previous-slice value.

    A flagged neighborhood is a candidate. It can still have a nonzero MED
    residual at its unknown center.
    """
    if (prev_values is None) != (prev_valid is None):
        raise ValueError("provide both previous-slice values and validity, or neither")
    space_flat, value = _flat_value(values, valid)
    if prev_values is None:
        return space_flat
    inter_flat, prev_value = _flat_value(prev_values, prev_valid)
    return space_flat & inter_flat & (value == prev_value)
