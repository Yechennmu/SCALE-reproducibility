"""Residual coders driven by causal scales or matched Rice indexes."""

from functools import lru_cache
import numpy as np

from medlossless.flatfinal_rans import residual_rans
from medlossless.rice_codec import rice_decode, rice_encode


FACTORS = (0.50, 0.70, 0.90, 1.10, 1.40, 1.75, 2.20, 2.80)
RICE = ('rice',)
METHODS = (RICE, *((beta, factor) for beta in (0.7, 1.0) for factor in FACTORS))


@lru_cache(maxsize=16)
def rans_parameters(beta, factor):
    coder = residual_rans(beta)
    mapping = np.minimum(np.searchsorted(coder.scale_table, np.exp2(np.arange(11))*factor),
                         len(coder.scale_table)-1)
    return coder, mapping


def encode_residual(symbols, indexes, method):
    if method == RICE:
        return rice_encode(symbols, indexes)
    coder, row = rans_parameters(*method)
    return coder.encode(symbols, row[indexes])


def decode_residual(payload, indexes, method):
    if method == RICE:
        return rice_decode(payload, indexes, len(indexes))
    coder, row = rans_parameters(*method)
    if len(payload) < 8 or len(payload) % 4:
        raise ValueError('invalid rANS residual length')
    return coder.decode(bytes(payload), row[indexes])


def check_residual(table, levels):
    if table is None:
        return ((RICE, RICE),)*levels
    if len(table) != levels or any(len(pair) != 2 for pair in table):
        raise ValueError('invalid TRABIT residual table')
    options = tuple(tuple(tuple(item) for item in pair) for pair in table)
    if any(item not in METHODS for pair in options for item in pair):
        raise ValueError('unsupported TRABIT residual coder')
    return options
