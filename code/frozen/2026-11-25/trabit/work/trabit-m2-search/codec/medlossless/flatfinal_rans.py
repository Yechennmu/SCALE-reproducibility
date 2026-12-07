"""Matched Laplace and generalized Gaussian rANS tables for Flat-Final."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from compressai.entropy_models.entropy_models import pmf_to_quantized_cdf
from scipy.special import gamma, gammaincc

from .laplace_rans import LaplaceRans, _LaplaceTable


def build_residual_arrays(beta):
    """Use sigma as the row scale and the same symbol support for both shapes."""
    if beta not in (0.7, 1.0):
        raise ValueError("expected beta 0.7 or 1.0")
    scales = np.geomspace(0.5, 1024, 64).astype(np.float32)
    radii = np.minimum(512, np.ceil(6 * scales)).astype(np.int32)
    cdf = np.zeros((len(scales), 2 * int(radii.max()) + 3), dtype=np.int32)
    lengths = 2 * radii + 3
    for index, (sigma, radius) in enumerate(zip(scales, radii)):
        alpha = sigma * np.sqrt(gamma(1 / beta) / gamma(3 / beta))
        distance = np.abs(np.arange(-radius, radius + 1, dtype=np.float64))
        inner = 0.5 * gammaincc(1 / beta, (np.abs(distance - 0.5) / alpha) ** beta)
        outer = 0.5 * gammaincc(1 / beta, ((distance + 0.5) / alpha) ** beta)
        mass = inner - outer
        mass[radius] = 1 - 2 * outer[radius]
        probabilities = torch.from_numpy(np.append(mass, 2 * outer[-1]).astype(np.float32))
        cdf[index, :lengths[index]] = pmf_to_quantized_cdf(probabilities, precision=16).numpy()
    return scales, cdf, lengths, -radii


@lru_cache(maxsize=2)
def residual_rans(beta):
    if beta == 0.7:
        with np.load(Path(__file__).with_name("flatfinal_ggd_cdf.npz"), allow_pickle=False) as snapshot:
            scales, cdf, lengths, offsets = (snapshot[name] for name in ("scales", "cdf", "lengths", "offsets"))
    else:
        scales, cdf, lengths, offsets = build_residual_arrays(beta)
    table = _LaplaceTable(scales, torch.from_numpy(cdf), torch.from_numpy(lengths), torch.from_numpy(offsets))
    return LaplaceRans(scales, table, float(scales[-1]))
