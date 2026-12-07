"""Fixed-table rANS coder with discrete Laplace CDF rows."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from compressai.entropy_models.entropy_models import pmf_to_quantized_cdf

from .entropy import GaussianRans


@dataclass
class _LaplaceTable:
    scale_table: np.ndarray
    _quantized_cdf: torch.Tensor
    _cdf_length: torch.Tensor
    _offset: torch.Tensor

    @property
    def quantized_cdf(self):
        return self._quantized_cdf

    @property
    def cdf_length(self):
        return self._cdf_length

    @property
    def offset(self):
        return self._offset

    def build_indexes(self, scales):
        values = torch.as_tensor(scales, dtype=torch.float32)
        return torch.searchsorted(torch.as_tensor(self.scale_table), values).clamp_max(len(self.scale_table) - 1)


def _laplace_cdf(values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    b = scale / math.sqrt(2.0)
    positive = values >= 0
    return torch.where(
        positive,
        1.0 - 0.5 * torch.exp(-values / b),
        0.5 * torch.exp(values / b),
    )


def _build_arrays(num_scales=96, min_scale=0.11, max_scale=1024.0, precision=16, tail_mass=1e-9):
    scales = np.exp(np.linspace(np.log(min_scale), np.log(max_scale), num_scales)).astype(np.float32)
    scale_tensor = torch.from_numpy(scales)
    b = scale_tensor / math.sqrt(2.0)
    center = torch.ceil(b * math.log(2.0 / tail_mass)).to(torch.int64)
    lengths = 2 * center + 1
    max_length = int(lengths.max())
    positions = torch.arange(max_length, dtype=torch.float32)[None, :]
    distance = torch.abs(positions - center[:, None].float())
    upper = _laplace_cdf(0.5 - distance, b[:, None])
    lower = _laplace_cdf(-0.5 - distance, b[:, None])
    pmf = upper - lower
    tail = 2.0 * _laplace_cdf(-0.5 - center.float(), b)
    cdf_rows = []
    for row, length, tail_value in zip(pmf, lengths.tolist(), tail.tolist()):
        probabilities = torch.cat((row[:length], torch.tensor([tail_value], dtype=row.dtype)))
        cdf_rows.append(pmf_to_quantized_cdf(probabilities, precision=precision).to(torch.int32))
    cdf = torch.zeros((num_scales, max_length + 2), dtype=torch.int32)
    for index, row in enumerate(cdf_rows):
        cdf[index, : len(row)] = row
    cdf_length = lengths.to(torch.int32) + 2
    offsets = -center.to(torch.int32)
    return scales, cdf.numpy(), cdf_length.numpy(), offsets.numpy()


class LaplaceRans(GaussianRans):
    """rANS with a quantized discrete-Laplace CDF table."""

    @classmethod
    def build(cls, *, num_scales=96, min_scale=0.11, max_scale=1024.0, precision=16, tail_mass=1e-9):
        scales, cdf, lengths, offsets = _build_arrays(num_scales, min_scale, max_scale, precision, tail_mass)
        model = _LaplaceTable(scales, torch.from_numpy(cdf), torch.from_numpy(lengths), torch.from_numpy(offsets))
        return cls(scales, model, float(scales[-1]))

    @classmethod
    def frozen_lap(cls):
        with np.load(Path(__file__).with_name("lap_cdf.npz"), allow_pickle=False) as snapshot:
            scales = snapshot["scales"].astype(np.float32, copy=False)
            model = _LaplaceTable(
                scales,
                torch.from_numpy(snapshot["cdf"].astype(np.int32, copy=False)),
                torch.from_numpy(snapshot["lengths"].astype(np.int32, copy=False)),
                torch.from_numpy(snapshot["offsets"].astype(np.int32, copy=False)),
            )
        return cls(scales, model, float(scales[-1]))

    @cached_property
    def fingerprint(self):
        digest = hashlib.sha256(self.scale_table.astype("<f4").tobytes())
        for array in (self.model.quantized_cdf, self.model.cdf_length, self.model.offset):
            digest.update(array.cpu().numpy().astype("<i4").tobytes())
        return digest.hexdigest()


__all__ = ["LaplaceRans"]
