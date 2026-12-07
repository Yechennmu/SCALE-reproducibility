"""Training rate with exact rANS symbol prices and straight-through gradients."""

import torch
from torch import nn


class QuantizedRansRate(nn.Module):
    """Cost the frozen CDF bins and CompressAI bypass digits, excluding framing."""

    def __init__(self, coder):
        super().__init__()
        self.register_buffer("scales", torch.from_numpy(coder.scale_table.copy()))
        self.register_buffer("cdf", coder.model.quantized_cdf.detach().clone())
        self.register_buffer("escape_bins", coder.model.cdf_length.detach().clone() - 2)
        self.register_buffer("offsets", coder.model.offset.detach().clone())

    def indexes(self, scale):
        """Use the same ceiling lookup and upper saturation as GaussianRans."""
        return torch.searchsorted(self.scales, scale.detach().float().contiguous()).clamp_max(
            self.scales.numel() - 1
        )

    def symbol_bits(self, symbols, indexes):
        """Return the table surprisal plus the exact number of bypass bits."""
        raw_bin = symbols - self.offsets[indexes]
        escape_bin = self.escape_bins[indexes]
        escaped = (raw_bin < 0) | (raw_bin >= escape_bin)
        bins = torch.where(escaped, escape_bin, raw_bin).long()
        frequencies = self.cdf[indexes, bins + 1] - self.cdf[indexes, bins]
        raw = torch.where(raw_bin < 0, -2 * raw_bin - 1, 2 * (raw_bin - escape_bin))
        raw = torch.where(escaped, raw, 0)
        digits = escaped.to(torch.int32)
        for shift in range(0, 32, 4):
            digits += ((raw >> shift) != 0).to(torch.int32)
        return 16 - frequencies.float().log2() + 4 * digits

    def forward(self, residual, mean, scale):
        """Keep exact forward prices; use neighboring CDF prices for gradients."""
        if residual.dtype not in (torch.int32, torch.int64):
            raise TypeError("rANS training residuals must be integer tensors")
        needs_gradient = torch.is_grad_enabled() and (mean.requires_grad or scale.requires_grad)
        with torch.no_grad():
            symbols = residual - torch.floor(mean.double() + 0.5).to(residual.dtype)
            indexes = self.indexes(scale)
            bits = self.symbol_bits(symbols, indexes)
            if not needs_gradient:
                return bits
            lower = (indexes - 1).clamp_min(0)
            upper = (indexes + 1).clamp_max(self.scales.numel() - 1)
            mean_slope = (self.symbol_bits(symbols - 1, indexes) - self.symbol_bits(symbols + 1, indexes)) / 2
            log_scale_slope = (self.symbol_bits(symbols, upper) - self.symbol_bits(symbols, lower)) / (
                self.scales[upper].log() - self.scales[lower].log()
            )
        log_scale = scale.log()
        return bits + (mean - mean.detach()) * mean_slope + (log_scale - log_scale.detach()) * log_scale_slope
