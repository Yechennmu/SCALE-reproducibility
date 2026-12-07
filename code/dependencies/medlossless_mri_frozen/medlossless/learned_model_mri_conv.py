"""Small masked-convolution probability models for the MRI codec.

The model predicts one Gaussian mean and scale for every pixel in a level at
once.  The work channel is masked before each convolution so a target phase
can only depend on pixels that are already available in the polyphase decode
order.  Reference channels are fully known side information and stay visible
at every position.
"""

from __future__ import annotations

import torch
from torch import nn


def causal_mask(shape: tuple[int, int], stage: str) -> torch.Tensor:
    """Return a boolean mask for pixels known before a phase is decoded."""
    if stage not in ("A", "B"):
        raise ValueError("stage must be A or B")
    height, width = map(int, shape)
    if height < 1 or width < 1:
        raise ValueError("shape must be positive")
    rows = torch.arange(height)[:, None]
    cols = torch.arange(width)[None, :]
    even_row = rows.remainder(2).eq(0)
    even_col = cols.remainder(2).eq(0)
    coarse = even_row & even_col
    stage_a_done = (~even_row) & (~even_col)
    return coarse if stage == "A" else coarse | stage_a_done


class MriConvModel(nn.Module):
    """Four-layer 3x3 masked-convolution MRI predictor."""

    def __init__(self, variant: str, hidden: int = 32, value_scale: float = 4096.0):
        super().__init__()
        if variant not in ("m0", "m1", "m2", "m3"):
            raise ValueError("variant must be m0, m1, m2, or m3")
        self.variant = variant
        self.hidden = int(hidden)
        self.value_scale = float(value_scale)
        input_channels = {"m0": 1, "m1": 3, "m2": 3, "m3": 4}[variant]
        self.input_channels = input_channels
        layers: list[nn.Module] = [nn.Conv2d(input_channels, hidden, 3, padding=1), nn.SiLU()]
        for _ in range(3):
            layers.extend((nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU()))
        self.backbone = nn.ModuleList(layers)
        self.mean_head = nn.Conv2d(hidden, 1, 1)
        self.scale_head = nn.Conv2d(hidden, 1, 1)
        nn.init.constant_(self.scale_head.bias, 5.0)
        if variant in ("m2", "m3"):
            self.gate_cross_head = nn.Conv2d(hidden, 1, 1)
            nn.init.zeros_(self.gate_cross_head.weight)
            nn.init.zeros_(self.gate_cross_head.bias)
        if variant == "m3":
            self.gate_inter_head = nn.Conv2d(hidden, 1, 1)
            nn.init.zeros_(self.gate_inter_head.weight)
            nn.init.zeros_(self.gate_inter_head.bias)

    def _masked_input(self, feature_map: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if feature_map.ndim != 4 or feature_map.shape[1] != self.input_channels:
            raise ValueError("feature_map must have shape (B, input_channels, H, W)")
        if mask.ndim == 2:
            mask = mask[None, None]
        if mask.ndim != 4 or mask.shape[1] != 1 or tuple(mask.shape[-2:]) != tuple(feature_map.shape[-2:]):
            raise ValueError("mask must have shape (H, W) or (B, 1, H, W)")
        mask = mask.to(device=feature_map.device, dtype=feature_map.dtype)
        masked = feature_map.clone()
        # Only the work channel needs masking. T1, T2, and prev_flair are
        # fully known side information at decode time.
        masked[:, :1] = masked[:, :1] * mask
        return masked

    def forward(self, feature_map: torch.Tensor, mask: torch.Tensor):
        """Return dense mean, scale, and optional gate maps."""
        masked = self._masked_input(feature_map, mask)
        h = masked
        phase_mask = mask[None, None] if mask.ndim == 2 else mask
        phase_mask = phase_mask.to(device=feature_map.device, dtype=feature_map.dtype)
        for index, layer in enumerate(self.backbone):
            if index and isinstance(layer, nn.Conv2d):
                # Clearing hidden activations before each subsequent
                # convolution prevents an undecoded phase from propagating
                # through the receptive field. Encoding and decoding use the
                # same dense phase context, so positions in one phase share
                # context without creating a sequential dependency.
                h = h * phase_mask
            h = layer(h)
        mean_map = torch.tanh(self.mean_head(h)) * self.value_scale
        scale_map = 0.5 + 1023.5 * torch.sigmoid(self.scale_head(h))
        outputs = [mean_map, scale_map]
        if self.variant in ("m2", "m3"):
            outputs.append(self.gate_cross_head(h))
        if self.variant == "m3":
            outputs.append(self.gate_inter_head(h))
        return tuple(outputs)

    @staticmethod
    def gate_cross(gate_map: torch.Tensor) -> torch.Tensor:
        return 1.0 + 0.5 * torch.tanh(gate_map)

    @staticmethod
    def gate_inter(gate_map: torch.Tensor) -> torch.Tensor:
        return 1.0 + 0.5 * torch.tanh(gate_map)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = ["MriConvModel", "causal_mask", "parameter_count"]
