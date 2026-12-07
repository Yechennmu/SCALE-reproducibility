"""Masked-convolution MRI Route A+B mean predictors."""

from __future__ import annotations

import torch
from torch import nn


class MriABModel(nn.Module):
    """Four-layer masked convolutional predictor with fixed external sigma."""

    def __init__(self, variant: str, hidden: int = 32, value_scale: float = 4096.0):
        super().__init__()
        if variant not in ("m1ab", "m2ab", "m3ab"):
            raise ValueError("variant must be m1ab, m2ab, or m3ab")
        self.variant = variant
        self.hidden = int(hidden)
        self.value_scale = float(value_scale)
        input_channels = {"m1ab": 3, "m2ab": 3, "m3ab": 4}[variant]
        self.input_channels = input_channels
        layers: list[nn.Module] = [nn.Conv2d(input_channels, hidden, 3, padding=1), nn.SiLU()]
        for _ in range(3):
            layers.extend((nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU()))
        self.backbone = nn.ModuleList(layers)
        self.mean_head = nn.Conv2d(hidden, 1, 1)
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        if variant in ("m2ab", "m3ab"):
            self.gate_cross_head = nn.Conv2d(hidden, 1, 1)
            nn.init.zeros_(self.gate_cross_head.weight)
            nn.init.zeros_(self.gate_cross_head.bias)
        if variant == "m3ab":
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
        masked[:, :1] = masked[:, :1] * mask
        return masked

    def forward(self, feature_map: torch.Tensor, mask: torch.Tensor):
        masked = self._masked_input(feature_map, mask)
        h = masked
        phase_mask = mask[None, None] if mask.ndim == 2 else mask
        phase_mask = phase_mask.to(device=feature_map.device, dtype=feature_map.dtype)
        for index, layer in enumerate(self.backbone):
            if index and isinstance(layer, nn.Conv2d):
                h = h * phase_mask
            h = layer(h)
        mean_map = torch.tanh(self.mean_head(h)) * self.value_scale
        outputs = [mean_map]
        if self.variant in ("m2ab", "m3ab"):
            gate_cross = 1.0 + 0.5 * torch.tanh(self.gate_cross_head(h))
            mean_map = mean_map * gate_cross
            outputs[0] = mean_map
            outputs.append(gate_cross)
        if self.variant == "m3ab":
            gate_inter = 1.0 + 0.5 * torch.tanh(self.gate_inter_head(h))
            outputs[0] = outputs[0] * gate_inter
            outputs.append(gate_inter)
        return tuple(outputs)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = ["MriABModel", "parameter_count"]
