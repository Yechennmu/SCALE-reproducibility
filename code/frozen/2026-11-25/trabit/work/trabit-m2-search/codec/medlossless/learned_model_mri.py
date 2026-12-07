"""MRI-specific M0/M1/M2 causal probability model.

The CT model remains untouched.  All MRI variants expose the same 11 feature
slots so checkpoints and rate measurements are directly comparable.
"""

from __future__ import annotations

import torch
from torch import nn


class MriCausalProbabilityModel(nn.Module):
    def __init__(self, variant: str, hidden: int = 64, value_scale: float = 4096.0):
        super().__init__()
        if variant not in ("m0", "m1", "m2", "m3"):
            raise ValueError("variant must be m0, m1, m2, or m3")
        self.variant = variant
        self.hidden = int(hidden)
        self.value_scale = float(value_scale)
        input_dim = 12 if variant == "m3" else 11
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden, 1)
        self.scale_head = nn.Linear(hidden, 1)
        nn.init.constant_(self.scale_head.bias, 5.0)
        if variant == "m2":
            self.gate_linear = nn.Linear(3, 1)
            nn.init.zeros_(self.gate_linear.weight)
            nn.init.zeros_(self.gate_linear.bias)
        if variant == "m3":
            self.gate_cross_linear = nn.Linear(3, 1)
            self.gate_inter_linear = nn.Linear(2, 1)
            for linear in (self.gate_cross_linear, self.gate_inter_linear):
                nn.init.zeros_(linear.weight)
                nn.init.zeros_(linear.bias)

    @property
    def input_dim(self) -> int:
        return self.backbone[0].in_features

    def gate(self, gate_features: torch.Tensor) -> torch.Tensor:
        if self.variant == "m3":
            return self.gate_cross(gate_features)
        if self.variant != "m2":
            return torch.ones((gate_features.shape[0],), dtype=gate_features.dtype, device=gate_features.device)
        return 1.0 + 0.5 * torch.tanh(self.gate_linear(gate_features).squeeze(-1))

    def gate_cross(self, gate_features: torch.Tensor) -> torch.Tensor:
        if self.variant == "m3":
            return 1.0 + 0.5 * torch.tanh(self.gate_cross_linear(gate_features).squeeze(-1))
        return self.gate(gate_features)

    def gate_inter(self, gate_features: torch.Tensor) -> torch.Tensor:
        if self.variant != "m3":
            return torch.ones((gate_features.shape[0],), dtype=gate_features.dtype, device=gate_features.device)
        return 1.0 + 0.5 * torch.tanh(self.gate_inter_linear(gate_features).squeeze(-1))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(features)
        mean = torch.tanh(self.mean_head(hidden)).squeeze(-1) * self.value_scale
        scale = 0.5 + 1023.5 * torch.sigmoid(self.scale_head(hidden).squeeze(-1))
        return mean, scale


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
