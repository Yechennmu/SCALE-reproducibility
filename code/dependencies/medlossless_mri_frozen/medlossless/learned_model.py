"""Small shared C0/C1 causal probability model."""

from __future__ import annotations

import torch
from torch import nn


class CausalProbabilityModel(nn.Module):
    """Predict continuous residual mean and scale from integer causal features."""

    def __init__(self, variant: str, hidden: int = 64, value_scale: float = 4096.0):
        super().__init__()
        if variant not in ("c0", "c1", "c0r", "c1r"):
            raise ValueError("variant must be c0, c1, c0r, or c1r")
        self.variant = variant
        self.hidden = int(hidden)
        self.value_scale = float(value_scale)
        input_dim = 1 + 4 + 4 + 1
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden, 1)
        self.scale_head = nn.Linear(hidden, 1)
        if variant.endswith("r"):
            nn.init.zeros_(self.mean_head.weight)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.zeros_(self.scale_head.weight)
            nn.init.zeros_(self.scale_head.bias)
        else:
            nn.init.constant_(self.scale_head.bias, 5.0)

    def forward(self, features):
        hidden = self.backbone(features)
        mean = torch.tanh(self.mean_head(hidden)).squeeze(-1) * self.value_scale
        if self.variant.endswith("r"):
            return mean, torch.clamp(self.scale_head(hidden).squeeze(-1), -4.0, 4.0)
        scale = 0.5 + 1023.5 * torch.sigmoid(self.scale_head(hidden).squeeze(-1))
        return mean, scale

    @property
    def input_dim(self):
        return self.backbone[0].in_features


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())
