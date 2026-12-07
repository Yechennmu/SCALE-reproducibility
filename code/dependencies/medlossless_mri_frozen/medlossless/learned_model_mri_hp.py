"""Hyperprior-conditioned MRI mean and scale predictors."""

from __future__ import annotations

import torch
from torch import nn

from .learned_model_mri_v2 import CrossSequenceAttention


class HyperpriorModule(nn.Module):
    def __init__(self, hidden=32, num_refs=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(num_refs, hidden, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden, hidden, 4, stride=2, padding=1), nn.SiLU(),
            nn.ConvTranspose2d(hidden, hidden, 4, stride=2, padding=1), nn.SiLU(),
        )
        self.mu_head = nn.Conv2d(hidden, 1, 1)
        self.log_scale_head = nn.Conv2d(hidden, 1, 1)
        for head in (self.mu_head, self.log_scale_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, refs_stack):
        # The module runs independently at each pyramid level. Its receptive
        # field therefore scales with that level's spatial resolution.
        prior = self.decoder(self.encoder(refs_stack))
        return self.mu_head(prior), self.log_scale_head(prior)


class MriHPModel(nn.Module):
    def __init__(self, variant: str, hidden: int = 32, value_scale: float = 4096.0):
        super().__init__()
        if variant not in ("m1hp", "m2hp", "m3hp"):
            raise ValueError("variant must be m1hp, m2hp, or m3hp")
        self.variant = variant
        self.hidden = int(hidden)
        self.value_scale = float(value_scale)
        input_channels = {"m1hp": 3, "m2hp": 3, "m3hp": 4}[variant]
        layers: list[nn.Module] = [nn.Conv2d(input_channels, hidden, 3, padding=1), nn.SiLU()]
        for _ in range(3):
            layers.extend((nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU()))
        self.flair_encoder = nn.ModuleList(layers)
        self.t1_encoder = nn.Sequential(nn.Conv2d(1, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU())
        self.t2_encoder = nn.Sequential(nn.Conv2d(1, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU())
        self.cross_attn = CrossSequenceAttention(hidden)
        self.hyperprior = HyperpriorModule(hidden, num_refs=3 if variant == "m3hp" else 2)
        self.mean_head = nn.Conv2d(hidden, 1, 1)
        self.log_scale_head = nn.Conv2d(hidden, 1, 1)
        for head in (self.mean_head, self.log_scale_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        if variant in ("m2hp", "m3hp"):
            self.gate_cross_head = nn.Conv2d(hidden, 1, 1)
            nn.init.zeros_(self.gate_cross_head.weight)
            nn.init.zeros_(self.gate_cross_head.bias)

    def forward(self, feature_map: torch.Tensor, mask: torch.Tensor):
        phase_mask = mask[None, None] if mask.ndim == 2 else mask
        phase_mask = phase_mask.to(device=feature_map.device, dtype=feature_map.dtype)
        refs_stack = feature_map[:, 1:4] if self.variant == "m3hp" else feature_map[:, 1:3]
        mu_prior, log_scale_prior = self.hyperprior(refs_stack)
        flair_input = feature_map.clone()
        flair_input[:, :1] = flair_input[:, :1] * phase_mask
        h = flair_input
        for index, layer in enumerate(self.flair_encoder):
            if index and isinstance(layer, nn.Conv2d):
                h = h * phase_mask
            h = layer(h)
        t1_feat = self.t1_encoder(feature_map[:, 1:2])
        t2_feat = self.t2_encoder(feature_map[:, 2:3])
        h = self.cross_attn(h, t1_feat, t2_feat)
        mean_map = mu_prior.squeeze(1) + torch.tanh(self.mean_head(h).squeeze(1)) * self.value_scale
        scale_map = torch.exp(torch.clamp(log_scale_prior.squeeze(1) + self.log_scale_head(h).squeeze(1), -4, 4)) + 0.5
        outputs = [mean_map, scale_map]
        if self.variant in ("m2hp", "m3hp"):
            outputs.append(1.0 + 0.5 * torch.tanh(self.gate_cross_head(h).squeeze(1)))
        return tuple(outputs)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = ["HyperpriorModule", "MriHPModel", "parameter_count"]
