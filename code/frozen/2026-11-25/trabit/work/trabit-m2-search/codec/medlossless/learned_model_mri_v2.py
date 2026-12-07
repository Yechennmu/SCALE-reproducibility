"""Cross-sequence attention MRI v2 mean predictors."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CrossSequenceAttention(nn.Module):
    """Efficient attention from FLAIR features to aggregated T1/T2 features."""

    def __init__(self, channels, key_channels=16, head_count=2, value_channels=32):
        super().__init__()
        self.ref_proj = nn.Conv2d(channels, channels, 1)
        self.keys = nn.Conv2d(channels, key_channels, 1)
        self.values = nn.Conv2d(channels, value_channels, 1)
        self.queries = nn.Conv2d(channels, key_channels, 1)
        self.reprojection = nn.Conv2d(value_channels, channels, 1)
        nn.init.zeros_(self.reprojection.weight)
        nn.init.zeros_(self.reprojection.bias)
        self.head_count = int(head_count)
        self.key_channels = int(key_channels)
        self.value_channels = int(value_channels)
        if key_channels % head_count or value_channels % head_count:
            raise ValueError("attention channels must divide evenly across heads")

    def reference_context(self, t1_feat, t2_feat):
        ref_feat = self.ref_proj((t1_feat + t2_feat) * 0.5)
        batch, _, height, width = ref_feat.shape
        keys = self.keys(ref_feat).reshape(batch, self.key_channels, height * width)
        values = self.values(ref_feat).reshape(batch, self.value_channels, height * width)
        contexts = []
        hkc = self.key_channels // self.head_count
        hvc = self.value_channels // self.head_count
        for index in range(self.head_count):
            key = F.softmax(keys[:, index * hkc:(index + 1) * hkc], dim=2)
            value = values[:, index * hvc:(index + 1) * hvc]
            contexts.append(key @ value.transpose(1, 2))
        return contexts

    def forward(self, flair_feat, t1_feat=None, t2_feat=None, *, context=None):
        if context is None:
            context = self.reference_context(t1_feat, t2_feat)
        batch, _, height, width = flair_feat.shape
        queries = self.queries(flair_feat).reshape(batch, self.key_channels, height * width)
        attended = []
        hkc = self.key_channels // self.head_count
        hvc = self.value_channels // self.head_count
        for index, matrix in enumerate(context):
            query = F.softmax(queries[:, index * hkc:(index + 1) * hkc], dim=1)
            attended.append((matrix.transpose(1, 2) @ query).reshape(batch, hvc, height, width))
        return flair_feat + self.reprojection(torch.cat(attended, dim=1))


class MriV2Model(nn.Module):
    """Masked FLAIR encoder with cross-sequence attention and mean-only output."""

    def __init__(self, variant: str, hidden: int = 32, value_scale: float = 4096.0):
        super().__init__()
        if variant not in ("m1v2", "m2v2", "m3v2"):
            raise ValueError("variant must be m1v2, m2v2, or m3v2")
        self.variant = variant
        self.hidden = int(hidden)
        self.value_scale = float(value_scale)
        input_channels = {"m1v2": 3, "m2v2": 3, "m3v2": 4}[variant]
        self.input_channels = input_channels
        layers: list[nn.Module] = [nn.Conv2d(input_channels, hidden, 3, padding=1), nn.SiLU()]
        for _ in range(3):
            layers.extend((nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU()))
        self.flair_encoder = nn.ModuleList(layers)
        self.t1_encoder = nn.Sequential(nn.Conv2d(1, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU())
        self.t2_encoder = nn.Sequential(nn.Conv2d(1, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU())
        self.cross_attn = CrossSequenceAttention(hidden)
        self.mean_head = nn.Conv2d(hidden, 1, 1)
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        if variant in ("m2v2", "m3v2"):
            self.gate_cross_head = nn.Conv2d(hidden, 1, 1)
            nn.init.zeros_(self.gate_cross_head.weight)
            nn.init.zeros_(self.gate_cross_head.bias)
        if variant == "m3v2":
            self.prev_encoder = nn.Sequential(nn.Conv2d(1, hidden, 3, padding=1), nn.SiLU())
            self.gate_inter_head = nn.Conv2d(hidden, 1, 1)
            nn.init.zeros_(self.gate_inter_head.weight)
            nn.init.zeros_(self.gate_inter_head.bias)

    def forward(self, feature_map: torch.Tensor, mask: torch.Tensor):
        if mask.ndim == 2:
            phase_mask = mask[None, None]
        else:
            phase_mask = mask
        phase_mask = phase_mask.to(device=feature_map.device, dtype=feature_map.dtype)
        flair_input = feature_map.clone()
        flair_input[:, :1] = flair_input[:, :1] * phase_mask
        h = flair_input
        for index, layer in enumerate(self.flair_encoder):
            if index and isinstance(layer, nn.Conv2d):
                h = h * phase_mask
            h = layer(h)
        if hasattr(self, 'trabit_zero_reference_cache') and not self.training:
            key = feature_map.shape, feature_map.device, feature_map.dtype, torch.get_num_threads()
            context = self.trabit_zero_reference_cache.get(key)
            if context is None:
                t1_feat = self.t1_encoder(feature_map[:, 1:2])
                t2_feat = self.t2_encoder(feature_map[:, 2:3])
                context = self.cross_attn.reference_context(t1_feat, t2_feat)
                self.trabit_zero_reference_cache[key] = context
            h = self.cross_attn(h, context=context)
        else:
            t1_feat = self.t1_encoder(feature_map[:, 1:2])
            t2_feat = self.t2_encoder(feature_map[:, 2:3])
            h = self.cross_attn(h, t1_feat, t2_feat)
        mean_map = torch.tanh(self.mean_head(h)) * self.value_scale
        outputs = [mean_map]
        if self.variant in ("m2v2", "m3v2"):
            gate_cross = 1.0 + 0.5 * torch.tanh(self.gate_cross_head(h))
            mean_map = mean_map * gate_cross
            outputs[0] = mean_map
            outputs.append(gate_cross)
        if self.variant == "m3v2":
            gate_inter = 1.0 + 0.5 * torch.tanh(self.gate_inter_head(self.prev_encoder(feature_map[:, 3:4])))
            outputs[0] = outputs[0] * gate_inter
            outputs.append(gate_inter)
        return tuple(outputs)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = ["CrossSequenceAttention", "MriV2Model", "parameter_count"]
