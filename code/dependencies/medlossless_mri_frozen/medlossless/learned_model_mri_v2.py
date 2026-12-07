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
        batch = ref_feat.shape[0]
        keys = self.keys(ref_feat).reshape(batch, self.key_channels, -1)
        values = self.values(ref_feat).reshape(batch, self.value_channels, -1)
        key_width = self.key_channels // self.head_count
        value_width = self.value_channels // self.head_count
        contexts = []
        for index in range(self.head_count):
            key = F.softmax(keys[:, index * key_width:(index + 1) * key_width], dim=2)
            value = values[:, index * value_width:(index + 1) * value_width]
            contexts.append(key @ value.transpose(1, 2))
        return contexts

    def attend(self, flair_feat, contexts):
        batch, _, height, width = flair_feat.shape
        queries = self.queries(flair_feat).reshape(batch, self.key_channels, height * width)
        key_width = self.key_channels // self.head_count
        value_width = self.value_channels // self.head_count
        attended = []
        for index, context in enumerate(contexts):
            query = F.softmax(queries[:, index * key_width:(index + 1) * key_width], dim=1)
            attended.append((context.transpose(1, 2) @ query).reshape(batch, value_width, height, width))
        return flair_feat + self.reprojection(torch.cat(attended, dim=1))

    def forward(self, flair_feat, t1_feat, t2_feat):
        return self.attend(flair_feat, self.reference_context(t1_feat, t2_feat))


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

    def encode_target(self, feature_map, phase_mask):
        flair_input = feature_map.clone()
        flair_input[:, :1] = flair_input[:, :1] * phase_mask
        h = flair_input
        for index, layer in enumerate(self.flair_encoder):
            if index and isinstance(layer, nn.Conv2d):
                h = h * phase_mask
            h = layer(h)
        return h

    def predict_mean(self, features):
        mean_map = torch.tanh(self.mean_head(features)) * self.value_scale
        outputs = [mean_map]
        if self.variant in ("m2v2", "m3v2"):
            gate_cross = 1.0 + 0.5 * torch.tanh(self.gate_cross_head(features))
            outputs = [mean_map * gate_cross, gate_cross]
        return outputs

    def forward(self, feature_map: torch.Tensor, mask: torch.Tensor):
        phase_mask = mask[None, None] if mask.ndim == 2 else mask
        phase_mask = phase_mask.to(device=feature_map.device, dtype=feature_map.dtype)
        h = self.encode_target(feature_map, phase_mask)
        t1_feat = self.t1_encoder(feature_map[:, 1:2])
        t2_feat = self.t2_encoder(feature_map[:, 2:3])
        h = self.cross_attn(h, t1_feat, t2_feat)
        outputs = self.predict_mean(h)
        if self.variant == "m3v2":
            gate_inter = 1.0 + 0.5 * torch.tanh(self.gate_inter_head(self.prev_encoder(feature_map[:, 3:4])))
            outputs[0] = outputs[0] * gate_inter
            outputs.append(gate_inter)
        return tuple(outputs)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = ["CrossSequenceAttention", "MriV2Model", "parameter_count"]
