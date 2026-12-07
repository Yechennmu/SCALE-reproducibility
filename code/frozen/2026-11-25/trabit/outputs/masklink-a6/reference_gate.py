"""Optional cross-sequence correction for the frozen A6 calibrator."""
from copy import deepcopy
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from codec_a6 import HERE, digest, impl, presets, read
from evaluate_msd_test266 import DATASET as MSD, MODES as MSD_MODES, model as msd_model

RESULT = HERE / 'reference-gate'
MODES = {**impl.domain.MODES, MSD: MSD_MODES}


class ReferenceGate(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(5 + 8 * count, 24, 1), nn.SiLU(),
                                    nn.Conv2d(24, 24, 1), nn.SiLU(), nn.Conv2d(24, 3, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, current, mean, scale, refs, level, stage, slot):
        current = current[:, None] / 128.
        refs = refs.float() / 128.
        known = (current != 0).float()
        both = known * (refs != 0)
        moments = F.avg_pool2d(torch.cat((both, both * current, both * refs,
                                        both * current * refs, both * refs.square()), dim=1),
                               5, stride=1, padding=2)
        density, cross_target, cross_ref, cross_prod, cross_square = moments.chunk(5, dim=1)
        weight = density.clamp_min(.04)
        local_target = cross_target / weight
        local_ref = cross_ref / weight
        covariance = cross_prod / weight - local_target * local_ref
        variance = (cross_square / weight - local_ref.square()).clamp_min(0.)
        slope = (covariance / (variance + .0625)).clamp(-4., 4.)
        delta = refs - local_ref
        candidate = (local_target + slope * delta - mean[:, None] / 128.).clamp(-8., 8.)
        eligible = (refs != 0) & (density > 0.)
        context = torch.ones_like(current)
        features = torch.cat((mean[:, None] / 512., scale[:, None], context * (level / 3.),
                              context * stage, context * (slot / 3.), refs / 4., density,
                              delta.clamp(-8., 8.), candidate, slope, variance.clamp_max(8.),
                              eligible.float(), known.expand_as(refs) * (refs != 0)), dim=1)
        raw_mean, raw_scale, raw_gate = self.layers(features).unbind(1)
        gate = raw_gate.sigmoid() * eligible.any(1)
        mean = mean + gate * (384. * raw_mean.tanh())
        scale = (scale + gate * (2. * raw_scale.tanh())).clamp(-3., 3.)
        return mean, scale


@lru_cache(maxsize=None)
def profile(dataset, shared=True, gated=False):
    preset = deepcopy(msd_model() if dataset == MSD else presets()[dataset])
    if shared:
        preset['config']['support'] = 'shared'
    if gated:
        path = RESULT / f'{dataset}-gate.pt'
        identity = read(path.with_suffix('.json'))
        if digest(path) != identity['sha256']:
            raise ValueError(f'Reference checkpoint changed for {dataset}')
        preset['config']['reference_gate'] = True
        preset['assets']['reference_gate'] = dict(path=str(path), sha256=identity['sha256'],
                                                   bytes=path.stat().st_size)
    return preset


@lru_cache(maxsize=6)
def gate_model(path, count, device):
    model = ReferenceGate(count)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval().to(device)


class GatedCalibrator(nn.Module):
    def __init__(self, base, gate, references, slot):
        super().__init__()
        self.base = base
        self.gate = gate
        self.references = references
        self.slot = slot

    def forward(self, planes, level, stage):
        mean, scale = self.base(planes, level, stage)
        step = 1 << level
        known = [ref[self.z, ::step, ::step] if ref is not None else torch.zeros_like(planes[0, 2])
                 for ref in self.references]
        return self.gate(planes[:, 2], mean, scale, torch.stack(known)[None], level, stage, self.slot)


class Predictor(impl.Predictor):
    def __init__(self, cfg, mode, device, ref_volumes, support, preset=None):
        super().__init__(cfg, mode, device, ref_volumes, support, preset)
        if cfg.get('reference_gate', False):
            modes = list(MODES[cfg['dataset']])
            slot = modes.index(mode)
            if not slot or list(ref_volumes) != modes[:slot]:
                raise ValueError(f'Expected prior decoded sequences for {mode}')
            self.refs = tuple(ref_volumes.values())
            if any(ref.shape != support.shape or ref.dtype.str != '<i2' for ref in self.refs):
                raise ValueError('Reference and target grids differ')
            refs = [torch.from_numpy(np.ascontiguousarray(ref)).to(device) for ref in self.refs]
            refs += [None] * (len(modes) - slot)
            gate = gate_model(preset['assets']['reference_gate']['path'], len(modes), device)
            self.calibrator.calibrator = GatedCalibrator(self.calibrator.calibrator, gate, refs, slot)

    def calibrate(self, volume, z, pos, level, stage, active, guard):
        if self.cfg.get('reference_gate', False):
            self.calibrator.calibrator.z = z
        return super().calibrate(volume, z, pos, level, stage, active, guard)


def active_profile(dataset, shared, request_gate, references):
    return profile(dataset, shared, request_gate and bool(references))


@lru_cache(maxsize=1)
def decoder():
    # Bind the experimental predictor to a private instance of the frozen codec module.
    spec = spec_from_file_location('ablation_codec_reference_gate', Path(impl.__file__))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.Predictor = Predictor
    return module.decode
