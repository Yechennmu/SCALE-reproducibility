"""An optional learned cross-modal detail feature for the A6 predictor."""
from copy import deepcopy
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from codec_a6 import HERE, digest, impl, read
from reference_gate import MODES, profile as base_profile

RESULT = HERE / 'reference-detail'
QUANT = 2
CHANNELS = 32


class DetailGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.reference = nn.Sequential(nn.Conv2d(15, CHANNELS, 1), nn.SiLU(),
                                       nn.Conv2d(CHANNELS, CHANNELS, 1), nn.SiLU(),
                                       nn.Conv2d(CHANNELS, 4, 1))
        nn.init.zeros_(self.reference[-1].weight)
        nn.init.zeros_(self.reference[-1].bias)

    def forward(self, planes, mean, refs, level, stage, slot):
        target = planes[:, 2:3].float() / 128.
        mean = mean[:, None] / 128.
        ref = refs.float() / 128.
        jointly_known = ((ref != 0) & (target != 0)).float()
        channels = (jointly_known, jointly_known * target, jointly_known * ref,
                    jointly_known * target * ref, jointly_known * ref.square(), jointly_known * target.square())
        moments = F.avg_pool2d(torch.cat(channels, dim=1), 5, stride=1, padding=2).chunk(6, dim=1)
        density = moments[0]
        average_target, average_ref, product, square_ref, square_target = (
            moment / density.clamp_min(.04) for moment in moments[1:])
        var_ref = (square_ref - average_ref.square()).clamp_min(0.)
        var_target = (square_target - average_target.square()).clamp_min(0.)
        covariance = product - average_target * average_ref
        local_slope = (covariance / (var_ref + .03125)).clamp(-4., 4.)
        correlation = covariance / ((var_ref + .03125) * (var_target + .03125)).sqrt()
        weight = (target != 0).float()
        near = F.avg_pool2d(torch.cat((weight * ref, weight), 1), 3, stride=1, padding=1)
        near_ref = near[:, :-1] / near[:, -1:].clamp_min(1. / 9.)
        causal_detail = (ref - near_ref).clamp(-8., 8.)
        paired_detail = (ref - average_ref).clamp(-8., 8.)
        affine = (average_target + local_slope * paired_detail - mean).clamp(-8., 8.)
        batch, count, height, width = ref.shape
        present = (ref != 0) & (density >= .08)
        context = torch.ones_like(ref)
        ref_index = torch.arange(count, dtype=ref.dtype, device=ref.device)[None, :, None, None]
        features = torch.stack((context * (slot / 3.), context * (level / 3.), context * stage,
                                context * (ref_index / 3.), mean.expand_as(ref) / 4., ref / 4., density,
                                var_ref.clamp_max(8.), var_target.clamp_max(8.), local_slope, correlation,
                                causal_detail, paired_detail, affine, present.float()), dim=2)
        output = self.reference(features.reshape(batch * count, 15, height, width))
        direct, contrast, blend, confidence = output.reshape(batch, count, 4, height, width).unbind(2)
        gain = confidence.sigmoid() * present
        proposal = 2. * direct.tanh() + 2. * contrast.tanh() * causal_detail + blend.tanh() * affine
        return 128. * (gain * proposal).sum(1) / gain.sum(1).clamp_min(1.)


@lru_cache(maxsize=None)
def profile(dataset, active=False, shared=True):
    preset = base_profile(dataset, shared=shared)
    if not active:
        return preset
    preset = deepcopy(preset)
    path = RESULT / f'{dataset}.pt'
    meta = read(path.with_suffix('.json'))
    if digest(path) != meta['sha256'] or meta['base_sha256'] != preset['assets']['calibrator']['sha256']:
        raise ValueError(f'Checkpoint identity differs for {dataset}')
    preset['assets']['detail_gate'] = dict(path=str(path), sha256=meta['sha256'], bytes=path.stat().st_size)
    preset['config']['reference_detail'] = True
    return preset


@lru_cache(maxsize=4)
def model(path, device):
    net = DetailGate()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net.eval().to(device)


class DetailCalibrator(nn.Module):
    def __init__(self, base, net, references, slot):
        super().__init__()
        self.base = base
        self.net = net
        self.references = references
        self.slot = slot

    def forward(self, planes, level, stage):
        mean, scale = self.base(planes, level, stage)
        step = 1 << level
        refs = torch.stack([r[self.plane, ::step, ::step] for r in self.references])[None]
        detail = self.net(planes, mean, refs, level, stage, self.slot)
        coords = torch.as_tensor(self.positions.copy(), device=planes.device).T
        self.values = detail[0, coords[0], coords[1]]
        return mean, scale


class Predictor(impl.Predictor):
    def __init__(self, cfg, mode, device, ref_volumes, support, preset=None):
        super().__init__(cfg, mode, device, ref_volumes, support, preset)
        if cfg.get('reference_detail'):
            modes = list(MODES[cfg['dataset']])
            slot = modes.index(mode)
            if not slot or list(ref_volumes) != modes[:slot] or any(
                    r.shape != support.shape or r.dtype.str != '<i2' for r in ref_volumes.values()):
                raise ValueError(f'Expected aligned earlier sequences for {mode}')
            self.refs = tuple(ref_volumes.values())
            refs = tuple(torch.as_tensor(r.copy() if not r.flags.writeable else r, device=device) for r in self.refs)
            path = preset['assets']['detail_gate']['path']
            self.calibrator.calibrator = DetailCalibrator(self.calibrator.calibrator, model(path, device), refs, slot)


def frame_inputs(net, volume, z, level, stage, pos, zero, finished, guard):
    if not net.cfg.get('reference_detail'):
        return impl.frame_inputs(net, volume, z, level, stage, pos, zero, finished, guard)
    cal = net.calibrator.calibrator
    cal.plane, cal.positions = z, pos
    reader = impl.Reader(guard) if guard is not None else None
    native_guard = None if reader is None else reader.packet()
    inputs = list(impl.frame_inputs(net, volume, z, level, stage, pos, zero, finished, native_guard))
    values = cal.values.cpu().numpy().astype('f8') / QUANT
    detail, hints = impl.vc.block_round(values, .004, None if reader is None else reader.packet())
    if reader is not None and reader.at != len(reader.b):
        raise ValueError('Unconsumed reference detail rounding information')
    inputs[2] = np.column_stack((inputs[2], detail * QUANT))
    inputs[-1] = impl.PACK(inputs[-1]) + impl.PACK(hints)
    return tuple(inputs)


@lru_cache(maxsize=1)
def codec():
    spec = spec_from_file_location('ablation_codec_reference_detail', Path(impl.__file__))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.Predictor = Predictor
    module.frame_inputs = frame_inputs
    return module


def encode(source, net, mode):
    """Use the A6 container and coding functions with one extra fit coefficient per group."""
    if not net.cfg.get('reference_detail'):
        stream, ledger, _, _ = impl.encode(source, net, mode)
        return stream, ledger
    start = perf_counter()
    coarse, entries, _ = codec().extract(source, net)
    width = 102
    if entries:
        coefficients = impl.vc.fit(entries, net.settings)
        if coefficients.shape[1] != width:
            raise ValueError('Reference feature width differs')
    else:
        shape = (18 * 2 * (len(net.settings['edges']) + 1), width)
        coefficients = np.zeros(shape, '<i2')
    header = dict(config=net.cfg, mode=mode, shape=list(source.shape), dtype=source.dtype.str,
                  assets=net.identity, refs=[impl.sha_bytes(ref) for ref in net.refs], width=width)
    packets = [impl.PACK(json.dumps(header, separators=(',', ':'), sort_keys=True).encode()),
               impl.PACK(coefficients.tobytes()), *map(impl.PACK, coarse)]
    entropy_bytes = 0
    with impl.entropy_state(net.cfg, net.settings) as state:
        for p, x, _, detail, symbols, k, phase, hints, *_ in entries:
            ids = impl.vc.groups(p, phase, detail, net.settings)
            payload, _, _ = impl.encode_frame(state, p, x.astype('i4', copy=False), ids,
                                              coefficients, symbols + p, k, detail)
            entropy_bytes += len(payload)
            packets.extend((impl.PACK(hints), impl.PACK(payload)))
    extra = impl.domain_codec.float_extra(source, impl.domain.proxy(source))
    outer = impl.vc.imagecodecs.brotli_encode(b''.join(packets), level=11)
    stream = impl.MAGIC + impl.PACK(b'') + impl.PACK(extra) + outer
    return stream, dict(mask_bytes=0, float_bytes=len(extra), entropy_bytes=entropy_bytes,
                        physical_bytes=len(stream), codec_seconds=perf_counter()-start)
