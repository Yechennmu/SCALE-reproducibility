"""Fixed-point cross-modality correction for A6's final prediction residual."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import zstandard as zstd

from codec_a6 import HERE, digest, impl
from reference_gate import MODES, profile as a6_profile

RESULT = HERE / 'reference-residual'
SHAPE = (3, 4, 2, 2, 3, 3)
STEP = 512
FLAG = 'reference_residual'


def load_weights(dataset):
    path = RESULT / f'{dataset}.weights.zst'
    raw = zstd.ZstdDecompressor().decompress(path.read_bytes(), max_output_size=2*np.prod(SHAPE))
    return np.frombuffer(raw, '<i2').reshape(SHAPE), path


def features(references):
    detail = np.stack(references, axis=1).astype('i4')
    tight = detail.clip(-12, 12)
    medium = detail.clip(-48, 48)
    wide = detail.clip(-192, 192)
    return np.stack((tight, medium-tight, wide-medium), axis=-1)


def correction(weights, slot, level, stage, k, refs):
    if not refs:
        return np.zeros(len(k), 'i4')
    coeff = weights[slot-1, level, int(stage == 'B'), (k >= 4).astype('i4'), :slot]
    value = (features(refs)*coeff).sum((1, 2), dtype='i8')
    return ((value+STEP//2)//STEP).clip(-96, 96).astype('i4')


def coordinates(support, levels):
    return {(level, stage): pos for level, _, stage, pos in
            impl.vc.flat._layout(tuple(support.shape[1:]), levels)[1]}


def current_pos(layout, support, z, level, stage):
    pos = layout[level, stage]
    return pos[support[z, ::1 << level, ::1 << level][tuple(pos.T)]]


def location(z, level, pos):
    return z, pos[:, 0] << level, pos[:, 1] << level


def unpack_member(data):
    if not data.startswith(impl.MAGIC):
        raise ValueError('Unexpected A6 volume signature')
    outer = impl.Reader(data[len(impl.MAGIC):])
    mask, extra = outer.packet(), outer.packet()
    reader = impl.Reader(impl.unwrap_brotli(outer.b[outer.at:]))
    return mask, extra, reader


class ResidualCodec:
    """Capture a member's uncoupled residual and optionally transcode with correction."""
    def __init__(self, dataset, device):
        self.dataset = dataset
        self.device = device
        self.weights, self.asset = load_weights(dataset)
        self.asset_sha = digest(self.asset)
        self.base = a6_profile(dataset)
        self.corrected = deepcopy(self.base)
        self.corrected['config'][FLAG] = True
        self.corrected['assets'][FLAG] = dict(path=str(self.asset))
        spec = spec_from_file_location('ablation_codec_cross_residual', Path(impl.__file__))
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        module.Predictor = self.predictor
        module.frame_inputs = self.frame_inputs
        module.decode_frame = self.decode_frame
        self.decode = module.decode

    def predictor(self, cfg, mode, device, ref_volumes, support, preset=None):
        net = impl.Predictor(cfg, mode, device, {}, support, preset)
        if cfg.get(FLAG):
            net.refs = tuple(ref_volumes.values())
        return net

    def frame_inputs(self, net, volume, z, level, stage, pos, zero, finished, guard):
        inputs = impl.frame_inputs(net, volume, z, level, stage, pos, zero, finished, guard)
        self.at = location(z, level, pos)
        self.correction = correction(self.weights, self.slot, level, stage, inputs[6],
                                     [r[self.at] for r in self.references.values()])
        self.guard = inputs[-1]
        return inputs

    def decode_frame(self, entropy, payload, p, x, idx, coef, neighbors, k, detail):
        if self.active:
            group, dot, static = impl.raster_components(p, x, idx, coef)
            dot += self.correction.astype('i8')*128
            static = np.clip(p+((dot+64)//128), -32768, 32767).astype('i4')
            residual = entropy.frame(np.empty(len(p), 'i4'), static, k, detail, payload)
            residual = (residual+static).astype('<i2').astype('i4')-static
            y = np.empty(len(p), 'i4')
            impl.lib.recover(residual.ctypes.data, p.ctypes.data, static.ctypes.data, dot.ctypes.data,
                             coef.ctypes.data, group.ctypes.data, neighbors.ctypes.data,
                             len(p), coef.shape[1], neighbors.shape[1], y.ctypes.data)
        else:
            y = impl.decode_frame(entropy, payload, p, x, idx, coef, neighbors, k, detail)
        if not self.capture and self.output is None:
            return y
        raster = np.where(neighbors >= 0, y[neighbors]-p[:, None], 0)
        expanded = np.column_stack((x, raster))
        estimate = impl.corrected(p, expanded, idx, coef)
        self.residual[self.at] = (y-estimate).astype('<i2')
        if self.output is not None:
            _, dot, _ = impl.raster_components(p, x, idx, coef)
            static = np.clip(p+((dot+128*self.correction.astype('i8')+64)//128), -32768, 32767).astype('i4')
            acc = (expanded*coef[idx]).sum(1, dtype='i8')
            estimate = (p+((acc+64)//128)+self.correction).clip(-32768, 32767)
            mapped = (y-estimate+static).astype('<i2').astype('i4')
            payload = self.output.frame(mapped-static, static, k, detail)
            self.packets.extend((impl.PACK(self.guard), impl.PACK(payload)))
        return y

    def member(self, data, mode, support, refs, *, transcode=False):
        mask, extra, reader = unpack_member(data)
        header = json.loads(bytes(reader.packet()))
        self.active = header['config'].get(FLAG, False)
        self.slot = list(MODES[self.dataset]).index(mode)
        if (self.active or transcode) and list(refs) != list(MODES[self.dataset][:self.slot]):
            raise ValueError(f'Unexpected reference sequence order for {mode}')
        if transcode and (self.active or not refs or mask or support is None):
            raise ValueError('Transcoding requires an A6 member with shared support and decoded references')
        self.references = refs if transcode or self.active else {}
        self.capture = support is not None and self.slot+1 < len(MODES[self.dataset])
        self.residual = np.zeros(support.shape if support is not None else header['shape'], '<i2')
        self.output = None
        preset = self.corrected if self.active else self.base if support is not None else a6_profile(self.dataset, shared=False)
        built = data
        if transcode:
            header['config'] = self.corrected['config']
            header['assets'][FLAG] = self.asset_sha
            header['refs'] = [impl.sha_bytes(ref) for ref in refs.values()]
            self.packets = [impl.PACK(json.dumps(header, separators=(',', ':'), sort_keys=True).encode()),
                            impl.PACK(reader.packet())]
            self.packets.extend(impl.PACK(reader.packet()) for _ in range(header['shape'][0]))
            try:
                with impl.entropy_state(preset['config'], preset['settings']) as self.output:
                    restored, _ = self.decode(data, self.device, {}, support, {self.dataset: preset},
                                              (self.dataset, mode))
            finally:
                self.output = None
            payload = impl.vc.imagecodecs.brotli_encode(b''.join(self.packets), level=11)
            built = impl.MAGIC + impl.PACK(mask) + impl.PACK(extra) + payload
        else:
            restored, _ = self.decode(data, self.device, self.references, support, {self.dataset: preset},
                                      (self.dataset, mode))
        return built, restored, self.residual
