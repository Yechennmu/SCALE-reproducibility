"""Frozen modality order and residual checkpoints for the final evaluation."""
from contextlib import ExitStack
from importlib.util import module_from_spec, spec_from_file_location
import json

import numpy as np
import zstandard as zstd

from codec_a6 import HERE, digest, impl, read
from reference_gate import MODES as ORIGINAL_MODES, MSD, profile
from reference_residual import FLAG, RESULT as PRIOR, SHAPE, correction, coordinates, current_pos, location

ORDER = {MSD: ('t1', 't1ce', 't2', 'flair'), 'brats': ('t1', 't1ce', 't2', 'flair'),
         'ixi': ('T2', 'PD')}
RESULT = HERE / 'ordered-residual'


def load_weights(dataset):
    root = PRIOR if dataset == 'brats' else RESULT
    path = root / f'{dataset}.weights.zst'
    meta = read(path.with_suffix('.json'))
    order = meta.get('modalities', list(ORIGINAL_MODES[dataset]))
    if tuple(order) != ORDER[dataset] or digest(path) != meta['sha256']:
        raise ValueError(f'Checkpoint identity or modality order differs for {dataset}')
    raw = zstd.ZstdDecompressor().decompress(path.read_bytes(), max_output_size=2*np.prod(SHAPE))
    return np.frombuffer(raw, '<i2').reshape(SHAPE), path


def private_module(name):
    spec = spec_from_file_location(f'{name}_ordered', HERE / f'{name}.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.MODES = ORDER
    return module


residual = private_module('reference_residual')
residual.load_weights = load_weights
ResidualCodec = residual.ResidualCodec


def encode_member(dataset, mode, source, support, references, weights, asset_sha):
    """Create the two payloads from one A6 fit and capture its uncorrected residual."""
    preset = profile(dataset, shared=support is not None)
    mask = impl.domain.proxy(source) != 0 if support is None else support
    cfg, settings = preset['config'], preset['settings']
    net = impl.Predictor(cfg, mode, 'cuda', {}, mask, preset)
    if support is None:
        return impl.encode(source, net, mode)[0], None, None
    coarse, entries, _ = impl.extract(source, net)
    if entries:
        coeff = impl.vc.fit(entries, settings)
    else:
        coeff = np.zeros((18*2*(len(settings['edges'])+1), 101), '<i2')
    slot = len(references)
    capture = slot+1 < len(ORDER[dataset])
    captured = np.zeros(source.shape, '<i2') if capture else None
    layout = coordinates(support, settings['levels'])
    base_header = dict(config=cfg, mode=mode, shape=list(source.shape), dtype=source.dtype.str,
                       assets=net.identity, refs=[None, None], width=coeff.shape[1])
    common = [impl.PACK(coeff.tobytes()), *map(impl.PACK, coarse)]

    def header(data):
        return impl.PACK(json.dumps(data, separators=(',', ':'), sort_keys=True).encode())

    ordinary = [header(base_header), *common]
    candidate = None
    with ExitStack() as stack:
        base_entropy = stack.enter_context(impl.entropy_state(cfg, settings))
        if references:
            extra_header = dict(base_header, config={**cfg, FLAG: True},
                                assets={**net.identity, FLAG: asset_sha},
                                refs=[impl.sha_bytes(r) for r in references.values()])
            candidate = [header(extra_header), *common]
            ref_entropy = stack.enter_context(impl.entropy_state(cfg, settings))
        for p, x, _, detail, symbols, k, phase, hints, _, level, stage, z, _ in entries:
            idx = impl.vc.groups(p, phase, detail, settings)
            x = x.astype('i4', copy=False)
            y = symbols+p
            _, dot, static = impl.raster_components(p, x, idx, coeff)
            acc = (x*coeff[idx]).sum(1, dtype='i8')
            raw = p+((acc+64)//128)
            estimate = raw.clip(-32768, 32767)
            mapped = (y-estimate+static).astype('<i2').astype('i4')
            payload = base_entropy.frame(mapped-static, static, k, detail)
            rounding = impl.PACK(hints)
            ordinary.extend((rounding, impl.PACK(payload)))
            at = location(z, level, current_pos(layout, support, z, level, stage))
            if capture:
                captured[at] = (y-estimate).astype('<i2')
            if candidate is not None:
                delta = correction(weights, slot, level, stage, k, [r[at] for r in references.values()])
                ref_static = (p+((dot+64)//128)+delta).clip(-32768, 32767).astype('i4')
                ref_estimate = (raw+delta).clip(-32768, 32767)
                mapped = (y-ref_estimate+ref_static).astype('<i2').astype('i4')
                payload = ref_entropy.frame(mapped-ref_static, ref_static, k, detail)
                candidate.extend((rounding, impl.PACK(payload)))
    extra = impl.domain_codec.float_extra(source, impl.domain.proxy(source))
    prefix = impl.MAGIC + impl.PACK(b'') + impl.PACK(extra)

    def pack(packets):
        return prefix + impl.vc.imagecodecs.brotli_encode(b''.join(packets), level=11)

    return pack(ordinary), pack(candidate) if candidate is not None else None, captured
