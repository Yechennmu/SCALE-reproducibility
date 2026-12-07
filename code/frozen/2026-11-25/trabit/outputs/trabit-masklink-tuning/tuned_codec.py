"""Full-volume feature extraction and rate evaluation, in the frozen TRABIT slice order."""
from functools import partial
from io import BytesIO
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'trabit-masklink'
sys.path.insert(0, str(BASE))
import evaluate as pilot
import numpy as np
import imagecodecs
from medlossless import codec_mri_flatfinal as flat
from medlossless.bitstream_mri import ZERO_LAYER, pack_frame, read_frame
from medlossless.codec_mri_flat import COUNT
from slice_codec import IndexedReader, encode_coarse, pack_volume, rice_indexes, stage_profiles, verified_model
from prediction import design_at, corrected, used_columns

WORK = pilot.ROOT / 'work/trabit-masklink-tuning'
MAGIC = b'TRBCAR02'
# Two cross-modality columns are identically zero on single-sequence TRABIT.
COLUMNS = [0, 1, 2, 3, 6, 7, 8]


def extract(source, model, profile, extended=False):
    if source.dtype.str != '<i2' or not np.array_equal(source != 0, model.trabit_mask):
        raise ValueError('Mask template or native dtype mismatch')
    mixed, reset = stage_profiles(profile)
    zero = np.zeros(source.shape[1:], dtype=source.dtype)
    refs = (zero, zero)
    layers = []
    for z, plane in enumerate(source):
        mask = model.trabit_mask[z]
        if not mask.any():
            layers.append((ZERO_LAYER, b'', []))
            continue
        entries = []
        predictions = {}
        pending = []
        previous = source[z-1] if z else None
        geometry = profile['geometry_mixed' if z else 'geometry_reset']
        def indexes(work, prior, positions, stage, level, rice):
            p = predictions[level, stage]
            design, _, spread, detail = design_at(work, positions, stage, refs, prior, source[z-2] if z>=2 else None, p, plane.shape, extended, tuple(source[z-lag] if z>=lag else None for lag in (3,4)))
            pending.append((p.astype('i4'), design, spread.astype('i4'), detail))
            return rice_indexes(work, prior, positions, stage, level, rice, geometry)
        def collect(symbols, k, level, stage):
            entries.append((*pending.pop(), symbols.astype('i4'), k.astype('u1'), 2*min(level, 2)+int(stage=='B')))
            return b''
        ident, data, _ = flat._encode_slice(plane, refs, None, profile['levels'], 32768, model, mask,
            version=flat.NO_ANCHOR_VERSION, entropy_previous=previous, uniform_rice=True,
            rice_profile=mixed if z else reset, rice_indexer=indexes,
            coarse_encoder=partial(encode_coarse, mode=profile['coarse_mode']),
            entropy_encoder=collect, prediction_cache=predictions)
        _, end = read_frame(memoryview(data), 0, len(data))
        layers.append((ident, data[:end], entries))
    return layers


def groups_for(pred, phase, cfg, design, spread, detail):
    groups = phase * (len(cfg['edges'])+1) + np.searchsorted(cfg['edges'], pred, side='right')
    measurements = {'spread':spread, 'zeros':detail,
                    'temporal':abs(design[:,4]), 'guide':abs(design[:,5]),
                    'prior_intensity':pred+design[:,4], 'prior_edge':abs(design[:,6]),
                    'spatial':abs(design[:,1]-design[:,4]), 'direction':abs(design[:,3])}
    for axis, edges in cfg.get('condition', []):
        groups = groups*(1+len(edges)) + np.searchsorted(edges,measurements[axis],side='right')
    return groups


def group_count(cfg):
    count = 6*(1+len(cfg['edges']))
    for _, edges in cfg.get('condition', []):
        count *= len(edges)+1
    return count


def fit(layers, cfg):
    width = len(used_columns(cfg))
    count = group_count(cfg)
    coeff = np.zeros((count,width))
    # Accumulate whole-phase samples by group to avoid thousands of tiny matrix products.
    by_phase = [[] for _ in range(6)]
    for _, _, entries in layers:
        for p, design, spread, detail, symbols, _, phase in entries:
            stride = cfg.get('fit_stride',1)
            p, design, spread, detail, symbols = (a[::stride] for a in (p,design,spread,detail,symbols))
            by_phase[phase].append((p, design, spread, detail, symbols))
    for phase, rows in enumerate(by_phase):
        if not rows:
            continue
        pred, design, spread, detail, symbols = (np.concatenate(a) for a in zip(*rows))
        group_ids = groups_for(pred,phase,cfg,design,spread,detail)
        order = np.argsort(group_ids, kind='stable')
        ids, starts = np.unique(group_ids[order], return_index=True)
        for bin_id, mask in zip(ids, np.split(order, starts[1:])):
            scale = cfg['floor'] + spread[mask] * cfg['spread']
            x = design[mask]/scale[:,None]
            y = symbols[mask]/scale
            estimate = np.zeros(width)
            for _ in range(cfg['iterations']):
                err = y - x @ estimate
                w = np.minimum(1., cfg['huber']/np.maximum(abs(err), 1.e-8))
                estimate = np.linalg.solve((x.T*w) @ x + cfg['ridge']*np.eye(width), x.T @ (w*y))
            coeff[bin_id] = estimate
    return np.clip(np.rint(coeff*128),-2048,2048).astype('<i2')


def range_model(cfg):
    if cfg.get('entropy'):
        from range_tuned import AdaptiveRange
        return AdaptiveRange(cfg['entropy'])
    from ixi_components import RangeModel
    return RangeModel()


def select_columns(layers,cfg):
    wanted = used_columns(cfg)
    def trim(entry):
        p,design,*rest = entry
        return (p,design if design.shape[1]==len(wanted) else design[:,wanted],*rest)
    return [(ident,coarse,[trim(e) for e in entries]) for ident,coarse,entries in layers]


def encode_layers(source, layers, profile, cfg):
    import json
    layers = select_columns(layers,cfg)
    coeff = fit(layers, cfg)
    state = range_model(cfg)
    packets = []
    try:
        for ident, coarse, entries in layers:
            frames = [coarse]
            for p, design, spread, detail, symbols, k, phase in entries:
                estimate = corrected(p, design, groups_for(p, phase, cfg, design, spread, detail), coeff)
                payload = state.frame(symbols+p-estimate, estimate, k, detail)
                frames.append(pack_frame(COUNT.pack(len(p))+payload))
            packets.append((ident,b''.join(frames)))
    finally:
        state.close()
    header = json.dumps(cfg,sort_keys=True,separators=(',',':')).encode('ascii')
    indexed = pack_volume(source, packets, profile, 0, [], True)
    return MAGIC + imagecodecs.brotli_encode(len(header).to_bytes(2,'little')+header+coeff.tobytes()+indexed, level=11)


def decode(data, checkpoint):
    import json
    if not data.startswith(MAGIC):
        raise ValueError('Unknown tuned stream')
    raw = imagecodecs.brotli_decode(data[len(MAGIC):])
    size = int.from_bytes(raw[:2],'little')
    cfg = json.loads(raw[2:2+size])
    begin = 2+size
    n = group_count(cfg)*len(used_columns(cfg))
    coeff = np.frombuffer(raw,offset=begin,count=n,dtype='<i2').reshape(-1,len(used_columns(cfg)))
    indexed = raw[begin+n*2:]
    reader = IndexedReader(BytesIO(indexed),checkpoint)
    original_predict, original_slice = flat._uniform_prediction, flat._decode_slice
    state = range_model(cfg)
    current = {}
    history = {}
    def predict(work,positions,stage,refs,prior,model,med):
        p = original_predict(work,positions,stage,refs,prior,model,med)
        mode = cfg.get('extension')
        deep = mode in ('deep','history','aligned')
        design, original_groups, spread, detail = design_at(work,positions,stage,refs,current['prior'],
            history.get(current['index']-2),p,reader.shape,'deep' if deep else mode,
            tuple(history.get(current['index']-lag) for lag in (3,4)))
        phase = original_groups // 3
        if cfg.get('extension'):
            design = design[:,used_columns(cfg)]
        estimate = corrected(p,design,groups_for(p,phase,cfg,design,spread,detail),coeff)
        current.update(estimate=estimate,detail=detail)
        return estimate
    def entropy(payload,k,level,stage):
        return state.frame(np.empty(len(k),dtype='i4'),current['estimate'],k,current['detail'],payload)
    def decode_slice(*args, **kwargs):
        current['index'] = args[4]
        current['prior'] = kwargs['entropy_previous']
        kwargs['entropy_decoder'] = entropy
        restored = original_slice(*args, **kwargs)
        history[args[4]] = restored
        for index in list(history):
            if index <= args[4]-4:
                del history[index]
        return restored
    flat._uniform_prediction, flat._decode_slice = predict, decode_slice
    try:
        restored = reader.read_volume()
        if reader.bytes_read != len(indexed):
            raise ValueError('Indexed stream length mismatch')
        return restored
    finally:
        flat._uniform_prediction, flat._decode_slice = original_predict, original_slice
        state.close()
