"""TRABIT adapter for the IXI MaskLink prediction correction and arithmetic coder."""

from contextlib import contextmanager
from functools import partial
from io import BytesIO

import imagecodecs
import numpy as np

from ixi_components import Correction, DIVISOR, RangeModel, SHAPE, features, neighbors
from medlossless import codec_mri_flatfinal as flat
from medlossless.bitstream_mri import ZERO_LAYER, pack_frame, read_frame
from medlossless.codec_mri_flat import COUNT
from slice_codec import IndexedReader, encode_coarse, pack_volume, reset_at, rice_indexes, stage_profiles


MAGIC = b'TRBCAR01'
# A single MRI uses the first half of the original T2/PD coefficient table.
GROUPS = SHAPE[0] // 2
COEFFICIENT_BYTES = GROUPS * SHAPE[1] * 2


def context(work, positions, stage, refs, prior, prediction, shape):
    values, valid = neighbors(work, positions, stage)
    design, groups, spread = features(work, positions, stage, refs, prior, prediction,
                                      values, valid, 0, shape)
    zeros = np.count_nonzero((values == 0) & valid, axis=1)
    groups_of_zeros = ((zeros != 0).astype(np.uint8) + (zeros >= 2) + (zeros >= 4))
    return design, groups, spread, 2 * groups_of_zeros


def corrected(prediction, design, groups, coefficients):
    delta = ((design * coefficients[groups]).sum(axis=1) + DIVISOR // 2) // DIVISOR
    return np.clip(prediction + delta, -32768, 32767)


def encode(source, model, profile):
    """Fit signalled coefficients and encode one full training-template-backed volume."""
    if source.dtype != np.dtype('<i2') or not np.array_equal(source != 0, model.trabit_mask):
        raise ValueError('TRABIT pilot expects a matching frozen mask and native signed int16 source')
    if profile['interval'] != 0:
        raise ValueError('TRABIT MaskLink pilot uses a volume-level adaptive state')
    levels = profile['levels']
    mixed, reset = stage_profiles(profile)
    zero = np.zeros(source.shape[1:], dtype=source.dtype)
    references = (zero, zero)
    coarse = partial(encode_coarse, mode=profile['coarse_mode'])
    observer = Correction()
    stashed_layers = []
    for index, image in enumerate(source):
        mask = model.trabit_mask[index]
        if not mask.any():
            stashed_layers.append((ZERO_LAYER, b'', []))
            continue
        independent = reset_at(index, profile['interval'])
        previous = None if independent else source[index - 1]
        geometry = profile['geometry_reset' if independent else 'geometry_mixed']
        predictions = {}
        entries = []

        def indexes(work, prior, positions, stage, level, rice):
            prediction = predictions[level, stage]
            design, groups, spread, detail = context(work, positions, stage, references,
                                                       prior, prediction, image.shape)
            pending.append((prediction, design, groups, spread, detail))
            return rice_indexes(work, prior, positions, stage, level, rice, geometry)

        def collect(symbols, k, level, stage):
            prediction, design, groups, spread, detail = pending.pop()
            observer.latest = design, groups, spread
            observer.observe(symbols)
            entries.append((prediction.astype(np.int32), design.astype(np.int32),
                            groups.astype(np.uint8), detail, symbols.astype(np.int32), k.astype(np.uint8)))
            return b''

        pending = []
        coarse_id, data, _ = flat._encode_slice(
            image, references, None, levels, 32768, model, mask, version=flat.NO_ANCHOR_VERSION,
            entropy_previous=previous, uniform_rice=True, rice_profile=reset if independent else mixed,
            rice_indexer=indexes, coarse_encoder=coarse, entropy_encoder=collect,
            prediction_cache=predictions,
        )
        _, coarse_end = read_frame(memoryview(data), 0, len(data))
        stashed_layers.append((coarse_id, data[:coarse_end], entries))

    coefficients = observer.fit()[:GROUPS]
    model_state = RangeModel()
    final_layers = []
    try:
        for coarse_id, coarse_frame, entries in stashed_layers:
            frames = [coarse_frame]
            for prediction, design, groups, detail, symbols, k in entries:
                estimate = corrected(prediction, design, groups, coefficients)
                residual = symbols + prediction - estimate
                payload = model_state.frame(residual, estimate, k, detail)
                frames.append(pack_frame(COUNT.pack(len(k)) + payload))
            final_layers.append((coarse_id, b''.join(frames)))
    finally:
        model_state.close()
    indexed = pack_volume(source, final_layers, profile, 0, [], True)
    return MAGIC + imagecodecs.brotli_encode(coefficients.tobytes() + indexed, level=11)


@contextmanager
def arithmetic_decode(coefficients):
    """Install phase-level adapters for one synchronous whole-volume decode."""
    predict_original = flat._uniform_prediction
    slice_original = flat._decode_slice
    model_state = RangeModel()
    current = {}

    def predict(work, positions, stage, refs, previous, model, med):
        prediction = predict_original(work, positions, stage, refs, previous, model, med)
        design, groups, _, detail = context(work, positions, stage, refs, current['prior'],
                                             prediction, current['shape'])
        estimate = corrected(prediction, design, groups, coefficients)
        current.update(estimate=estimate, detail=detail)
        return estimate

    def decode_phase(payload, indexes, level, stage):
        return model_state.frame(np.empty(len(indexes), dtype=np.int32),
                                 current['estimate'], indexes, current['detail'], payload)

    def decode_slice(*args, **kwargs):
        current.update(prior=kwargs['entropy_previous'], shape=tuple(args[0]['shape'][1:]))
        kwargs['entropy_decoder'] = decode_phase
        return slice_original(*args, **kwargs)

    flat._uniform_prediction, flat._decode_slice = predict, decode_slice
    try:
        yield
    finally:
        flat._uniform_prediction, flat._decode_slice = predict_original, slice_original
        model_state.close()


def decode(data, checkpoint, loaded_model=None):
    if data[:len(MAGIC)] != MAGIC:
        raise ValueError('Unrecognized TRABIT MaskLink stream')
    raw = imagecodecs.brotli_decode(data[len(MAGIC):])
    if len(raw) <= COEFFICIENT_BYTES:
        raise ValueError('Truncated coefficient table or volume')
    coefficients = np.frombuffer(raw[:COEFFICIENT_BYTES], dtype='<i2').reshape(GROUPS, SHAPE[1])
    with BytesIO(raw[COEFFICIENT_BYTES:]) as stream:
        reader = IndexedReader(stream, checkpoint, loaded_model=loaded_model)
        if not reader.meta.get('mask_template') or reader.meta['interval'] != 0:
            raise ValueError('Unexpected TRABIT MaskLink stream profile')
        with arithmetic_decode(coefficients):
            restored = reader.read_volume()
        if reader.bytes_read != len(raw) - COEFFICIENT_BYTES:
            raise ValueError('Decoder did not consume the complete indexed stream')
    return restored
