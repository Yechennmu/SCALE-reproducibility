"""Native-resolution FLAIR ablation using row-wise causal refinement."""

import numpy as np
import torch

from .bitstream_mri import JPEG_LS, BitstreamError, pack_frame, read_frame
from .codec_mri import _check_values
from .codec_mri_flat import COUNT, _decode_exceptions, _encode_exceptions, quantized_mean
from .flat_detector import is_flat_3d
from .no_anchor_rice import PREVIOUS_OFFSETS, frozen_rice_k, pairwise_scale
from .predictor import med_prediction
from .rice_codec import rice_decode, rice_encode


RESIDUAL_DTYPE = np.dtype("<i4")
FLAT_OFFSETS = np.array([(-1, -1), (-1, 0), (-1, 1), (-2, 0)])
# MED's west sample is unavailable when a whole row is decoded at once.
MED_OFFSETS = np.array([(-1, 0), (0, -1), (-1, -1)])
RICE_OFFSETS = np.array(sorted(
    ((dy, dx) for dy in range(-3, 0) for dx in range(-3, 4)),
    key=lambda point: (point[0] ** 2 + point[1] ** 2, point),
)[:12])


def neighbors(work, row, cols, offsets):
    rows = row + offsets[:, 0]
    xs = cols[:, None] + offsets[:, 1]
    valid = (rows < row) & (rows >= 0) & (xs >= 0) & (xs < work.shape[1])
    values = np.zeros(valid.shape, dtype=work.dtype)
    selected, neighbor = np.nonzero(valid)
    values[selected, neighbor] = work[rows[neighbor], xs[selected, neighbor]]
    return values, valid


@torch.inference_mode()
def row_contexts(model, work, refs, previous, mask, *, direct):
    reference_features = torch.from_numpy(np.stack(refs).astype(np.float32) / model.value_scale)[None]
    attention = model.cross_attn.reference_context(
        model.t1_encoder(reference_features[:, :1]), model.t2_encoder(reference_features[:, 1:2]),
    )
    for row in np.flatnonzero(mask.any(axis=1)):
        cols = np.flatnonzero(mask[row])
        flat = np.zeros(len(cols), dtype=bool) if direct else is_flat_3d(*neighbors(work, row, cols, FLAT_OFFSETS))
        prediction = med_prediction(*neighbors(work, row, cols, MED_OFFSETS))
        active_cols = cols[~flat]
        positions = np.column_stack((np.full(len(active_cols), row), active_cols))
        scale = pairwise_scale(work, positions, RICE_OFFSETS)
        if previous is not None:
            scale = 0.45 * scale + 0.55 * pairwise_scale(previous, positions, PREVIOUS_OFFSETS)
        k = frozen_rice_k(scale)
        if len(active_cols):
            # Four spatial convolutions give the target branch a four-row radius.
            # Keys and values still cover the entire reference slice.
            top, bottom = max(0, row - 4), min(work.shape[0], row + 5)
            local_row = row - top
            phase = torch.zeros((1, 1, bottom - top, work.shape[1]), dtype=torch.float32)
            phase[:, :, :local_row] = 1
            target = torch.from_numpy(work[top:bottom].astype(np.float32) / model.value_scale)[None, None]
            features = torch.cat((target, reference_features[:, :, top:bottom]), dim=1)
            features = model.encode_target(features, phase)[:, :, local_row:local_row + 1].contiguous()
            mean = model.predict_mean(model.cross_attn.attend(features, attention))[0]
            prediction[~flat] += quantized_mean(mean[0, 0, 0, active_cols]).numpy()
        yield row, cols, flat, prediction, k


def encode_slice(image, refs, previous, model, mask, *, direct=False):
    work = np.zeros_like(image)
    frames = []
    exception_bytes = rice_bytes = exceptions = 0
    for row, cols, flat, prediction, k in row_contexts(model, work, refs, previous, mask, direct=direct):
        target = image[row, cols]
        residual = target.astype(np.int64) - prediction
        corrections = b""
        if not direct:
            indices, encoded_indices = _encode_exceptions(flat, residual)
            corrections = encoded_indices + residual[indices].astype(RESIDUAL_DTYPE).tobytes()
            exceptions += len(indices)
        rice = rice_encode(residual[~flat], k)
        frames.append(pack_frame(COUNT.pack(len(k)) + corrections + rice))
        exception_bytes += len(corrections)
        rice_bytes += len(rice)
        work[row, cols] = target
    # No independent image is coded. The slice begins directly with its row frames.
    return JPEG_LS, b"".join(frames), dict(
        coarse_bytes=0, phase_frames=len(frames), exception_bytes=exception_bytes,
        rice_bytes=rice_bytes, exceptions=exceptions,
    )


def decode_slice(meta, stream, begin, end, index, model, refs, previous, mask, *, direct=False):
    if meta["coarse_codec_ids"][index] != JPEG_LS:
        raise BitstreamError("invalid single-scale row-frame marker")
    dtype = np.dtype(meta["dtype"])
    work = np.zeros(mask.shape, dtype=dtype)
    for row, cols, flat, prediction, k in row_contexts(model, work, refs, previous, mask, direct=direct):
        payload, begin = read_frame(stream, begin, end)
        if len(payload) < COUNT.size or COUNT.unpack_from(payload)[0] != len(k):
            raise BitstreamError("invalid single-scale active count")
        payload = payload[COUNT.size:]
        size = 0
        if not direct:
            indices, payload = _decode_exceptions(payload, flat)
            size = len(indices) * RESIDUAL_DTYPE.itemsize
            if len(payload) < size:
                raise BitstreamError("truncated single-scale exceptions")
            corrections = np.frombuffer(payload[:size], dtype=RESIDUAL_DTYPE)
            if np.any(corrections == 0):
                raise BitstreamError("invalid zero single-scale exception")
        try:
            if not direct:
                prediction[indices] += corrections
            prediction[~flat] += rice_decode(payload[size:], k, len(k))
            _check_values(prediction, dtype, meta["bits_stored"])
        except ValueError as exc:
            raise BitstreamError(f"invalid single-scale FLAIR row {row}: {exc}") from exc
        work[row, cols] = prediction
    if begin != end:
        raise BitstreamError("unexpected bytes after single-scale FLAIR rows")
    return work
