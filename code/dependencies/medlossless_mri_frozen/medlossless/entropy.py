"""CompressAI Gaussian rANS helpers with measured escape-bit accounting."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.entropy_models import GaussianConditional


@dataclass
class GaussianRans:
    """A fixed quantized Gaussian scale table and the CompressAI rANS coder."""

    scale_table: np.ndarray
    model: GaussianConditional
    upper_bound: float
    fallback_reason: str | None = None

    @classmethod
    def frozen_g0(cls):
        """Load the versioned CompressAI tables used by both ends of G0."""
        with np.load(Path(__file__).with_name("g0_cdf.npz"), allow_pickle=False) as snapshot:
            scales = snapshot["scales"].astype(np.float32, copy=False)
            model = GaussianConditional(scale_table=scales.tolist(), scale_bound=0.11)
            model._quantized_cdf = torch.from_numpy(snapshot["cdf"].astype(np.int32, copy=False))
            model._cdf_length = torch.from_numpy(snapshot["lengths"].astype(np.int32, copy=False))
            model._offset = torch.from_numpy(snapshot["offsets"].astype(np.int32, copy=False))
        return cls(scales, model, float(scales[-1]))

    @classmethod
    def build(cls, minimum=0.11, maximum=1024.0, levels=96):
        """Build a logarithmic scale table, backing off if CDFs are unsafe."""
        if not (0 < minimum < maximum) or levels < 2:
            raise ValueError("require 0 < minimum < maximum and levels >= 2")
        failures = []
        upper_bound = float(maximum)
        while upper_bound >= minimum:
            scales = torch.logspace(
                math.log10(minimum), math.log10(upper_bound), levels, dtype=torch.float32
            )
            model = GaussianConditional(scale_table=None, scale_bound=minimum)
            try:
                model.update_scale_table(scales, force=True)
                cdf = model.quantized_cdf.detach().cpu().numpy()
                lengths = model.cdf_length.detach().cpu().numpy()
                if cdf.size == 0 or np.any(lengths < 3):
                    raise ValueError("empty or invalid Gaussian CDF")
                if int(lengths.max()) > 32768:
                    raise ValueError(f"CDF row length {lengths.max()} exceeds 32768")
                if int(cdf.max()) > 65536:
                    raise ValueError(f"CDF cumulative frequency {cdf.max()} exceeds 65536")
                return cls(
                    scales.numpy().copy(),
                    model,
                    upper_bound,
                    "; ".join(failures) if failures else None,
                )
            except Exception as exc:
                failures.append(f"upper={upper_bound:g}: {type(exc).__name__}: {exc}")
                if upper_bound == minimum:
                    break
                upper_bound = max(minimum, upper_bound / 2.0)
        raise RuntimeError("unable to construct a safe Gaussian CDF: " + " | ".join(failures))

    @cached_property
    def cdf_arguments(self):
        """Quantized CDF arrays as Python lists, as required by CompressAI rANS."""
        model = self.model
        lengths = model.cdf_length.cpu().tolist()
        return ([row[:length] for row, length in zip(model.quantized_cdf.cpu().tolist(), lengths)],
                lengths, model.offset.cpu().tolist())

    @cached_property
    def fingerprint(self):
        """Hash the canonical little-endian scale, CDF, length and offset tables."""
        digest = hashlib.sha256(self.scale_table.astype("<f4").tobytes())
        for array in (self.model.quantized_cdf, self.model.cdf_length, self.model.offset):
            digest.update(array.cpu().numpy().astype("<i4").tobytes())
        return digest.hexdigest()

    def build_indexes(self, scales):
        """Quantize positive standard deviations to CDF-table row indexes."""
        scales = np.asarray(scales, dtype=np.float32)
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("scales must be positive and finite")
        unique, inverse = np.unique(scales.reshape(-1), return_inverse=True)
        rows = self.model.build_indexes(torch.from_numpy(unique)).cpu().numpy()
        return rows[inverse].reshape(scales.shape).astype(np.int32, copy=False)

    def _indexes(self, indexes):
        if indexes.dtype.kind not in "iu" or np.any(indexes < 0) or np.any(indexes >= len(self.scale_table)):
            raise ValueError("scale index outside the CDF table")
        return indexes.astype(np.int32, copy=False).reshape(-1)

    def encode(self, symbols, indexes):
        """Encode int32 symbols and scale indexes into one rANS byte stream."""
        symbols = np.asarray(symbols)
        indexes = np.asarray(indexes)
        if symbols.dtype.kind not in "iu" or indexes.dtype.kind not in "iu":
            raise ValueError("symbols and indexes must be integer arrays")
        if symbols.shape != indexes.shape:
            raise ValueError("symbols and indexes must have the same shape")
        if symbols.size and (int(symbols.min()) < -(1 << 28) or int(symbols.max()) >= (1 << 28)):
            raise ValueError("symbol outside the safe CompressAI signed bypass range")
        indexes32 = self._indexes(indexes)
        if not symbols.size:
            return b""
        cdf, cdf_lengths, offsets = self.cdf_arguments
        symbols_list = symbols.astype(np.int32, copy=False).reshape(-1).tolist()
        row_list = indexes32.tolist()
        padding = max(0, 4 - len(row_list))
        encoder = BufferedRansEncoder()
        encoder.encode_with_indexes(
            symbols_list + [0] * padding,
            row_list + [0] * padding,
            cdf,
            cdf_lengths,
            offsets,
        )
        return bytes(encoder.flush())

    def decode(self, bitstream, indexes):
        """Decode one stream to signed int32 symbols, checking the symbol count."""
        indexes = np.asarray(indexes)
        indexes32 = self._indexes(indexes)
        if not indexes32.size:
            if bitstream:
                raise ValueError("nonempty rANS stream for zero symbols")
            return np.empty(indexes.shape, dtype=np.int32)
        if len(bitstream) < 8 or len(bitstream) % 4:
            raise ValueError("invalid rANS stream length")
        cdf, cdf_lengths, offsets = self.cdf_arguments
        padding = max(0, 4 - indexes32.size)
        decoder = RansDecoder()
        decoded = decoder.decode_with_indexes(
            bytes(bitstream), indexes32.tolist() + [0] * padding, cdf, cdf_lengths, offsets
        )
        if len(decoded) != indexes32.size + padding or any(decoded[indexes32.size:]):
            raise ValueError("invalid decoded rANS count or padding")
        return np.asarray(decoded[:indexes32.size], dtype=np.int32).reshape(indexes.shape)

    def bypass_bits(self, symbols, indexes):
        """Count CompressAI's exact 4-bit escape-length and escape-value payload."""
        symbols = np.asarray(symbols, dtype=np.int64).reshape(-1)
        indexes = np.asarray(indexes, dtype=np.int64).reshape(-1)
        if symbols.shape != indexes.shape:
            raise ValueError("symbols and indexes must have the same shape")
        _, lengths, offsets = self.cdf_arguments
        maximum = np.asarray(lengths, dtype=np.int64)[indexes] - 2
        value = symbols - np.asarray(offsets, dtype=np.int64)[indexes]
        escaped = (value < 0) | (value >= maximum)
        value, maximum = value[escaped], maximum[escaped]
        raw = np.where(value < 0, -2 * value - 1, 2 * (value - maximum))
        total = 4 * raw.size
        while np.any(raw):
            total += 4 * np.count_nonzero(raw)
            raw >>= 4
        return int(total)


def bypass_probe(coder):
    """Round-trip both signs at requested magnitudes across every scale row."""
    magnitudes = (0, 1, 100, 10_000, 65_535, 131_071)
    rows = []
    for magnitude in magnitudes:
        for sign in ((1,) if magnitude == 0 else (-1, 1)):
            symbol = magnitude * sign
            for scale_index, scale in enumerate(coder.scale_table):
                index = coder.build_indexes(np.array([scale], dtype=np.float32))
                if int(index[0]) != scale_index:
                    raise RuntimeError(f"scale row {scale_index} cannot be selected")
                value = np.array([symbol], dtype=np.int32)
                encoded = coder.encode(value, index)
                decoded = coder.decode(encoded, index)
                if not np.array_equal(value, decoded):
                    raise RuntimeError(
                        f"rANS escape mismatch for symbol={symbol}, scale={scale_index}"
                    )
                rows.append(
                    {
                        "magnitude": magnitude,
                        "sign": sign,
                        "scale_index": scale_index,
                        "scale": float(scale),
                        "stream_bytes": len(encoded),
                        "bypass_bits": coder.bypass_bits(value, index),
                    }
                )
    return rows
