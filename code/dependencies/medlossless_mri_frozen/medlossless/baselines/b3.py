"""Non-learning B3 inter-slice baselines with self-contained lossless streams."""

from dataclasses import dataclass
import struct
from time import perf_counter

import imagecodecs
import numpy as np
import zstandard

MAGIC_RICE = b"B3R1"
MAGIC_ZSTD = b"B3Z1"
HEADER = struct.Struct("<4sBBBBIII")
LENGTH = struct.Struct("<I")
GROUP = 8
BLOCK = 64


class B3Error(ValueError):
    """Raised when a B3 stream is truncated or invalid."""


@dataclass
class _BitWriter:
    data: bytearray
    buffer: int = 0
    bits: int = 0

    def write(self, value, count):
        if count == 0:
            return
        self.buffer |= int(value) << self.bits
        self.bits += count
        while self.bits >= 8:
            self.data.append(self.buffer & 0xFF)
            self.buffer >>= 8
            self.bits -= 8

    def write_bits(self, bits):
        bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
        offset = 0
        if self.bits and bits.size:
            take = min(8 - self.bits, bits.size)
            weights = (1 << np.arange(take, dtype=np.uint64))
            self.buffer |= int(np.dot(bits[:take].astype(np.uint64), weights)) << self.bits
            self.bits += take
            offset = take
            if self.bits == 8:
                self.data.append(self.buffer & 0xFF)
                self.buffer = 0
                self.bits = 0
        remaining = bits[offset:]
        full = (remaining.size // 8) * 8
        if full:
            packed = np.packbits(remaining[:full].reshape(-1, 8), bitorder="little")
            self.data.extend(packed.tobytes())
        tail = remaining[full:]
        if tail.size:
            self.buffer = int(np.dot(tail.astype(np.uint64), 1 << np.arange(tail.size, dtype=np.uint64)))
            self.bits = int(tail.size)

    def finish(self):
        if self.bits:
            self.data.append(self.buffer & 0xFF)
        return bytes(self.data)


@dataclass
class _BitReader:
    data: bytes
    offset: int = 0
    buffer: int = 0
    bits: int = 0

    def _fill(self, count):
        while self.bits < count and self.offset < len(self.data):
            self.buffer |= self.data[self.offset] << self.bits
            self.offset += 1
            self.bits += 8

    def read(self, count):
        if count == 0:
            return 0
        self._fill(count)
        if self.bits < count:
            raise B3Error("truncated Rice payload")
        mask = (1 << count) - 1
        value = self.buffer & mask
        self.buffer >>= count
        self.bits -= count
        return value

    def read_unary(self, limit):
        count = 0
        while count < limit:
            self._fill(1)
            if not self.bits:
                raise B3Error("truncated Rice unary code")
            take = min(self.bits, limit - count)
            mask = (1 << take) - 1
            low = self.buffer & mask
            if low == mask:
                self.buffer >>= take
                self.bits -= take
                count += take
                continue
            zeroes = 0
            while zeroes < take and ((low >> zeroes) & 1):
                zeroes += 1
            consume = zeroes + 1
            self.buffer >>= consume
            self.bits -= consume
            return count + zeroes
        return count


def _zigzag(values):
    values = np.asarray(values, dtype=np.int64)
    mapped = np.where(values >= 0, values * 2, -values * 2 - 1)
    if np.any(mapped > np.iinfo(np.uint32).max):
        raise B3Error("residual exceeds uint32 zigzag range")
    return mapped.astype(np.uint32)


def _unzigzag(values):
    values = np.asarray(values, dtype=np.uint64)
    decoded = np.where((values & 1) == 0, values >> 1, -((values + 1) >> 1))
    return decoded.astype(np.int32)


def _best_k(blocks):
    candidates = np.arange(21, dtype=np.uint64)
    quotients = blocks[:, :, None].astype(np.uint64) >> candidates
    costs = np.where(quotients > 32, 65, quotients + 1 + candidates).sum(axis=1, dtype=np.uint64)
    return np.argmin(costs, axis=1).astype(np.uint8)


def _rice_bits(blocks, ks, valid):
    positions = np.arange(65, dtype=np.uint64)[None, None, :]
    k = ks[:, None, None].astype(np.uint64)
    k_values = ks[:, None].astype(np.uint64)
    values = blocks.astype(np.uint64)
    quotients = values >> k_values
    remainders = values & ((1 << k_values) - 1)
    escape = quotients > 32
    normal = positions < quotients[:, :, None]
    remainder_position = positions - (quotients[:, :, None] + 1)
    safe_position = np.clip(remainder_position, 0, 31)
    remainder_bits = ((remainders[:, :, None] >> safe_position) & 1).astype(bool)
    normal |= (remainder_position >= 0) & (remainder_position < k) & remainder_bits
    raw_position = np.clip(positions - 33, 0, 31)
    escaped = (positions < 33) | (((values[:, :, None] >> raw_position) & 1).astype(bool) & (positions >= 33))
    bits = np.where(escape[:, :, None], escaped, normal) & valid[:, :, None]
    widths = np.where(valid, np.where(escape, 65, quotients + 1 + k[:, :, 0]), 0).astype(np.int64)
    prefix = np.concatenate((np.zeros((widths.shape[0], 1), dtype=np.int64),
                             np.cumsum(widths[:, :-1], axis=1)), axis=1) + 5
    targets = prefix[:, :, None] + positions.astype(np.int64)
    block_bits = np.zeros((widths.shape[0], 5 + BLOCK * 65), dtype=np.uint8)
    block_bits[:, :5] = ((ks[:, None] >> np.arange(5, dtype=np.uint8)) & 1).astype(np.uint8)
    row = np.arange(widths.shape[0])[:, None, None]
    mask = positions < widths[:, :, None]
    block_bits[row, targets] = (bits & mask).astype(np.uint8)
    lengths = 5 + widths.sum(axis=1)
    return np.concatenate([block_bits[index, :int(length)]
                           for index, length in enumerate(lengths)])


def _rice_encode(values):
    writer = _BitWriter(bytearray())
    chunk = BLOCK * 64
    for start in range(0, values.size, chunk):
        stop = min(values.size, start + chunk)
        raw = values[start:stop]
        block_count = (raw.size + BLOCK - 1) // BLOCK
        blocks = np.zeros((block_count, BLOCK), dtype=np.uint32)
        valid = np.zeros((block_count, BLOCK), dtype=bool)
        blocks.reshape(-1)[:raw.size] = raw
        valid.reshape(-1)[:raw.size] = True
        ks = _best_k(blocks)
        writer.write_bits(_rice_bits(blocks, ks, valid).reshape(-1))
    return writer.finish()


def _rice_decode(payload, count):
    reader = _BitReader(payload)
    values = np.empty(count, dtype=np.uint32)
    offset = 0
    while offset < count:
        k = reader.read(5)
        if k > 20:
            raise B3Error(f"invalid Rice parameter {k}")
        block_size = min(BLOCK, count - offset)
        for index in range(block_size):
            quotient = 0
            quotient = reader.read_unary(32)
            if quotient == 32:
                if reader.read(1):
                    values[offset + index] = reader.read(32)
                    continue
            remainder = reader.read(k)
            values[offset + index] = (quotient << k) | remainder
        offset += block_size
    return _unzigzag(values)


def _offset_for(bits, dtype):
    return (1 << (bits - 1)) if np.dtype(dtype).kind == "i" else 0


def _anchor_encode(image, bits):
    dtype = image.dtype
    offset = _offset_for(bits, dtype)
    mapped = image.astype(np.int64) + offset
    if mapped.size and int(mapped.min()) >= 0 and int(mapped.max()) <= 65535:
        payload = imagecodecs.jpegls_encode(mapped.astype(np.uint16), level=0)
        return 1, payload
    payload = zstandard.ZstdCompressor(level=19).compress(np.asarray(image).astype(dtype.newbyteorder("<"), copy=False).tobytes())
    return 2, payload


def _anchor_decode(codec, payload, shape, dtype, bits):
    dtype = np.dtype(dtype)
    offset = _offset_for(bits, dtype)
    if codec == 1:
        mapped = imagecodecs.jpegls_decode(payload)
        if mapped.dtype != np.uint16 or mapped.shape != tuple(shape):
            raise B3Error("invalid JPEG-LS anchor")
        image = mapped.astype(np.int64) - offset
        return image.astype(dtype)
    if codec == 2:
        raw = zstandard.ZstdDecompressor().decompress(payload, max_output_size=int(np.prod(shape)) * dtype.itemsize)
        if len(raw) != int(np.prod(shape)) * dtype.itemsize:
            raise B3Error("invalid zstd anchor length")
        return np.frombuffer(raw, dtype=dtype.newbyteorder("<")).reshape(shape).astype(dtype, copy=False)
    raise B3Error(f"unknown anchor codec {codec}")


def _pack_frame(payload):
    return LENGTH.pack(len(payload)) + payload


def _read_frame(data, offset):
    if offset + LENGTH.size > len(data):
        raise B3Error("truncated B3 frame length")
    length = LENGTH.unpack_from(data, offset)[0]
    offset += LENGTH.size
    end = offset + length
    if end > len(data):
        raise B3Error("truncated B3 frame payload")
    return data[offset:end], end


def _header(magic, volume, bits, group):
    dtype = np.dtype(volume.dtype)
    if dtype.kind not in "iu" or dtype.itemsize != 2:
        raise ValueError("B3 expects int16 or uint16 volumes")
    if not 1 <= bits <= 16 or group < 1:
        raise ValueError("invalid B3 bits or group")
    signed = int(dtype.kind == "i")
    return HEADER.pack(magic, 1, signed, bits, group, *map(int, volume.shape))


def _parse_header(data):
    if len(data) < HEADER.size:
        raise B3Error("truncated B3 header")
    magic, version, signed, bits, group, depth, height, width = HEADER.unpack_from(data)
    if magic not in (MAGIC_RICE, MAGIC_ZSTD) or version != 1 or signed not in (0, 1):
        raise B3Error("invalid B3 header")
    if not 1 <= bits <= 16 or not 1 <= group <= 255 or min(depth, height, width) < 1:
        raise B3Error("invalid B3 shape or parameters")
    dtype = np.dtype("<i2" if signed else "<u2")
    return magic, bits, group, (depth, height, width), dtype


def encode(volume, bits_stored, *, group=GROUP, mode="rice"):
    """Encode a volume with B3-rice or B3-zstd and return bytes and timing stats."""
    start = perf_counter()
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError("B3 expects a Z,H,W volume")
    if mode not in ("rice", "zstd"):
        raise ValueError("mode must be rice or zstd")
    magic = MAGIC_RICE if mode == "rice" else MAGIC_ZSTD
    stream = bytearray(_header(magic, volume, bits_stored, group))
    for index in range(volume.shape[0]):
        if index % group == 0:
            codec, payload = _anchor_encode(volume[index], bits_stored)
            stream.extend(_pack_frame(bytes([codec]) + payload))
            continue
        residual = volume[index].astype(np.int32) - volume[index - 1].astype(np.int32)
        mapped = _zigzag(residual.reshape(-1))
        if mode == "rice":
            payload = _rice_encode(mapped)
        else:
            planes = np.stack([(mapped >> shift).astype(np.uint8) for shift in (0, 8, 16, 24)])
            payload = zstandard.ZstdCompressor(level=19).compress(planes.tobytes())
        stream.extend(_pack_frame(bytes([3]) + payload))
    result = bytes(stream)
    return result, {"total_bytes": len(result), "bpv": 8 * len(result) / volume.size,
                    "encode_seconds": perf_counter() - start, "mode": mode}


def decode(data):
    """Decode a complete B3 stream and return the volume and timing stats."""
    start = perf_counter()
    magic, bits, group, shape, dtype = _parse_header(data)
    mode = "rice" if magic == MAGIC_RICE else "zstd"
    volume = np.empty(shape, dtype=dtype)
    offset = HEADER.size
    for index in range(shape[0]):
        payload, offset = _read_frame(data, offset)
        if not payload:
            raise B3Error("empty B3 frame")
        codec = payload[0]
        body = payload[1:]
        if index % group == 0:
            volume[index] = _anchor_decode(codec, body, shape[1:], dtype, bits)
        else:
            if codec != 3:
                raise B3Error("invalid residual codec")
            count = shape[1] * shape[2]
            if mode == "rice":
                residual = _rice_decode(body, count)
            else:
                expected = 4 * count
                raw = zstandard.ZstdDecompressor().decompress(body, max_output_size=expected)
                if len(raw) != expected:
                    raise B3Error("invalid byte-plane residual length")
                planes = np.frombuffer(raw, dtype=np.uint8).reshape(4, count)
                mapped = sum(planes[plane].astype(np.uint32) << shift for plane, shift in enumerate((0, 8, 16, 24)))
                residual = _unzigzag(mapped)
            restored = volume[index - 1].astype(np.int32) + residual.reshape(shape[1:])
            volume[index] = restored.astype(dtype)
    if offset != len(data):
        raise B3Error("unexpected trailing B3 data")
    return volume, {"total_bytes": len(data), "bpv": 8 * len(data) / volume.size,
                     "decode_seconds": perf_counter() - start, "mode": mode}