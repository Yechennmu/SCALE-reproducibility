"""Rice codes with per-symbol k, MSB-first bits and zero padding."""

import numpy as np


MAX_K = 10


def _parameters(k_params, count):
    k = np.asarray(k_params)
    if k.shape != (count,) or k.dtype.kind not in "iu" or np.any((k < 0) | (k > MAX_K)):
        raise ValueError(f"expected {count} integer Rice parameters in [0, {MAX_K}]")
    return k


def rice_encode(symbols: np.ndarray, k_params: np.ndarray) -> bytes:
    symbols = np.asarray(symbols)
    if symbols.ndim != 1 or symbols.dtype.kind != "i":
        raise ValueError("expected a one-dimensional signed integer symbol array")
    limits = np.iinfo(np.int32)
    if np.any((symbols < limits.min) | (symbols > limits.max)):
        raise ValueError("Rice symbol outside int32")
    symbols = symbols.astype(np.int64, copy=False)
    zigzag = np.where(symbols >= 0, 2 * symbols, -2 * symbols - 1)
    return rice_encode_unsigned(zigzag, k_params)


def rice_encode_unsigned(values: np.ndarray, k_params: np.ndarray) -> bytes:
    values = np.asarray(values)
    if (values.ndim != 1 or values.dtype.kind not in "iu"
            or np.any((values < 0) | (values > 0xffffffff))):
        raise ValueError("expected one-dimensional uint32-compatible Rice values")
    k_params = _parameters(k_params, len(values))
    payload = bytearray()
    pending = used = 0
    for value, k in zip(values.tolist(), k_params.tolist()):
        quotient = value >> k
        if quotient >= 8:
            # Finish the pending byte, then write full unary bytes in bulk.
            first = 8 - used
            payload.append((pending << first) | ((1 << first) - 1))
            full, quotient = divmod(quotient - first, 8)
            if full:
                payload.extend(b"\xff" * full)
            pending = used = 0
        suffix = (((1 << quotient) - 1) << (k + 1)) | (value & ((1 << k) - 1))
        pending = (pending << (quotient + 1 + k)) | suffix
        used += quotient + 1 + k
        while used >= 8:
            used -= 8
            payload.append(pending >> used)
            pending &= (1 << used) - 1
    if used:
        payload.append(pending << (8 - used))
    return bytes(payload)


def rice_decode(data: bytes, k_params: np.ndarray, count: int) -> np.ndarray:
    values = rice_decode_unsigned(data, k_params, count).astype(np.int64)
    return np.where(values & 1, -(values // 2) - 1, values // 2).astype(np.int32)


def rice_decode_unsigned(data: bytes, k_params: np.ndarray, count: int) -> np.ndarray:
    k_params = _parameters(k_params, count)
    payload = memoryview(data).cast("B")
    size = 8 * len(payload)
    bit = 0
    result = np.empty(count, dtype=np.uint32)
    for index, k in enumerate(k_params.tolist()):
        quotient = 0
        while bit < size:
            offset = bit & 7
            current = (payload[bit >> 3] << offset) & 255
            ones = 8 - (current ^ 255).bit_length()
            available = 8 - offset
            quotient += min(ones, available)
            if quotient > (0xffffffff >> k):
                raise ValueError("Rice value outside uint32")
            if ones < available:
                bit += ones + 1
                break
            bit += available
        else:
            raise ValueError("truncated Rice quotient")

        if bit + k > size:
            raise ValueError("truncated Rice remainder")
        remainder = 0
        if k:
            last = bit + k
            word = int.from_bytes(payload[bit >> 3:(last + 7) >> 3], "big")
            remainder = (word >> (-last % 8)) & ((1 << k) - 1)
            bit = last
        result[index] = (quotient << k) | remainder

    padding = size - bit
    if padding >= 8 or (padding and payload[-1] & ((1 << padding) - 1)):
        raise ValueError("invalid Rice padding")
    return result

def t1_local_mad(t1_vol, z, positions, radius=1):
    """Mean absolute difference from the center in each clipped 3D window."""
    t1_vol = np.asarray(t1_vol)
    positions = np.asarray(positions)
    if t1_vol.ndim != 3 or not t1_vol.size or t1_vol.dtype.kind not in "iuf":
        raise ValueError("expected a nonempty numeric T1 volume")
    if positions.ndim != 2 or positions.shape[1] != 2 or positions.dtype.kind not in "iu":
        raise ValueError("expected integer T1 positions with shape (N, 2)")
    depth, height, width = t1_vol.shape
    rows, cols = positions.T
    if (not 0 <= z < depth or radius < 0 or np.any(rows < 0)
            or np.any(cols < 0) or np.any(rows >= height) or np.any(cols >= width)):
        raise ValueError("invalid T1 neighborhood coordinates or radius")

    rows, cols = rows.astype(np.int64, copy=False), cols.astype(np.int64, copy=False)
    centers = t1_vol[z, rows, cols].astype(np.float64)
    differences = np.zeros(len(positions), dtype=np.float64)
    counts = np.zeros(len(positions), dtype=np.int64)
    for layer in range(max(0, z - radius), min(depth, z + radius + 1)):
        for dy in range(-radius, radius + 1):
            neighbors_y = rows + dy
            for dx in range(-radius, radius + 1):
                if layer == z and dy == dx == 0:
                    continue
                neighbors_x = cols + dx
                inside = ((neighbors_y >= 0) & (neighbors_y < height)
                          & (neighbors_x >= 0) & (neighbors_x < width))
                neighbors = t1_vol[layer, neighbors_y[inside], neighbors_x[inside]].astype(np.float64)
                differences[inside] += np.abs(neighbors - centers[inside])
                counts[inside] += 1
    return differences / np.maximum(1, counts)


def rice_k_from_mad(mad, C, k_min=0, k_max=8):
    if not np.isfinite(C) or C <= 0 or not 0 <= k_min <= k_max <= MAX_K:
        raise ValueError("invalid T1 Rice scale or parameter limits")
    scale = np.maximum(1.0, np.asarray(mad) * C)
    if not np.isfinite(scale).all():
        raise ValueError("nonfinite T1 neighborhood scale")
    # frexp gives floor(log2(scale)) even at exact powers of two.
    return np.clip(np.frexp(scale)[1] - 1, k_min, k_max)


def adaptive_k_from_t1(t1_vol, z, y, x, C=0.9, k_min=0, k_max=8, radius=1):
    """Derive k from decoded T1 for one position or arrays of positions."""
    rows, cols = np.broadcast_arrays(y, x)
    mad = t1_local_mad(t1_vol, z, np.column_stack((rows.ravel(), cols.ravel())), radius)
    k = rice_k_from_mad(mad, C, k_min, k_max).reshape(rows.shape)
    return int(k) if k.ndim == 0 else k
