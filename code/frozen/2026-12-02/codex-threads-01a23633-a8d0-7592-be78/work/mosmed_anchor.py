"""Migrate MRNet's causal raster predictor to the signed CT coarse grid."""

from contextlib import contextmanager
import ctypes
from functools import lru_cache
import json
from pathlib import Path
import os

for threads in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[threads] = "1"

from run_mosmed import WORK, hash_array
from capture_entropy import codec, np, profile
from replay_entropy import HEADER, Range

MAGIC = b"MLCTRA01"
FEATURES = 28
GROUPS = 36
BACKGROUND = -2048
COMPRESSOR = codec.zstd.ZstdCompressor(level=3)
DECOMPRESSOR = codec.zstd.ZstdDecompressor()


@lru_cache(1)
def native():
    dll = ctypes.CDLL(str(WORK / "mosmed_anchor.dll"))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    dll.extract.argtypes = [ptr, ptr, integer, integer, ptr, ptr, ptr]
    dll.extract.restype = None
    dll.raster.argtypes = [integer, ptr, ptr, integer, integer, ptr, ptr, ptr]
    dll.raster.restype = None
    return dll


def previous(images, z):
    return images[z - 1].ctypes.data if z else None


def fit_coefficients(images, support):
    designs, targets, groups = [], [], []
    for z, (image, active) in enumerate(zip(images, support)):
        design = np.empty((*image.shape, FEATURES), dtype="i4")
        base = np.empty(image.shape, dtype="i4")
        group = np.empty(image.shape, dtype="u1")
        native().extract(image.ctypes.data, previous(images, z), *image.shape,
                         design.ctypes.data, base.ctypes.data, group.ctypes.data)
        sampled = np.flatnonzero(active)[::2]
        designs.append(design.reshape(-1, FEATURES)[sampled])
        targets.append(image.ravel()[sampled].astype("i4") - base.ravel()[sampled])
        groups.append(group.ravel()[sampled])
    design, target, group = map(np.concatenate, (designs, targets, groups))
    coefficients = np.zeros((GROUPS, FEATURES), dtype="<i2")
    for index in range(GROUPS):
        selected = group == index
        if np.count_nonzero(selected) < 2 * FEATURES:
            continue
        x, y = design[selected].astype("f8"), target[selected]
        ridge = np.eye(FEATURES) * (.02 * len(y) + 10)
        weights = np.ones(len(y))
        for _ in range(3):
            weighted = x.T * weights
            beta = np.linalg.solve(weighted @ x + ridge, weighted @ y)
            error = np.abs(y - x @ beta)
            weights = np.minimum(1, (np.median(error) + 1.5) / error.clip(.01, None))
        coefficients[index] = np.rint(256 * beta).clip(-4096, 4096)
    return coefficients


def raster_plane(decode, images, support, z, coefficients, residuals):
    image = images[z]
    native().raster(decode, image.ctypes.data, previous(images, z), *image.shape,
                    coefficients.ctypes.data, support[z].ctypes.data, residuals.ctypes.data)


def encode_anchors(images, support):
    images = np.ascontiguousarray(images, dtype="<i2")
    support = np.ascontiguousarray(support, dtype="u1")
    coefficients = fit_coefficients(images, support)
    packets = []
    for z, active in enumerate(support):
        residuals = np.empty(np.count_nonzero(active), dtype="<u2")
        raster_plane(0, images, support, z, coefficients, residuals)
        packets.append(COMPRESSOR.compress(residuals.tobytes()))
    return codec.PACK(COMPRESSOR.compress(coefficients.tobytes())) + b"".join(map(codec.PACK, packets))


def read_zstd(data, size):
    raw = DECOMPRESSOR.decompress(data, max_output_size=max(size, 1))
    if len(raw) != size:
        raise ValueError("Unexpected decompressed anchor packet size")
    return raw


def decode_anchors(reader, support):
    support = np.ascontiguousarray(support, dtype="u1")
    images = np.empty(support.shape, dtype="<i2")
    coefficients = np.frombuffer(read_zstd(reader.packet(), 2 * GROUPS * FEATURES), dtype="<i2")
    for z, active in enumerate(support):
        residuals = np.frombuffer(read_zstd(reader.packet(), 2 * np.count_nonzero(active)), dtype="<u2")
        raster_plane(1, images, support, z, coefficients, residuals)
    return images


def split(stream, migrated=False):
    magic = MAGIC + HEADER if migrated else HEADER
    if not stream.startswith(magic):
        raise ValueError("Unexpected raster or baseline format")
    wrapped = codec.Reader(memoryview(stream)[len(magic):])
    recipe = json.loads(bytes(wrapped.packet()))
    preset = profile("C2")
    if recipe["mode"] != "E1" or len(recipe["k"]) != 11:
        raise ValueError("Expected the frozen E1 recipe")
    body = wrapped.b[wrapped.at:]
    if not bytes(body[:len(codec.MAGIC)]) == codec.MAGIC:
        raise ValueError("Unexpected CT stream format")
    outer = codec.Reader(body[len(codec.MAGIC):])
    mask = outer.packet()
    extra = outer.packet()
    compressed = outer.b[outer.at:]
    reader = codec.Reader(codec.unwrap_brotli(compressed))
    header = json.loads(bytes(reader.packet()))
    stride = 1 << preset["settings"]["levels"]
    if (header["dtype"] != "<i2" or header["config"] != preset["config"]
            or header["mode"] != "CT-2" or extra or len(header["shape"]) != 3):
        raise ValueError("Unexpected signed CT profile")
    reader.packet()
    support = codec.mask_unpack(mask, header["shape"])[:, ::stride, ::stride]
    prefix_size = len(stream) - len(compressed)
    return recipe, preset, body, compressed, stream[:prefix_size], reader, support, stride


def migrate(source, baseline):
    _, _, _, _, prefix, reader, support, stride = split(baseline)
    anchors = source[:, ::stride, ::stride]
    if source.dtype.str != "<i2" or anchors.shape != support.shape:
        raise ValueError("Source dtype or coarse grid differs from E1")
    if not np.array_equal(anchors != BACKGROUND, support):
        raise ValueError("Frozen CT support differs from source anchors")
    start = reader.at
    for image, active in zip(anchors, support):
        payload = read_zstd(reader.packet(), 2 * np.count_nonzero(active))
        if payload != image[active].tobytes():
            raise ValueError("Source coarse grid differs from E1")
    stop = reader.at
    residual_packets = encode_anchors(anchors, support)
    tail = bytes(reader.b[stop:])
    inner = bytes(reader.b[:start]) + residual_packets + tail
    outer = codec.vc.imagecodecs.brotli_encode(inner, level=11)
    result = MAGIC + prefix + outer
    return result, stop - start, len(residual_packets), codec.sha_bytes(tail)


def decode(stream, expected_tail=None):
    recipe, preset, body, compressed, _, reader, support, _ = split(stream, migrated=True)
    start = reader.at
    anchors = decode_anchors(reader, support)
    tail = bytes(reader.b[reader.at:])
    if expected_tail is not None and codec.sha_bytes(tail) != expected_tail:
        raise ValueError("Repacked CT refinement payload differs from the E1 baseline")
    raw_packets = (COMPRESSOR.compress(image[active].tobytes()) for image, active in zip(anchors, support))
    inner = bytes(reader.b[:start]) + b"".join(map(codec.PACK, raw_packets)) + tail

    @contextmanager
    def entropy(configuration, settings, measure=False):
        state = Range(settings["entropy"], recipe["mode"], recipe["k"])
        try:
            yield state
        finally:
            state.close()

    def reconstructed_inner(payload):
        if payload != compressed:
            raise ValueError("Decoder accessed an unexpected Brotli block")
        return inner

    original_entropy, original_unwrap = codec.entropy_state, codec.unwrap_brotli
    codec.entropy_state, codec.unwrap_brotli = entropy, reconstructed_inner
    try:
        result, _ = codec.decode(bytes(body), "cuda", {}, presets={"ct": preset}, expected_stream=("ct", "CT-2"))
    finally:
        codec.entropy_state, codec.unwrap_brotli = original_entropy, original_unwrap
    return result


def synthetic_check():
    rng = np.random.default_rng(42)
    source = rng.integers(-32768, 32768, size=(5, 32, 32), dtype=np.int16)
    source[::2, ::2, ::2] = BACKGROUND
    source[1] = BACKGROUND
    source[2, 0, :3] = [-32768, 0, 32767]
    support = source != BACKGROUND
    reader = codec.Reader(encode_anchors(source, support))
    rebuilt = decode_anchors(reader, support)
    if reader.at != len(reader.b) or not np.array_equal(source, rebuilt):
        raise ValueError("Signed-16 anchor round trip failed")
    print(f"Signed-16 boundary check passed ({hash_array(rebuilt)})")


if __name__ == "__main__":
    synthetic_check()
