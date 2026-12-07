"""Fine-stage integer residual calibration for the frozen Coronal codec."""
from functools import lru_cache
from pathlib import Path
import sys

from mrnet_refinement import (HEADER, ZIP, UNZIP, a6, anchor_decode, cdf_for, codec,
                              directional_planes, encode as baseline_encode,
                              hash_array, np, prior_table, unpack)
from mrnet_texture_scale import (causal, design, library, means, native, predicted, quantized_scales,
                                 scales, texture, tile_ids)
from mrnet_cdf_fit import adjust
from mrnet_mask_order import decode as decode_mask

MAGIC = b"MLMRIC01"
WORK = Path(__file__).resolve().parent
CASES = ("0017", "0685", "0501", "0282", "0086", "0578", "0481", "0116")
OUT = WORK.parent / "outputs/mrnet-integer-cdf"
STATE = WORK / "mrnet-integer-cdf"
CONTEXTS = 24
BINS = 29


@lru_cache(1)
def layout():
    delta = np.arange(1, 256)[None, :] - np.arange(256)[:, None]
    edge = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 18, 27, 40, 64)
    distance = np.searchsorted(edge, abs(delta))
    bins = distance + 14 * (delta < 0)
    context = 4 * (np.arange(36)[:, None] // 6) + np.searchsorted((8, 32, 128), np.arange(256))[None, :]
    return bins, context


def cumulative(freq, gain):
    # Recover the mass above the old uniform count. Give every possible gray
    # value at least one count, spending only as much as needed on rare tails.
    mass = (freq.astype("i8") - 1) * gain
    total = mass.sum(axis=-1, keepdims=True)
    weights = np.maximum(total, (32768 - 255) * mass)
    cum = np.cumsum(weights, axis=-1)
    out = np.zeros((*cum.shape[:-1], 256), "u2")
    out[..., 1:] = (cum * 32768) // cum[..., -1:]
    return out


def gains(coefficients):
    quant = np.frombuffer(coefficients, "i1").reshape(CONTEXTS, BINS)
    return np.rint(256 * 2.0 ** (quant.astype(float) / 16)).astype("i8")


def corrected(table, coefficients, slots, centers):
    bins, context = layout()
    freq = np.diff(table[slots, centers], axis=-1)
    gain = gains(coefficients)[context[slots, centers, None], bins[centers]]
    return cumulative(freq, gain)


def whole_table(table, coefficients):
    result = np.empty_like(table)
    slots, centers = np.indices((6, 256))
    for first in range(0, 36, 6):
        result[first:first+6] = corrected(table, coefficients, slots + first, centers)
    return result


class CorrectionFit:
    def __init__(self):
        self.observed = np.zeros((CONTEXTS, BINS), float)
        self.rows = []

    def add(self, table, slots, centers, values):
        bins, context = layout()
        key = context[slots, centers] * BINS + bins[centers, values-1]
        self.observed += np.bincount(key, minlength=CONTEXTS*BINS).reshape(self.observed.shape)
        count = np.bincount(slots.astype("i4")*256 + centers, minlength=36*256)
        used = np.flatnonzero(count)
        s, p = np.divmod(used, 256)
        freq = np.diff(table[s, p], axis=-1)
        probs = np.diff(cumulative(freq, 1), axis=-1) / 32768
        key = np.arange(len(used))[:, None] * BINS + bins[p]
        hist = np.bincount(key.ravel(), weights=probs.ravel(), minlength=len(used)*BINS)
        self.rows.append((context[s, p], count[used], hist.reshape(-1, BINS)))

    def finish(self):
        gain = np.ones_like(self.observed)
        for _ in range(4):
            expected = np.zeros_like(gain)
            for group, count, hist in self.rows:
                mass = hist * gain[group]
                mass *= (count / mass.sum(axis=1))[:, None]
                for b in range(BINS):
                    expected[:, b] += np.bincount(group, weights=mass[:, b], minlength=CONTEXTS)
            gain *= ((self.observed+32)/(expected+32))**0.85
            gain = gain.clip(.125, 8.)
        return np.rint(16*np.log2(gain)).astype("i1").tobytes()


def read_side(packets, known):
    c1, c2 = means(packets[0], known)
    mask = np.ascontiguousarray(decode_mask(packets[1], known), "u1")
    model = np.frombuffer(UNZIP.decompress(packets[2], max_output_size=150), "<i2").reshape(5, 15)
    calibration = UNZIP.decompress(packets[3], max_output_size=36*22)
    tile = tile_ids(known.shape[1:])
    stride = int(8 + tile.max() + 1)
    offsets = UNZIP.decompress(packets[4], max_output_size=len(known)*stride)
    if len(offsets) != len(known)*stride:
        raise ValueError("Incorrect scale header size")
    return c1, c2, mask, model, calibration, tile, stride, offsets


def frame_inputs(known, z, c1, model, tile, stride, offsets):
    center, x, group, _ = design(known, z)
    base = predicted(center, x, group, c1)
    q = quantized_scales(texture(known, z, base), model)
    return base, group, scales(q, base, tile, offsets[z*stride:(z+1)*stride])


def pack_values(cdf, row_id, values):
    low = cdf[row_id, values-1]
    freq = cdf[row_id, values] - low
    buf = np.empty(3*len(values)+16, "u1")
    start = native().pack_symbols(len(values), low.ctypes.data, freq.ctypes.data, buf.ctypes.data, len(buf))
    if start < 0:
        raise ValueError("rANS emission failed")
    return buf[start:].tobytes()


def encode_plane(known, target, prior, old, causal_fit=False):
    reader = codec.Reader(old)
    side = [bytes(reader.packet()) for _ in range(5)]
    c1, c2, mask, model, calibration, tile, stride, offsets = read_side(side, known)
    if not np.array_equal(mask, target != 0):
        raise ValueError("Support differs from the source")
    prev = np.zeros(known.shape[1:], "i4")
    fit = CorrectionFit()
    frames = []
    emitted = []
    history = History() if causal_fit else None
    for z, obs in enumerate(target):
        base, group, scales_by_band = frame_inputs(known, z, c1, model, tile, stride, offsets)
        err = obs - base
        ar, band = causal(err, prev)
        prev = err
        active = mask[z].astype(bool)
        centers = predicted(base, ar, group, c2)[active]
        values = obs[active].astype("i4")
        slots = np.take_along_axis(scales_by_band, band[..., None], axis=-1)[..., 0][active]
        key, inverse = np.unique(slots.astype("i4")*256 + centers, return_inverse=True)
        s, p = np.divmod(key, 256)
        old_table = adjust(cdf_for(prior[z]), calibration)
        if pack_values(old_table[s, p], inverse, values) != bytes(reader.packet()):
            raise ValueError("Baseline symbol replay differs")
        if causal_fit:
            table = corrected(old_table, history.parameters(), s, p)
            emitted.append(pack_values(table, inverse, values))
            history.update(old_table, slots, centers, values)
        else:
            fit.add(old_table, slots, centers, values)
            frames.append((s, p, inverse, values))
    if reader.at != len(reader.b):
        raise ValueError("Unexpected baseline bytes")
    if causal_fit:
        return b"".join(codec.PACK(v) for v in [*side, *emitted])
    coefficients = fit.finish()
    packets = [*side, ZIP.compress(coefficients)]
    for z, (s, p, inverse, values) in enumerate(frames):
        old_table = adjust(cdf_for(prior[z]), calibration)
        new_table = corrected(old_table, coefficients, s, p)
        packets.append(pack_values(new_table, inverse, values))
    return b"".join(codec.PACK(v) for v in packets)


class History:
    """Estimate integer-bin multipliers from earlier decoded slices in this stage."""
    def __init__(self):
        self.obs = np.zeros((CONTEXTS, BINS), "i8")
        self.exp = np.zeros_like(self.obs)

    def parameters(self):
        rate = (self.obs + 32) / (self.exp / 32768 + 32)
        return np.rint(16*np.log2(rate)).clip(-48, 48).astype("i1").tobytes()

    def update(self, table, slots, centers, values):
        bins, context = layout()
        cls = context[slots, centers]
        obs = np.bincount(cls*BINS + bins[centers, values-1], minlength=CONTEXTS*BINS)
        keys, n = np.unique(slots.astype("i4")*256 + centers, return_counts=True)
        s, p = np.divmod(keys, 256)
        group_bins = context[s, p, None]*BINS + bins[p]
        counts = n[:, None] * np.diff(cumulative(np.diff(table[s, p], axis=-1), 1), axis=-1)
        exp = np.bincount(group_bins.ravel(), weights=counts.ravel(), minlength=CONTEXTS*BINS)
        self.obs = (self.obs*3+2)//4 + obs.reshape(self.obs.shape)
        self.exp = (self.exp*3+2)//4 + exp.reshape(self.exp.shape).astype("i8")


def encode(src, old=None, version=0):
    if old is None:
        old = baseline_encode(src, 4)
    head, parts = unpack(old)
    if head[:2] != (b"MLMRRF01", 4) or tuple(head[2:]) != src.shape:
        raise ValueError("Invalid baseline")
    prior = prior_table(parts[0], len(src))
    out = parts[:2]
    for plane, payload in zip(directional_planes(src), parts[2:], strict=True):
        known = np.ascontiguousarray(plane[:, :, ::2])
        target = np.ascontiguousarray(plane[:, :, 1::2])
        out.append(encode_plane(known, target, prior, payload, version==1))
    return HEADER.pack(MAGIC, version, *src.shape) + b"".join(codec.PACK(part) for part in out)


def decode_plane(known, payload, prior, causal_fit):
    reader = codec.Reader(payload)
    side = [bytes(reader.packet()) for _ in range(5)]
    c1, c2, mask, model, calibration, tile, stride, offsets = read_side(side, known)
    history = History() if causal_fit else None
    coefficients = None if causal_fit else UNZIP.decompress(bytes(reader.packet()), max_output_size=CONTEXTS*BINS)
    target = np.empty_like(known)
    prev = np.zeros(known.shape[1:], "i4")
    for z, obs in enumerate(target):
        base, group, scale = frame_inputs(known, z, c1, model, tile, stride, offsets)
        original = adjust(cdf_for(prior[z]), calibration)
        table = whole_table(original, history.parameters() if causal_fit else coefficients)
        data = np.frombuffer(reader.packet(), "u1")
        arrays = (mask[z], base, group, c2, prev, scale, table, obs)
        status = library().refine(data.ctypes.data, len(data), *base.shape, *[v.ctypes.data for v in arrays])
        if status:
            raise ValueError(f"Refinement decoder failed with {status}")
        err = obs-base
        if causal_fit:
            ar, band = causal(err, prev)
            active = mask[z].astype(bool)
            centers = predicted(base, ar, group, c2)[active]
            slots = np.take_along_axis(scale, band[..., None], axis=-1)[..., 0][active]
            history.update(original, slots, centers, obs[active].astype("i4"))
        prev = err
    if reader.at != len(reader.b):
        raise ValueError("Trailing refinement data")
    full = np.empty((*known.shape[:2], 2*known.shape[2]), "u1")
    full[:, :, ::2], full[:, :, 1::2] = known, target
    return full


def decode(data):
    head, parts = unpack(data)
    magic, version, depth, h, w = head
    if (magic, h, w) != (MAGIC, 256, 256) or version not in (0, 1) or not depth:
        raise ValueError("Invalid Coronal integer CDF header")
    prior = prior_table(parts[0], depth)
    grid = anchor_decode(parts[1], (depth, h//2, w//2), prior.tobytes())
    for part in parts[2:]:
        grid = decode_plane(np.ascontiguousarray(grid.swapaxes(1, 2)), part, prior, version==1)
    return grid


def benchmark(action, case, version):
    from mrnet_path_study import source
    if case not in CASES:
        raise ValueError("Case outside development and training-domain check panels")
    old_file = WORK / "mrnet-refinement" / case / "scale-mask.stream"
    proof = a6.read(WORK.parent / "outputs/mrnet-coronal-refinement" / f"{case}-scale-mask.json")
    src = source(case)
    if hash_array(src) != proof["voxel_sha256"] or a6.digest(old_file) != proof["stream_sha256"]:
        raise ValueError("Reference or source changed")
    tag = f"{case}-history" if version==1 else case
    path = STATE / f"{tag}.stream"
    if action == "encode":
        a6.atomic_data(path, encode(src, old_file.read_bytes(), version))
    elif action == "verify":
        rec = decode(path.read_bytes())
        if rec.dtype != src.dtype or not np.array_equal(rec, src):
            raise ValueError("Voxel verification failed")
        old_parts = unpack(old_file.read_bytes())[1]
        parts = unpack(path.read_bytes())[1]
        if old_parts[:2] != parts[:2]:
            raise ValueError("Anchor or prior changed")
        added = 0
        for old_part, part in zip(old_parts[2:], parts[2:]):
            left, right = codec.Reader(old_part), codec.Reader(part)
            if any(bytes(left.packet()) != bytes(right.packet()) for _ in range(5)):
                raise ValueError("Frozen fine-stage side data changed")
            if version == 0:
                added += 4 + len(right.packet())
        a6.write(OUT / f"{tag}.json", dict(case=case, voxels=src.size, exact=True, old_bytes=old_file.stat().st_size,
                 new_bytes=path.stat().st_size, added_side_bytes=added, stream_sha256=a6.digest(path),
                 old_sha256=proof["stream_sha256"], voxel_sha256=hash_array(rec)))
    else:
        raise ValueError(action)
    print(action, case, old_file.stat().st_size, path.stat().st_size, flush=True)


if __name__ == "__main__":
    a6.impl.vc.pilot.initialize()
    action, *args = sys.argv[1:]
    if action in ("encode-file", "history-encode-file"):
        with Path(args[1]).open("xb") as out:
            out.write(encode(np.load(args[0], allow_pickle=False), version=int(action.startswith("history-"))))
    elif action == "decode-file":
        with Path(args[1]).open("xb") as out:
            np.save(out, decode(Path(args[0]).read_bytes()), allow_pickle=False)
    else:
        for case in args:
            benchmark(action.removeprefix("history-"), case, int(action.startswith("history-")))
