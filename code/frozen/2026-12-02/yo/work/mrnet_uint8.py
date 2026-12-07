"""MRNet Coronal A6 experiment. All coding side information travels in the stream."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
from struct import Struct
import sys
from zipfile import ZipFile

from replay_entropy import a6, codec, profile, np, hash_array
from evaluate_external import ARCHIVES, load_volume
from scipy.ndimage import gaussian_filter1d
import zstandard as zstd

HERE = Path(__file__).resolve().parent
DIR = HERE / "mrnet-uint8"
OUT = HERE.parent / "outputs/mrnet-coronal-3461"
MAGIC = b"MLMRU801"
HEADER = Struct("<8sB3HI")
DEV = ["0017", "0685"]
CHECK = ["0501", "0282", "0086", "0578"]
EDGES = [10, 48, 112]
PRESETS = {"original": 0, "grouped": 1, "spatial": 2}


@lru_cache(None)
def native():
    dll = ct.CDLL(str(DIR / "mrnet_ans.dll"))
    ptr = ct.c_void_p
    dll.pack_symbols.argtypes = [ct.c_int, ptr, ptr, ptr, ct.c_int]
    dll.unpack_frame.argtypes = [ptr, ct.c_int, ct.c_int, ptr, ptr, ptr, ct.c_int,
                                 ptr, ptr, ptr, ptr, ptr]
    return dll


def prior_bytes(source):
    hist = np.stack([np.bincount(plane.ravel(), minlength=256) for plane in source])
    # Divide out the slow intensity trend already represented by the predictor.
    smooth = gaussian_filter1d(hist[:, 1:].astype(float), 3, axis=1, mode="nearest")
    ratio = (hist[:, 1:]+.5)/(smooth+.5)
    return np.rint(np.sqrt(ratio)*42).clip(0, 255).astype("u1").tobytes()


@lru_cache(1)
def kernel():
    # Quarter-octave scale bins. Integer-only Student-t shaped frequency kernel.
    width = np.array([int(round(8*2**(i/4))) for i in range(36)], dtype="i8")[:, None]
    dist = np.arange(256, dtype="i8")[None, :] * 16
    square = (width*5//2)**2
    factor = (65536*square)//(square+dist**2)
    return ((factor*factor//65536)*factor//4096)+1


def cdf_for(prior):
    dist = abs(np.arange(256)[:, None] - np.arange(1, 256))
    weights = kernel()[:, dist] * prior.astype("i8")**2
    cumulative = np.cumsum(weights, axis=2)
    total = cumulative[:, :, -1:]
    if np.any(total == 0):
        raise ValueError("Invalid all-zero intensity prior")
    rows = np.zeros((36, 256, 256), dtype="u2")
    rows[:, :, 1:] = (cumulative*(32768-255)//total) + np.arange(1, 256)
    return rows


def grid(mask, settings):
    for level, _, stage, positions in codec.vc.flat._layout(mask.shape[1:], settings["levels"])[1]:
        local = mask[:, ::1<<level, ::1<<level]
        for z in codec.vc.slice_order(len(mask), settings["spacing"]):
            pos = positions[local[z][tuple(positions.T)]]
            if len(pos):
                tile_width = (local.shape[2]+15)//16
                tile_count = tile_width*((local.shape[1]+15)//16)
                yield z, tile_count, (pos[:, 0]//16)*tile_width + pos[:, 1]//16, level, stage, pos


def context(p, x):
    local = x[:, 4:8]
    gradient = local.max(1)-local.min(1)
    return (6*np.searchsorted([4, 9, 20, 45, 90, 160], p) +
            np.searchsorted([2, 5, 11, 24, 53], gradient))


def fit_scale(error, group, tile, ntile):
    # Estimate a conditional absolute deviation, then adjust it for each spatial tile.
    ng = 42
    count = np.bincount(group, minlength=ng)
    mean = (np.bincount(group, weights=error, minlength=ng) + 8*error.mean())/(count+8)
    scale = np.rint(4*np.log2(2*mean.clip(.5, None))).clip(0,35).astype("u1")
    ratio = error / (.5*2**(scale[group].astype(float)/4))
    count = np.bincount(tile, minlength=ntile)
    relative = (np.bincount(tile, weights=ratio, minlength=ntile) + 12)/(count+12)
    offset = np.rint(4*np.log2(relative)).clip(-16,16).astype("i1")
    return scale.tobytes() + offset.tobytes()


class Frames:
    def __init__(self, mask, settings, priors, spatial=False, source=None):
        self.order = grid(mask, settings)
        self.priors = np.frombuffer(priors, "u1").reshape(len(mask), 255)
        self.tables = {}
        self.spatial = spatial
        self.source = source
        self.plane = None

    def inputs(self, p, x):
        z, ntile, tile, level, stage, pos = next(self.order)
        if z not in self.tables:
            self.tables[z] = cdf_for(self.priors[z])
        extra = None
        if self.spatial and len(p) >= 2048:
            from mrnet_spatial import design
            plane = self.plane if self.source is None else self.source[z,::1<<level,::1<<level]
            extra = design(plane, pos, stage, p)
        return self.tables[z], ntile, tile, context(p, x), extra

    @staticmethod
    def scales(side, group, tile):
        levels = np.frombuffer(side, "u1", 42)
        offsets = np.frombuffer(side, "i1", offset=42)
        return (levels[group].astype("i2")+offsets[tile]).clip(0,35).astype("u1")

    def encode(self, state, p, x, idx, coef, y, k, detail):
        table, ntile, tile, group, extra = self.inputs(p,x)
        estimate = codec.corrected(p,x,idx,coef)
        coefficients = b""
        if extra is not None:
            from mrnet_spatial import fit, correct
            coefficients = fit(extra, p, y-estimate)
            estimate = estimate + correct(extra,p,coefficients)
        estimate = estimate.clip(0,255)
        err = abs(y-estimate)
        side = fit_scale(err, group, tile, ntile)
        scale = self.scales(side, group, tile)
        if np.any((y < 1) | (y > 255)):
            raise ValueError("Active voxel outside the uint8 foreground")
        low = table[scale,estimate,y-1]
        freq = table[scale,estimate,y]-low
        buf = np.empty(3*len(y)+16,"u1")
        start = native().pack_symbols(len(y),low.ctypes.data,freq.ctypes.data,buf.ctypes.data,len(buf))
        if start < 0:
            raise ValueError("rANS encoding failed")
        return coefficients + side + buf[start:].tobytes(), estimate, None

    def decode(self, state, payload, p, x, idx, coef, neighbors, k, detail):
        table, ntile, tile, group, extra = self.inputs(p,x)
        shift = None
        if extra is not None:
            from mrnet_spatial import correct, coefficient_bytes
            size = coefficient_bytes(extra)
            shift = correct(extra,p,payload[:size])
            payload = payload[size:]
        nside = 42+ntile
        scale = self.scales(payload[:nside],group,tile)
        data = np.frombuffer(payload[nside:],"u1")
        idx, dot, _ = codec.raster_components(p,x,idx,coef)
        if shift is not None:
            dot = dot + 128*shift.astype("i8")
        y = np.empty(len(p),"i4")
        status = native().unpack_frame(data.ctypes.data,len(data),len(p),p.ctypes.data,
                     dot.ctypes.data,coef.ctypes.data,coef.shape[1],idx.ctypes.data,
                     neighbors.ctypes.data,scale.ctypes.data,table.ctypes.data,y.ctypes.data)
        if status:
            raise ValueError(f"rANS decoding failed ({status})")
        return y


@contextmanager
def install(frames):
    old = codec.encode_frame, codec.decode_frame
    original_inputs = codec.frame_inputs
    def observe_inputs(net, volume, z, *args):
        frames.plane = volume[z]
        return original_inputs(net,volume,z,*args)
    if frames.spatial and frames.source is None:
        codec.frame_inputs = observe_inputs
    codec.encode_frame, codec.decode_frame = frames.encode, frames.decode
    try:
        yield
        if next(frames.order, None) is not None:
            raise ValueError("Phase schedule incomplete")
    finally:
        codec.encode_frame, codec.decode_frame = old
        codec.frame_inputs = original_inputs


def make_preset(mode):
    preset = profile("M0")
    if mode == 1:
        preset["settings"]["edges"] = EDGES.copy()
    elif mode not in (0, 2):
        raise ValueError("Unknown statistical predictor")
    return preset


def encode(source, mode):
    if source.ndim != 3 or source.dtype != np.uint8 or source.shape[1:] != (256,256):
        raise ValueError("Expected a native MRNet uint8 Coronal stack")
    preset = make_preset(mode)
    mask = source != 0
    priors = prior_bytes(source)
    packed = zstd.ZstdCompressor(level=9).compress(priors)
    predictor = codec.Predictor(preset["config"], "coronal", "cuda", {}, mask, preset=preset)
    with install(Frames(mask, preset["settings"], priors, mode==2, source)):
        body, *_ = codec.encode(source.astype("<i2"), predictor, "coronal")
    return HEADER.pack(MAGIC,mode,*source.shape,len(packed)) + packed + body


def decode(data):
    magic, mode, depth, height, width, size = HEADER.unpack_from(data)
    if magic != MAGIC or not depth or (height,width) != (256,256):
        raise ValueError("Invalid MRNet Coronal stream header")
    split = HEADER.size+size
    priors = zstd.ZstdDecompressor().decompress(data[HEADER.size:split], max_output_size=depth*255)
    preset = make_preset(mode)
    body = data[split:]
    if not body.startswith(codec.MAGIC):
        raise ValueError("Missing A6 body")
    top = codec.Reader(body[len(codec.MAGIC):])
    shape = (depth,height,width)
    mask = codec.mask_unpack(bytes(top.packet()),shape)
    with install(Frames(mask, preset["settings"], priors, mode==2)):
        restored,_ = codec.decode(body,"cuda",{},presets={"mrnet":preset},expected_stream=("mrnet","coronal"))
    if restored.shape != shape or restored.min() < 0 or restored.max() > 255:
        raise ValueError("Reconstructed values exceed stream geometry or uint8 range")
    return restored.astype("u1")


def load(case):
    if not (case in DEV or case in CHECK):
        raise ValueError("Case outside the fixed development and training-domain panels")
    with ZipFile(ARCHIVES["mrnet"]) as archive:
        return load_volume(archive, {"dataset":"mrnet","member":f"coronal/{case}.npy"})[0]


def main():
    op, mode, *cases = sys.argv[1:]
    a6.impl.vc.pilot.initialize()
    if op == "decode-file":
        source_path, destination = Path(mode), Path(cases[0])
        restored = decode(source_path.read_bytes())
        with destination.open("xb") as output:
            np.save(output,restored,allow_pickle=False)
        return
    if op == "encode-file":
        source_path, destination = map(Path,cases)
        stream = encode(np.load(source_path,allow_pickle=False),PRESETS[mode])
        with destination.open("xb") as output:
            output.write(stream)
        return
    for case in cases:
        path = DIR / f"{case}-{mode}.stream"
        if op == "encode":
            data = encode(load(case), PRESETS[mode])
            a6.atomic_data(path,data)
            print("encoded",case,mode,len(data),flush=True)
        elif op == "verify":
            data = path.read_bytes()
            restored = decode(data)
            source = load(case)
            if source.dtype != restored.dtype or not np.array_equal(source,restored):
                raise ValueError(f"Lossless verification failed for {case}")
            proof = dict(case=case,mode=mode,shape=list(source.shape),dtype=source.dtype.str,
                         voxels=source.size,bytes=len(data),bpv=8*len(data)/source.size,
                         voxel_sha256=hash_array(restored),stream_sha256=codec.sha_bytes(data),exact=True)
            OUT.mkdir(exist_ok=True, parents=True)
            a6.write(OUT / f"{case}-{mode}.json",proof)
            print("verified",case,proof["bpv"],flush=True)
        else:
            raise ValueError(op)


if __name__ == "__main__":
    main()
