"""Replace only the raw even-even Coronal anchor and verify both fine packets."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct

from mrnet_refinement import HEADER, a6, codec, np, prior_table, unpack, directional_planes
from mrnet_lattice import ZIP, UNZIP, native, cdf_for, hash_array, refine_encode, prior_bytes
from mrnet_texture_scale import decode_plane, encode_plane
from mrnet_cdf_fit import adjust, Fit
from mrnet_path_study import source, DEV, CHECK
from evaluate_external import jpegxl, jpegxl_decode

WORK = Path(__file__).resolve().parent
STATE = WORK / "mrnet-anchor"
OUT = WORK.parent / "outputs/mrnet-anchor"
MAGIC = b"MLMRAN01"
MODES = ("raster", "jxl")
FEATURES = 28
SCALE_GROUPS = 252
SHAPE = (128, 128)


@lru_cache(1)
def core():
    lib = ct.CDLL(str(STATE / "mrnet_anchor_raster.dll"))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.extract.argtypes = [ptr, ptr, integer, integer, integer, ptr, ptr, ptr]
    lib.extract.restype = None
    lib.raster.argtypes = [integer, ptr, ptr, integer, integer, integer, ptr, ptr, ptr, ptr,
                           ptr, ptr, ptr, integer]
    return lib


def previous(volume, z):
    return volume[z-1].ctypes.data if z else None


def fit_coefficients(volume):
    xs, ys, gs = [], [], []
    for z, img in enumerate(volume):
        x = np.empty((*img.shape, FEATURES), "i2")
        med = np.empty_like(img)
        grp = np.empty_like(img)
        core().extract(img.ctypes.data, previous(volume, z), int(z>0), *img.shape,
                       x.ctypes.data, med.ctypes.data, grp.ctypes.data)
        i = np.flatnonzero(img)[::2]
        xs.append(x.reshape(-1, FEATURES)[i])
        ys.append(img.ravel()[i].astype("i2") - med.ravel()[i])
        gs.append(grp.ravel()[i])
    x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
    co = np.zeros((36, FEATURES), "<i2")
    for idx in range(36):
        rows = g == idx
        if rows.sum() < 2*FEATURES:
            continue
        a = x[rows].astype("f8")
        v = y[rows]
        ridge = np.eye(FEATURES) * (.02 * len(v) + 10)
        w = np.ones(len(v))
        for _ in range(3):
            aw = a.T*w
            beta = np.linalg.solve(aw@a+ridge, aw@v)
            err = abs(v-a@beta)
            w = np.minimum(1, (np.median(err)+1.5)/np.maximum(.01, err))
        co[idx] = np.rint(256*beta).clip(-4096,4096)
    return co


def fit_scales(keys, values, centers):
    count = np.bincount(keys, minlength=SCALE_GROUPS).reshape(7,6,6)
    total = np.bincount(keys, weights=np.abs(values-centers), minlength=SCALE_GROUPS).reshape(7,6,6)
    broad = (total.sum(axis=1, keepdims=True)+12)/(count.sum(axis=1, keepdims=True)+2)
    local = (total + 24*broad)/(count+24)
    return np.rint(4*np.log2(2*local.clip(.5,None))).clip(0,35).astype("u1").ravel()


def pack_anchor(anchor, prior):
    volume = np.ascontiguousarray(anchor.swapaxes(1,2))
    co = fit_coefficients(volume)
    mask = volume != 0
    pieces = []
    for z, img in enumerate(volume):
        center = np.empty_like(img)
        key = np.empty(img.shape, "u2")
        rc = core().raster(0, img.ctypes.data, previous(volume,z), int(z>0), *img.shape,
                           co.ctypes.data, None, center.ctypes.data, key.ctypes.data, None, None, None, 0)
        if rc:
            raise RuntimeError(f"Native feature replay failed ({rc})")
        m = mask[z]
        pieces.append((key[m], img[m].astype("i4"), center[m].astype("i4")))
    scale = fit_scales(*(np.concatenate(v) for v in zip(*pieces)))
    fit = Fit()
    for z,(key,y,p) in enumerate(pieces):
        fit.add(cdf_for(prior[z]),scale[key],p,y)
    calib = fit.finish()
    packets = [ZIP.compress(co.tobytes()), codec.mask_pack(mask), ZIP.compress(scale.tobytes()), ZIP.compress(calib)]
    for z,(key,y,p) in enumerate(pieces):
        s = scale[key]
        table = adjust(cdf_for(prior[z]),calib)
        low = table[s,p,y-1]
        freq = table[s,p,y] - low
        buf = np.empty(3*len(y)+16, "u1")
        start = native().pack_symbols(len(y),low.ctypes.data,freq.ctypes.data,buf.ctypes.data,len(buf))
        if start < 0:
            raise RuntimeError("Anchor rANS encoder failed")
        packets.append(buf[start:].tobytes())
    return b"".join(codec.PACK(p) for p in packets)


def recover_anchor(payload, prior):
    volume = np.empty((len(prior),*SHAPE), "u1")
    reader = codec.Reader(payload)
    def array(dtype, n):
        raw = UNZIP.decompress(bytes(reader.packet()), max_output_size=np.dtype(dtype).itemsize*n)
        a = np.frombuffer(raw, dtype)
        if len(a) != n:
            raise ValueError("Invalid anchor parameter table")
        return a
    co = array("<i2",36*FEATURES)
    mask = np.ascontiguousarray(codec.mask_unpack(bytes(reader.packet()),volume.shape),"u1")
    scale = array("u1",SCALE_GROUPS)
    if scale.max() > 35:
        raise ValueError("Invalid anchor scale")
    calib = array("i1",36*22).tobytes()
    for z, img in enumerate(volume):
        data = np.frombuffer(reader.packet(),"u1")
        cdf = adjust(cdf_for(prior[z]),calib)
        rc = core().raster(1,img.ctypes.data,previous(volume,z),int(z>0),*img.shape,co.ctypes.data,
                           mask[z].ctypes.data,None,None,scale.ctypes.data,cdf.ctypes.data,data.ctypes.data,len(data))
        if rc:
            raise ValueError(f"Anchor decoding failed on slice {z} ({rc})")
    if reader.at != len(reader.b):
        raise ValueError("Trailing anchor bytes")
    return np.ascontiguousarray(volume.swapaxes(1,2))


def encode(src, mode, old=None):
    if src.ndim!=3 or not len(src) or src.shape[1:]!=(256,256) or src.dtype!=np.uint8:
        raise ValueError("Expected a Coronal uint8 volume")
    if old is None:
        raw = prior_bytes(src)
        prior = np.frombuffer(raw,"u1").reshape(len(src),255)
        tables = [cdf_for(p) for p in prior]
        parts = [ZIP.compress(raw), b""]
        for plane in directional_planes(src):
            known,target = (np.ascontiguousarray(plane[:,:,k::2]) for k in (0,1))
            reference = refine_encode(known,target,prior,True,tables=tables)
            parts.append(encode_plane(known,target,prior,tables,reference,True))
    else:
        head, parts = unpack(old)
        if head[:2] != (b"MLMRRF01", 4) or tuple(head[2:]) != src.shape:
            raise ValueError("Unexpected baseline")
    anchor = np.ascontiguousarray(src[:,::2,::2])
    if mode == "jxl":
        from evaluate_external import a6 as jxl_a6
        import imagecodecs
        frames = [imagecodecs.jpegxl_encode(plane,lossless=True,bitspersample=8,numthreads=1) for plane in anchor]
        pilot = jxl_a6.impl.vc.pilot
        parts[1] = b"".join([pilot.JXL_HEADER.pack(b"JXL08LS1",len(frames)),
                             *(pilot.JXL_LENGTH.pack(len(frame)) for frame in frames),*frames])
    else:
        parts[1] = pack_anchor(anchor, prior_table(parts[0],len(src)))
    return HEADER.pack(MAGIC,MODES.index(mode),*src.shape) + b"".join(codec.PACK(p) for p in parts)


def decode(data):
    (magic,mode,d,h,w),parts = unpack(data)
    if magic != MAGIC or mode >= len(MODES) or not d or (h,w) != (256,256):
        raise ValueError("Invalid Coronal stream")
    prior = prior_table(parts[0],d)
    grid = jpegxl_decode(parts[1]) if MODES[mode]=="jxl" else recover_anchor(parts[1],prior)
    if grid.dtype != np.uint8 or grid.shape != (d,*SHAPE):
        raise ValueError("Invalid recovered anchor")
    tables = [cdf_for(p) for p in prior]
    for packet in parts[2:]:
        grid = decode_plane(np.ascontiguousarray(grid.swapaxes(1,2)),packet,prior,tables,True)
    return grid


def run(action,mode,case):
    if case not in DEV + CHECK:
        raise ValueError("Case outside the development and training-domain panels")
    old_path = WORK/"mrnet-refinement"/case/"scale-mask.stream"
    proof = a6.read(OUT.parent/"mrnet-coronal-refinement"/f"{case}-scale-mask.json")
    src = source(case)
    if a6.digest(old_path)!=proof["stream_sha256"] or hash_array(src)!=proof["voxel_sha256"]:
        raise ValueError("Case or frozen reference changed")
    old = old_path.read_bytes()
    path = STATE/f"{case}-{mode}.stream"
    if action=="encode":
        a6.atomic_data(path, encode(src,mode,old))
    else:
        data = path.read_bytes()
        rec = decode(data)
        if rec.dtype!=src.dtype or not np.array_equal(rec,src):
            raise ValueError("Lossless voxel check failed")
        head, parts = unpack(data)
        _,base = unpack(old)
        if head[1]!=MODES.index(mode) or base[0]!=parts[0] or base[2:]!=parts[2:]:
            raise ValueError("Public protocol or unchanged packets differ")
        if len(data)-len(old)!=len(parts[1])-len(base[1]):
            raise ValueError("Byte ledger mismatch")
        a6.write(OUT/f"{case}-{mode}.json",dict(case=case,mode=mode,voxels=src.size,exact=True,
                baseline_bytes=len(old),candidate_bytes=len(data),baseline_anchor=len(base[1]),candidate_anchor=len(parts[1]),
                source_sha256=proof["voxel_sha256"],baseline_sha256=proof["stream_sha256"],stream_sha256=a6.digest(path)))
    print(action,case,mode,len(old),path.stat().st_size,flush=True)


if __name__=="__main__":
    import sys
    a6.impl.vc.pilot.initialize()
    op,*args = sys.argv[1:]
    if op=="encode-file":
        mode,inp,out=args
        with Path(out).open("xb") as f: f.write(encode(np.load(inp,allow_pickle=False),mode))
    elif op=="decode-file":
        inp,out=args
        with Path(out).open("xb") as f: np.save(f,decode(Path(inp).read_bytes()),allow_pickle=False)
    else:
        mode,*cases=args
        if op not in ("encode","verify") or mode not in MODES:
            raise ValueError("Incorrect benchmark operation or mode")
        for case in cases: run(op,mode,case)
