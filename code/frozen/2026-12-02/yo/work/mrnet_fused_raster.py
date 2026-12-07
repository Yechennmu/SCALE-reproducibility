"""Matched tests of a single directional refinement and a full-volume raster."""
from pathlib import Path
import sys

from mrnet_anchor_study import (
    MAGIC as OLD_MAGIC, STATE as BASE_STATE, OUT as BASE_OUT, FEATURES, SCALE_GROUPS,
    a6, codec, np, pack_anchor, previous, core, prior_bytes, cdf_for, hash_array,
    UNZIP, ZIP, HEADER, prior_table, unpack, refine_encode, encode_plane, decode_plane,
)
from mrnet_cdf_fit import adjust
from mrnet_path_study import DEV, CHECK, source

WORK = Path(__file__).resolve().parent
STATE = WORK / "mrnet-fused"
OUT = WORK.parent / "outputs/mrnet-fused"
MAGIC = b"MLMRFS01"
MODES = ("even-columns", "full-raster")


def parse(stream):
    (magic,mode,d,h,w) = HEADER.unpack_from(stream)
    if magic != MAGIC or mode >= len(MODES) or d == 0 or (h,w) != (256,256):
        raise ValueError("Invalid Coronal stream")
    reader = codec.Reader(stream[HEADER.size:])
    packets = [bytes(reader.packet()) for _ in range(3 if mode == 0 else 2)]
    if reader.at != len(reader.b):
        raise ValueError("Trailing Coronal data")
    return MODES[mode], d, packets


def raster_decode(payload, prior, spatial_shape):
    h,w = spatial_shape
    volume = np.empty((len(prior),w,h), "u1")
    reader = codec.Reader(payload)
    def array(dtype, n):
        raw = UNZIP.decompress(bytes(reader.packet()), max_output_size=np.dtype(dtype).itemsize*n)
        a = np.frombuffer(raw, dtype)
        if len(a) != n:
            raise ValueError("Raster parameter size differs")
        return a
    co = array("<i2",36*FEATURES)
    mask = np.ascontiguousarray(codec.mask_unpack(bytes(reader.packet()),volume.shape),"u1")
    scale = array("u1",SCALE_GROUPS)
    if scale.max() > 35:
        raise ValueError("Unsupported scale")
    calibration = array("i1",36*22).tobytes()
    for z,img in enumerate(volume):
        raw = np.frombuffer(reader.packet(),"u1")
        table = adjust(cdf_for(prior[z]),calibration)
        rc = core().raster(1,img.ctypes.data,previous(volume,z),int(z>0),*img.shape,co.ctypes.data,
                           mask[z].ctypes.data,None,None,scale.ctypes.data,table.ctypes.data,raw.ctypes.data,len(raw))
        if rc:
            raise ValueError(f"Raster decoder failed on slice {z} ({rc})")
    if reader.at != len(reader.b):
        raise ValueError("Trailing raster bytes")
    return np.ascontiguousarray(volume.swapaxes(1,2))


def encode(src,mode,reference=None):
    if src.ndim!=3 or not len(src) or src.shape[1:]!=(256,256) or src.dtype!=np.uint8:
        raise ValueError("Expected uint8 Coronal input")
    if mode not in MODES:
        raise ValueError("Unsupported raster mode")
    old = None
    if reference is not None:
        head,old = unpack(reference)
        if head[:2]!=(OLD_MAGIC,0) or tuple(head[2:])!=src.shape:
            raise ValueError("Mismatched reference")
    stored = old[0] if old is not None else ZIP.compress(prior_bytes(src))
    prior = prior_table(stored,len(src))
    grid = np.ascontiguousarray(src[:,:,::2]) if mode==MODES[0] else src
    packets = [stored,pack_anchor(grid,prior)]
    if mode==MODES[0]:
        if old is None:
            target = np.ascontiguousarray(src[:,:,1::2])
            tables = [cdf_for(p) for p in prior]
            raw = refine_encode(grid,target,prior,True,tables=tables)
            detail = encode_plane(grid,target,prior,tables,raw,True)
        else:
            detail = old[3]
        packets.append(detail)
    return HEADER.pack(MAGIC,MODES.index(mode),*src.shape)+b"".join(codec.PACK(p) for p in packets)


def decode(stream):
    mode,depth,packets = parse(stream)
    prior = prior_table(packets[0],depth)
    if mode==MODES[1]:
        return raster_decode(packets[1],prior,(256,256))
    half = raster_decode(packets[1],prior,(256,128))
    return decode_plane(half,packets[2],prior,[cdf_for(p) for p in prior],True)


def benchmark(action,mode,case):
    if case not in DEV+CHECK:
        raise ValueError("Case outside the predeclared panels")
    src = source(case)
    base = BASE_STATE/f"{case}-raster.stream"
    proof = a6.read(BASE_OUT/f"{case}-raster.json")
    if not proof["exact"] or proof["stream_sha256"]!=a6.digest(base) or hash_array(src)!=proof["source_sha256"]:
        raise ValueError("Frozen reference differs")
    path = STATE/f"{case}-{mode}.stream"
    reference = base.read_bytes()
    if action=="encode":
        a6.atomic_data(path,encode(src,mode,reference))
    elif action=="verify":
        data = path.read_bytes()
        rec = decode(data)
        actual_mode,_,parts = parse(data)
        _,old = unpack(reference)
        if actual_mode!=mode or parts[0]!=old[0] or (mode==MODES[0] and parts[2]!=old[3]):
            raise ValueError("Packet identity mismatch")
        if rec.dtype!=src.dtype or not np.array_equal(rec,src):
            raise ValueError("Voxel mismatch")
        a6.write(OUT/f"{case}-{mode}.json",dict(case=case,mode=mode,voxels=src.size,exact=True,
                 old_bytes=len(reference),new_bytes=len(data),old_parts=list(map(len,old)),new_parts=list(map(len,parts)),
                 baseline_sha256=proof["stream_sha256"],stream_sha256=a6.digest(path),voxel_sha256=hash_array(rec)))
    else:
        raise ValueError(action)
    print(action,case,mode,len(reference),path.stat().st_size,flush=True)


if __name__=="__main__":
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
        for case in cases: benchmark(op,mode,case)
