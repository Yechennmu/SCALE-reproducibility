"""A matched trial of causal prediction-error feedback for the last column pass."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys

from mrnet_anchor_study import (
    MAGIC as ANCHOR_MAGIC, STATE as ANCHOR_STATE, OUT as ANCHOR_OUT,
    encode as encode_anchor_volume, recover_anchor,
)
from mrnet_integer_cdf import read_side, frame_inputs
from mrnet_lattice import a6, codec, np, ZIP, UNZIP, native, cdf_for, hash_array, predicted
from mrnet_refinement import HEADER, prior_table, unpack
from mrnet_cdf_fit import adjust
from mrnet_texture_scale import decode_plane
from mrnet_path_study import DEV, CHECK, source

WORK = Path(__file__).resolve().parent
STATE = WORK / "mrnet-column"
OUT = WORK.parent / "outputs/mrnet-column"
MAGIC = b"MLMRCOL1"
WIDTH = 26


@lru_cache(1)
def scanner():
    lib = ct.CDLL(str(STATE / "mrnet_column.dll"))
    lib.scan.argtypes = [ct.c_int]*3 + [ct.c_void_p]*16 + [ct.c_int]
    lib.scan.restype = ct.c_int
    return lib.scan


def scan(op, known, obs, base, group, c2, prev_error, prev_innov, innovation,
         *, co=None, x=None, center=None, band=None, mask=None, scales=None, table=None, packet=None):
    arrays = (known, obs, base, group, c2, prev_error, prev_innov, innovation,
              co, x, center, band, mask, scales, table, packet)
    if not all(a is None or a.flags.c_contiguous for a in arrays):
        raise ValueError("Noncontiguous native buffer")
    pointers = [None if a is None else a.ctypes.data for a in arrays]
    rc = scanner()(op, *known.shape, *pointers, 0 if packet is None else len(packet))
    if rc:
        raise ValueError(f"Column scan failed ({rc})")


def pack(table, scales, centers, values):
    low = table[scales, centers, values-1]
    freq = table[scales, centers, values] - low
    buf = np.empty(3*len(values)+16, "u1")
    start = native().pack_symbols(len(values),low.ctypes.data,freq.ctypes.data,buf.ctypes.data,len(buf))
    if start < 0:
        raise ValueError("Column rANS encoder failed")
    return buf[start:].tobytes()


def coefficients(samples):
    xs, ys, groups, indexes = (np.concatenate(v) for v in zip(*samples))
    co = np.zeros((36, WIDTH), "<i2")
    for g in range(36):
        use = groups == g
        if use.sum() < 2*WIDTH:
            continue
        x, y = xs[use].astype("f8"), ys[use]
        sigma = 1.0 + .5*2.0**(indexes[use].astype(float)/4)
        weights = 1/sigma**2
        ridge = np.eye(WIDTH)*(3.0+.02*weights.sum())
        w = weights
        for _ in range(3):
            xt = x.T*w
            beta = np.linalg.solve(xt@x+ridge,xt@y)
            w = weights / np.maximum(1.0,abs(y-x@beta)/sigma)
        co[g] = np.rint(beta*256).clip(-4096,4096)
    return co


def new_column(known,target,old,prior):
    reader = codec.Reader(old)
    side = [bytes(reader.packet()) for _ in range(5)]
    c1,c2,mask,model,calibration,tile,stride,offsets = read_side(side, known)
    if not np.array_equal(mask, target!=0):
        raise ValueError("Support mismatch")
    frames, samples = [], []
    prev_error = np.zeros(known.shape[1:], "i4")
    prev_innov = np.zeros(known.shape[1:], "i2")
    for z,obs in enumerate(target):
        base,group,scales = frame_inputs(known,z,c1,model,tile,stride,offsets)
        center = np.empty_like(obs)
        band = np.empty_like(obs)
        x = np.empty((*obs.shape,WIDTH),"i2")
        innovation = np.empty_like(prev_innov)
        scan(0,known[z],obs,base,group,c2,prev_error,prev_innov,innovation,x=x,center=center,band=band)
        m = mask[z].astype(bool)
        index = np.take_along_axis(scales,band[...,None],axis=2)[...,0][m]
        rows = (x[m],center[m].astype("i4"),group[m],index,obs[m].astype("i4"))
        features,mu,g,ss,y = rows
        samples.append((features[::2],(y-mu)[::2],g[::2],ss[::2]))
        table = adjust(cdf_for(prior[z]),calibration)
        if pack(table,ss,mu,y)!=bytes(reader.packet()):
            raise ValueError(f"Baseline symbol replay differs at slice {z}")
        frames.append(rows)
        prev_error,prev_innov = obs-base,innovation
    if reader.at!=len(reader.b):
        raise ValueError("Trailing baseline bytes")
    co = coefficients(samples)
    packed_co = ZIP.compress(co.tobytes())
    packets = [*side,packed_co]
    old_abs = new_abs = count = 0
    for z,(x,mu,g,ss,y) in enumerate(frames):
        center = predicted(mu,x.astype("i4"),g,co)
        packets.append(pack(adjust(cdf_for(prior[z]),calibration),ss,center,y))
        old_abs += int(abs(y-mu).sum())
        new_abs += int(abs(y-center).sum())
        count += len(y)
    metrics = dict(extra_coef_bytes=4+len(packed_co),old_abs=old_abs,new_abs=new_abs,nonzero=count)
    return b"".join(codec.PACK(p) for p in packets),metrics


def restore_column(known,payload,prior):
    reader = codec.Reader(payload)
    side = [bytes(reader.packet()) for _ in range(5)]
    c1,c2,mask,model,calibration,tile,stride,offsets = read_side(side, known)
    co = np.frombuffer(UNZIP.decompress(bytes(reader.packet()),max_output_size=2*36*WIDTH),"<i2").reshape(36,WIDTH)
    result = np.empty_like(known)
    prev_error = np.zeros(known.shape[1:],"i4")
    prev_innov = np.zeros(known.shape[1:],"i2")
    for z,obs in enumerate(result):
        base,group,scales = frame_inputs(known,z,c1,model,tile,stride,offsets)
        innovation = np.empty_like(prev_innov)
        raw = np.frombuffer(reader.packet(),"u1")
        scan(2,known[z],obs,base,group,c2,prev_error,prev_innov,innovation,co=co,mask=mask[z],
             scales=scales,table=adjust(cdf_for(prior[z]),calibration),packet=raw)
        prev_error,prev_innov = obs-base,innovation
    if reader.at!=len(reader.b):
        raise ValueError("Trailing column data")
    full = np.empty((*known.shape[:2],2*known.shape[2]),"u1")
    full[:,:,::2],full[:,:,1::2] = known,result
    return full


def encode(src, reference=None):
    if reference is None:
        reference = encode_anchor_volume(src,"raster")
    head,packets = unpack(reference)
    if head[:2]!=(ANCHOR_MAGIC,0) or head[2:]!=src.shape:
        raise ValueError("Reference mode or shape mismatch")
    known,target = (np.ascontiguousarray(src[:,:,i::2]) for i in (0,1))
    prior = prior_table(packets[0],len(src))
    packets[3],metrics = new_column(known,target,packets[3],prior)
    return HEADER.pack(MAGIC,0,*src.shape)+b"".join(codec.PACK(p) for p in packets),metrics


def decode(stream):
    (magic,version,d,h,w),parts = unpack(stream)
    if magic!=MAGIC or version!=0 or not d or (h,w)!=(256,256):
        raise ValueError("Unknown column stream")
    prior = prior_table(parts[0],d)
    grid = recover_anchor(parts[1],prior)
    half = decode_plane(np.ascontiguousarray(grid.swapaxes(1,2)),parts[2],prior,[cdf_for(p) for p in prior],True)
    return restore_column(np.ascontiguousarray(half.swapaxes(1,2)),parts[3],prior)


def benchmark(action,case):
    if case not in DEV+CHECK:
        raise ValueError("Case outside development and check panels")
    src = source(case)
    base_file = ANCHOR_STATE/f"{case}-raster.stream"
    base_proof = a6.read(ANCHOR_OUT/f"{case}-raster.json")
    if a6.digest(base_file)!=base_proof["stream_sha256"] or hash_array(src)!=base_proof["source_sha256"]:
        raise ValueError("Case or reference differs")
    path = STATE/f"{case}.stream"
    journal = STATE/f"{case}-encoding.json"
    old = base_file.read_bytes()
    if action=="encode":
        data,metrics = encode(src,old)
        a6.atomic_data(path,data)
        a6.write(journal,dict(**metrics,stream_sha256=a6.digest(path)))
    elif action=="verify":
        data = path.read_bytes()
        metrics = a6.read(journal)
        res = decode(data)
        if a6.digest(path)!=metrics["stream_sha256"] or res.dtype!=src.dtype or not np.array_equal(res,src):
            raise ValueError("Candidate identity or voxel mismatch")
        _,p = unpack(old)
        _,q = unpack(data)
        l,r = codec.Reader(p[3]),codec.Reader(q[3])
        if p[:3]!=q[:3] or any(bytes(l.packet())!=bytes(r.packet()) for _ in range(5)):
            raise ValueError("An out-of-scope packet changed")
        if metrics["extra_coef_bytes"]!=4+len(r.packet()) or len(data)-len(old)!=len(q[3])-len(p[3]):
            raise ValueError("Column ledger differs")
        a6.write(OUT/f"{case}.json",dict(case=case,voxels=src.size,old_bytes=len(old),new_bytes=len(data),
                  old_column=len(p[3]),new_column=len(q[3]),baseline_sha256=base_proof["stream_sha256"],
                  voxel_sha256=hash_array(res),exact=True,**metrics))
    print(action,case,len(old),len(data),flush=True)


if __name__=="__main__":
    a6.impl.vc.pilot.initialize()
    op,*args = sys.argv[1:]
    if op=="encode-file":
        with Path(args[1]).open("xb") as f: f.write(encode(np.load(args[0],allow_pickle=False))[0])
    elif op=="decode-file":
        with Path(args[1]).open("xb") as f: np.save(f,decode(Path(args[0]).read_bytes()),allow_pickle=False)
    else:
        for case in args: benchmark(op,case)
