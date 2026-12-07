"""Complete the matched two-order comparison in the previous directional codec."""
from mrnet_path_study import OUT, SCRATCH, DEV, CHECK, source
from mrnet_lattice import (HEADER, SCRATCH as PREVIOUS, encode, decode, a6,
                           np, codec, hash_array)
from time import perf_counter
import sys


def common(data):
    r=codec.Reader(data[HEADER.size:])
    return bytes(r.packet()),bytes(r.packet())


def run(action,case):
    src=source(case)
    folder=SCRATCH/"directional"
    folder.mkdir(parents=True,exist_ok=True)
    dst=folder/(case+"-columns.stream")
    rows=(PREVIOUS/(case+"-rows-cdf.stream")).read_bytes()
    if action=="encode":
        tic=perf_counter()
        cols=encode(src,"cols-cdf")
        if common(cols)!=common(rows): raise ValueError("Nonidentical anchor or intensity prior")
        a6.atomic_data(dst,cols)
        a6.write(folder/(case+"-time.json"),{"encode_seconds":perf_counter()-tic})
    elif action=="verify":
        cols=dst.read_bytes()
        rec=decode(cols)
        digest=hash_array(src)
        old=a6.read(OUT.parent/"mrnet-coronal-lattice"/(case+"-rows-cdf.json"))
        if not (rec.dtype==src.dtype and np.array_equal(src,rec) and old["exact"]
                and old["voxel_sha256"]==digest and old["stream_sha256"]==codec.sha_bytes(rows)):
            raise ValueError("Independent directional reconstruction failed")
        d=dict(case=case,rows=len(rows),columns=len(cols),cols_sha256=codec.sha_bytes(cols),
               rows_sha256=codec.sha_bytes(rows),source_sha256=digest,voxels=src.size,exact=True,
               common_sha256=[codec.sha_bytes(x) for x in common(cols)])
        a6.write(OUT/(case+"-directional.json"),d)
    else: raise ValueError(action)
    print(action,case,flush=True)


if __name__=="__main__":
    a6.impl.vc.pilot.initialize()
    for case in DEV+CHECK: run(sys.argv[1],case)
