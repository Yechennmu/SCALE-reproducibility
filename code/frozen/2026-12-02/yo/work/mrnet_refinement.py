"""MRNet Coronal refinement experiments, with an immutable reference bitstream."""
from mrnet_lattice import (HEADER, ZIP, UNZIP, anchor_encode, anchor_decode, refine_encode,
                           refine_decode, a6, codec, np, cdf_for, hash_array)
from pathlib import Path
from time import perf_counter
import sys

WORK=Path(__file__).resolve().parent
OLD=WORK/"mrnet-lattice"
SCRATCH=WORK/"mrnet-refinement"
OUT=WORK.parent/"outputs/mrnet-coronal-refinement"
FROZEN=OUT.parent/"mrnet-coronal-lattice"
MAGIC=b"MLMRRF01"
MODES=("baseline","coarse","scale","both","scale-mask")


def unpack(stream):
    header=HEADER.unpack_from(stream)
    r=codec.Reader(stream[HEADER.size:])
    parts=[bytes(r.packet()) for _ in range(4)]
    if r.at!=len(r.b): raise ValueError("Trailing volume bytes")
    return header,parts


def frozen(case):
    proof=a6.read(FROZEN/f"{case}-rows-cdf.json")
    data=(OLD/f"{case}-rows-cdf.stream").read_bytes()
    if not proof["exact"] or proof["stream_sha256"]!=codec.sha_bytes(data):
        raise ValueError("Frozen reference stream differs")
    return data,proof


def prior_table(stored,depth):
    raw=UNZIP.decompress(stored,max_output_size=255*depth)
    return np.frombuffer(raw,"u1").reshape(depth,255)


def directional_planes(grid):
    yield np.ascontiguousarray(grid[:,:,::2].swapaxes(1,2))
    yield np.ascontiguousarray(grid)


def encode_anchor(grid,prior,tables):
    anchor=np.ascontiguousarray(grid[:,::2,::2])
    parts=[anchor_encode(anchor,prior.tobytes())]
    for plane in directional_planes(grid):
        parts.append(refine_encode(np.ascontiguousarray(plane[:,:,::2]),
                     np.ascontiguousarray(plane[:,:,1::2]),prior,True,tables=tables))
    return b"".join(codec.PACK(part) for part in parts)


def decode_anchor(data,shape,prior,tables):
    d,h,w=shape
    r=codec.Reader(data)
    quarter=anchor_decode(bytes(r.packet()),(d,h//2,w//2),prior.tobytes())
    first=refine_decode(np.ascontiguousarray(quarter.swapaxes(1,2)),bytes(r.packet()),prior,True,tables=tables)
    grid=refine_decode(np.ascontiguousarray(first.swapaxes(1,2)),bytes(r.packet()),prior,True,tables=tables)
    if r.at!=len(r.b): raise ValueError("Trailing coarse scale payload")
    return grid


def coarse_part(src,prior,tables):
    return encode_anchor(np.ascontiguousarray(src[:,::2,::2]),prior,tables)


def scale_parts(src,prior,tables,old_parts,ordered_mask=False):
    from mrnet_texture_scale import encode_plane
    return [encode_plane(np.ascontiguousarray(plane[:,:,::2]),np.ascontiguousarray(plane[:,:,1::2]),
                         prior,tables,old,ordered_mask)
            for plane,old in zip(directional_planes(src),old_parts,strict=True)]


def combine(shape,parts,mode):
    return HEADER.pack(MAGIC,mode,*shape)+b"".join(codec.PACK(p) for p in parts)


def encode(src,mode,reference=None):
    from mrnet_lattice import encode as original_encode
    if not (src.dtype==np.uint8 and src.ndim==3 and src.shape[1:]==(256,256)):
        raise ValueError("Expected an MRNet uint8 volume")
    if mode not in (1,2,3,4): raise ValueError("Unknown mode")
    if reference is None: reference=original_encode(src,"rows-cdf")
    _,parts=unpack(reference)
    prior=prior_table(parts[0],len(src))
    tables=[cdf_for(p) for p in prior]
    if mode&1: parts[1]=coarse_part(src,prior,tables)
    if mode in (2,3,4): parts[2:]=scale_parts(src,prior,tables,parts[2:],mode==4)
    return combine(src.shape,parts,mode)


def decode(data):
    head,parts=unpack(data)
    magic,mode,d,h,w=head
    if magic!=MAGIC or mode not in (1,2,3,4) or not d or (h,w)!=(256,256):
        raise ValueError("Invalid refinement stream")
    prior=prior_table(parts[0],d)
    tables=[cdf_for(p) for p in prior]
    shape=(d,h//2,w//2)
    if mode&1:
        grid=decode_anchor(parts[1],shape,prior,tables)
    else:
        grid=anchor_decode(parts[1],shape,prior.tobytes())
    for part in parts[2:]:
        known=np.ascontiguousarray(grid.swapaxes(1,2))
        if mode in (2,3,4):
            from mrnet_texture_scale import decode_plane
            grid=decode_plane(known,part,prior,tables,mode==4)
        else:
            grid=refine_decode(known,part,prior,True,tables=tables)
    return grid


def benchmark(action,case,tag):
    from mrnet_path_study import source
    root=SCRATCH/case
    root.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    base,proof=frozen(case)
    old_header,parts=unpack(base)
    shape=old_header[2:]
    prior=prior_table(parts[0],shape[0])
    path=root/f"{tag}.stream"
    mode=MODES.index(tag)
    if action=="encode":
        src=source(case)
        if hash_array(src)!=proof["voxel_sha256"]: raise ValueError("Wrong source")
        start=perf_counter()
        if mode==3 and (root/"coarse.stream").exists() and (root/"scale.stream").exists():
            parts[1]=unpack((root/"coarse.stream").read_bytes())[1][1]
            parts[2:]=unpack((root/"scale.stream").read_bytes())[1][2:]
            data=combine(shape,parts,mode)
        else:
            data=encode(src,mode,base)
        a6.atomic_data(path,data)
        print("encoded",case,tag,len(data),round(perf_counter()-start,1),flush=True)
    elif action=="verify":
        data=path.read_bytes()
        rec=decode(data)
        expected=source(case)
        if rec.dtype!=expected.dtype or not np.array_equal(rec,expected):
            raise ValueError(f"Independent {tag} reconstruction failed for {case}")
        head,new=unpack(data)
        if head[1]!=mode or list(head[2:])!=proof["shape"] or new[0]!=parts[0]:
            raise ValueError("Header or slice prior mismatch")
        if (not mode&1 and new[1]!=parts[1]) or (mode==1 and new[2:]!=parts[2:]):
            raise ValueError("Payload outside intervention changed")
        a6.write(OUT/f"{case}-{tag}.json",dict(case=case,mode=tag,shape=list(rec.shape),dtype=rec.dtype.str,
                 exact=True,voxels=rec.size,bytes=len(data),baseline_bytes=len(base),bpv=8*len(data)/rec.size,
                 stream_sha256=codec.sha_bytes(data),baseline_sha256=proof["stream_sha256"],
                 voxel_sha256=hash_array(rec),packet_bytes=list(map(len,new)),baseline_packet_bytes=list(map(len,parts))))
        print("verified",case,tag,round(8*len(data)/rec.size,6),flush=True)
    else: raise ValueError(action)


if __name__=="__main__":
    a6.impl.vc.pilot.initialize()
    op,*args=sys.argv[1:]
    if op=="encode-file":
        mode,src,dest=args
        data=encode(np.load(src,allow_pickle=False),MODES.index(mode))
        with Path(dest).open("xb") as f: f.write(data)
    elif op=="decode-file":
        src,dest=args
        rec=decode(Path(src).read_bytes())
        with Path(dest).open("xb") as f: np.save(f,rec,allow_pickle=False)
    else:
        tag,*cases=args
        for case in cases: benchmark(op,case,tag)
