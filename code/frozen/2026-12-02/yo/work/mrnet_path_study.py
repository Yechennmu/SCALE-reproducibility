"""Matched single-level spatial decomposition experiment on MRNet Coronal."""
from mrnet_lattice import (a6, codec, np, cdf_for, anchor_encode, anchor_decode,
                           prior_bytes, refine_encode, refine_decode, ZIP, UNZIP, hash_array)
from evaluate_external import ARCHIVES, load_volume
from pathlib import Path
from struct import Struct
from time import perf_counter
from zipfile import ZipFile
from functools import lru_cache
import argparse
import json

WORK=Path(__file__).resolve().parent
OUT=WORK.parent/"outputs/mrnet-path-study"
SCRATCH=WORK/"mrnet-path-study"
DEV=("0017","0685")
CHECK=("0501","0282","0086","0578","0481","0116")
ROUTES=("isotropic","rows","columns")
ANCHOR=(0,0)
FIRST={"isotropic":(1,1),"rows":(1,0),"columns":(0,1)}
ALL=((1,1),(1,0),(0,1))
HEADER=Struct("<8sB3H")
MAGIC=b"MLPATH01"
DIRECTIONS=((1,0),(0,1),(1,1),(1,-1),(3,0),(0,3),(2,1),(2,-1),(1,2),(1,-2),
            (3,1),(3,-1),(1,3),(1,-3))


def source(case):
    if case not in DEV+CHECK: raise ValueError("Case outside frozen in-domain panel")
    with ZipFile(ARCHIVES["mrnet"]) as archive:
        return load_volume(archive,{"dataset":"mrnet","member":f"coronal/{case}.npy"})[0]


def phases(route):
    first=FIRST[route]
    return (first,*(k for k in ALL if k!=first))


class Predictor:
    """Build a parity-aware symmetric stencil using only permitted phase arrays."""
    def __init__(self,available,target):
        self.available=available
        self.target=target
        self.depth=len(available[ANCHOR])

    def pairs(self,z,directions):
        # Replicate each known subgrid's edge, preserving its parity on the full lattice.
        rows,cols=self.target
        padded={}
        result=[]
        h,w=self.available[ANCHOR].shape[1:]
        for dr,dc in directions:
            key=((rows+dr)%2,(cols+dc)%2)
            if key not in self.available:
                result.append(None)
                continue
            if key not in padded:
                padded[key]=np.pad(self.available[key][z].astype("i4"),2,mode="edge")
            p=padded[key]
            y,x=2+(rows-dr)//2,2+(cols-dc)//2
            left=p[y:y+h,x:x+w]
            y,x=2+(rows+dr)//2,2+(cols+dc)//2
            right=p[y:y+h,x:x+w]
            result.append(((left+right+1)//2, right-left))
        return result

    @lru_cache(maxsize=4)
    def local(self,z):
        pairs=self.pairs(z,DIRECTIONS[:4])
        total=0
        weights=0
        gradients=[]
        for i,pair in enumerate(pairs):
            if pair is None: continue
            mid,diff=pair
            g=abs(diff)
            weight=(32768 if i<2 else 16384)//(6+g)
            total=total+mid*weight
            weights=weights+weight
            gradients.append(g)
        center=(total+weights//2)//weights
        rough=sum(gradients)//len(gradients)
        return center,rough

    def features(self,known,z):
        center,rough=self.local(z)
        x=[np.ones_like(center)]
        zero=np.zeros_like(center)
        for pair in self.pairs(z,DIRECTIONS):
            if pair is None: x.extend((zero,zero))
            else: x.extend((pair[0]-center,pair[1]))
        for k in (max(0,z-1),min(self.depth-1,z+1)):
            x.append(self.local(k)[0]-center)
        anchor=self.available[ANCHOR][z].astype("i4")
        padded=np.pad(anchor,1,mode="edge")
        gy=abs(padded[2:,1:-1]-padded[:-2,1:-1])
        gx=abs(padded[1:-1,2:]-padded[1:-1,:-2])
        orient=(gx*2>gy).astype("i4")+(gx>gy*2)
        group=(np.searchsorted([8,35,110],center)*9+3*np.searchsorted([6,23],rough)+orient).astype("u1")
        return center,np.stack(x,axis=-1),group,rough


def split(grid,key):
    y,x=key
    return np.ascontiguousarray(grid[:,y::2,x::2])


def choose(anchor):
    # Rehearse all paths one level coarser, subsampling z identically. Integer
    # bit-length of the folded interpolation error is a deterministic proxy.
    small=anchor[::3]
    if small.shape[1]%2 or small.shape[2]%2: raise ValueError("Anchor must have even spatial size")
    scores={}
    for route in ROUTES:
        refs={ANCHOR:split(small,ANCHOR)}
        score=0
        for i,key in enumerate(phases(route)):
            target=split(small,key)
            predictor=Predictor(refs.copy(),key)
            for z in range(len(target)):
                diff=abs(target[z].astype("i4")-predictor.local(z)[0])
                # Table indexed by native 8-bit errors, independent of floating-point implementation.
                score+=int(PROXY[diff].sum())
            if i==0: refs[key]=target
        scores[route]=score
    return min(ROUTES,key=scores.get),scores


PROXY=np.array([int(1+2*i).bit_length() for i in range(256)],dtype="i4")


def prepare(case):
    src=source(case)
    anchor=split(src,ANCHOR)
    prior=prior_bytes(src)
    stored=ZIP.compress(prior)
    path=SCRATCH/case
    path.mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    body=anchor_encode(anchor,prior)
    seconds=perf_counter()-start
    a6.atomic_data(path/"common.bin",codec.PACK(stored)+codec.PACK(body))
    start=perf_counter()
    selected,scores=choose(anchor)
    a6.write(path/"anchor.json",dict(source=hash_array(src),shape=list(src.shape),anchor=hash_array(anchor),
          choice=selected,proxy_scores=scores,proxy_seconds=perf_counter()-start,anchor_encode_seconds=seconds,
          common_sha256=codec.sha_bytes((path/"common.bin").read_bytes())))


def read_parts(r,shape):
    prior=UNZIP.decompress(bytes(r.packet()),max_output_size=255*shape[0])
    return np.frombuffer(prior,"u1").reshape(shape[0],255),bytes(r.packet())


def encode_all(case):
    if not (SCRATCH/case/"anchor.json").exists(): prepare(case)
    src=source(case)
    path=SCRATCH/case
    common=(path/"common.bin").read_bytes()
    meta=a6.read(path/"anchor.json")
    if meta["source"]!=hash_array(src) or meta["common_sha256"]!=codec.sha_bytes(common): raise ValueError(case)
    priors,_=read_parts(codec.Reader(common),src.shape)
    tic=perf_counter()
    tables=[cdf_for(p) for p in priors]
    tables_seconds=perf_counter()-tic
    enc={}
    for mode,route in enumerate(ROUTES):
        start=perf_counter()
        data=[HEADER.pack(MAGIC,mode,*src.shape),common]
        refs={ANCHOR:split(src,ANCHOR)}
        for i,key in enumerate(phases(route)):
            target=split(src,key)
            model=Predictor(refs.copy(),key)
            part=refine_encode(refs[ANCHOR],target,priors,True,features=model.features,tables=tables)
            data.append(codec.PACK(part))
            if i==0: refs[key]=target
        stream=b"".join(data)
        a6.atomic_data(path/(route+".stream"),stream)
        enc[route]=dict(bytes=len(stream),refinement_seconds=perf_counter()-start,sha256=codec.sha_bytes(stream))
        print("encoded",case,route,len(stream),flush=True)
    # A shared one-byte experiment mode is present for every arm. The searched
    # format additionally writes one byte for the selected path.
    searched=min(ROUTES,key=lambda route:enc[route]["bytes"])
    for name,key,mode in (("implicit",meta["choice"],3),("search",searched,4)):
        selected=(path/(key+".stream")).read_bytes()
        signal=bytes([ROUTES.index(key)]) if mode==4 else b""
        data=HEADER.pack(MAGIC,mode,*src.shape)+signal+selected[HEADER.size:]
        a6.atomic_data(path/(name+".stream"),data)
        enc[name]=dict(bytes=len(data),route=key,sha256=codec.sha_bytes(data))
    a6.write(path/"encode.json",dict(results=enc,cdf_build_seconds=tables_seconds))


def decode(stream):
    start=perf_counter()
    magic,mode,d,h,w=HEADER.unpack_from(stream)
    if magic!=MAGIC or not d or (h,w)!=(256,256) or mode>4: raise ValueError("Invalid path study stream")
    offset=HEADER.size
    if mode==4:
        route=ROUTES[stream[offset]]
        offset+=1
    r=codec.Reader(stream[offset:])
    priors,ast=read_parts(r,(d,h,w))
    anchor=anchor_decode(ast,(d,h//2,w//2),priors.tobytes())
    if mode==3: route,_=choose(anchor)
    elif mode!=4: route=ROUTES[mode]
    tables=[cdf_for(p) for p in priors]
    refs={ANCHOR:anchor}
    restored=np.empty((d,h,w),"u1")
    restored[:,::2,::2]=anchor
    for i,key in enumerate(phases(route)):
        model=Predictor(refs.copy(),key)
        target=refine_decode(anchor,bytes(r.packet()),priors,True,features=model.features,tables=tables,detail_only=True)
        restored[:,key[0]::2,key[1]::2]=target
        if i==0: refs[key]=target
    if r.at!=len(r.b): raise ValueError("Trailing data")
    return restored,route,perf_counter()-start


def verify(case):
    root=SCRATCH/case
    enc=a6.read(root/"encode.json")["results"]
    proofs={}
    for tag in (*ROUTES,"implicit","search"):
        stream=(root/(tag+".stream")).read_bytes()
        rec,route,seconds=decode(stream)
        src=source(case)
        if rec.dtype!=src.dtype or not np.array_equal(rec,src) or route!=enc[tag].get("route",tag):
            raise ValueError(f"Independent decode failed for {case}/{tag}")
        if enc[tag]["sha256"]!=codec.sha_bytes(stream): raise ValueError("Stream identity mismatch")
        proofs[tag]=dict(bytes=len(stream),stream_sha256=codec.sha_bytes(stream),
            voxel_sha256=hash_array(rec),route=route,decode_seconds=seconds,exact=True)
        print("verified",case,tag,flush=True)
    a6.write(OUT/(case+".json"),dict(case=case,voxels=src.size,shape=list(src.shape),proofs=proofs,
            anchor=a6.read(root/"anchor.json"),encoding=a6.read(root/"encode.json")))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["encode","verify","decode-file"])
    parser.add_argument("items",nargs="+")
    args=parser.parse_args()
    a6.impl.vc.pilot.initialize()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=="decode-file":
        arr,_,_=decode(Path(args.items[0]).read_bytes())
        with Path(args.items[1]).open("xb") as f: np.save(f,arr,allow_pickle=False)
        return
    for case in args.items:
        if args.action=="encode": encode_all(case)
        else: verify(case)


if __name__=="__main__": main()
