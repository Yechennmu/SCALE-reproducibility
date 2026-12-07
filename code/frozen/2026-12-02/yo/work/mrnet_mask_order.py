"""Lossless foreground mask with decoder-known spatial ordering and subset ranks."""
from bisect import bisect_right
from functools import lru_cache
from math import comb
from mrnet_lattice import np, codec, ZIP, UNZIP

BLOCK=256


def permutation(known):
    k=known.astype("i2")
    pad=np.pad(k,((0,0),(1,1),(1,2)),mode="edge")
    right=pad[:,1:-1,2:-1]
    near=[pad[:,:-2,1:-2],pad[:,2:,1:-2],pad[:,:-2,2:-1],pad[:,2:,2:-1]]
    edges=(0,1,2,4,8,16)
    a=np.searchsorted(edges,np.minimum(k,right))
    b=np.searchsorted(edges,np.maximum(k,right))
    c=np.searchsorted((0,1,3,8),np.min(near,axis=0))
    d=np.searchsorted((0,2,6),np.max(near,axis=0))
    return np.argsort((((a*7+b)*5+c)*4+d).ravel(),kind="stable")


@lru_cache(1)
def combinations():
    return [tuple(comb(i,j) for i in range(BLOCK+1)) for j in range(BLOCK//2+1)]


def ranked(bits):
    book=combinations()
    counts=[]
    payload=bytearray()
    accumulator=0
    fill=0
    for start in range(0,len(bits),BLOCK):
        block=bits[start:start+BLOCK]
        ones=int(np.count_nonzero(block))
        counts.append(ones)
        minority=min(ones,len(block)-ones)
        if not minority: continue
        positions=np.flatnonzero(block if ones<=len(block)//2 else ~block)
        rank=sum(book[j][pos] for j,pos in enumerate(positions,1))
        width=(book[minority][len(block)]-1).bit_length()
        accumulator|=rank<<fill
        fill+=width
        while fill>=8:
            payload.append(accumulator&255)
            accumulator>>=8
            fill-=8
    if fill: payload.append(accumulator)
    return codec.PACK(ZIP.compress(np.asarray(counts,"<u2").tobytes()))+payload


def unrank(data,length):
    r=codec.Reader(data)
    nb=(length+BLOCK-1)//BLOCK
    counts=np.frombuffer(UNZIP.decompress(bytes(r.packet()),max_output_size=2*nb),"<u2")
    if len(counts)!=nb: raise ValueError("Wrong number of mask blocks")
    payload=r.b[r.at:]
    book=combinations()
    out=np.empty(length,bool)
    accumulator=fill=offset=0
    for j,total_ones in enumerate(counts):
        block=out[j*BLOCK:(j+1)*BLOCK]
        n=len(block); ones=int(total_ones)
        if ones>n: raise ValueError("Mask occupancy out of range")
        is_ones=ones<=n//2
        block.fill(not is_ones)
        k=min(ones,n-ones)
        if not k: continue
        choices=book[k][n]
        width=(choices-1).bit_length()
        while fill<width:
            if offset>=len(payload): raise ValueError("Truncated mask rank")
            accumulator|=int(payload[offset])<<fill
            offset+=1
            fill+=8
        rank=accumulator&((1<<width)-1)
        if rank>=choices: raise ValueError("Mask rank out of range")
        accumulator>>=width
        fill-=width
        limit=n
        for t in range(k,0,-1):
            pos=bisect_right(book[t],rank,t-1,limit)-1
            block[pos]=is_ones
            rank-=book[t][pos]
            limit=pos
    if offset!=len(payload) or accumulator: raise ValueError("Trailing mask bits")
    return out


def encode(mask,known,raw):
    bits=mask.ravel()[permutation(known)]
    candidates=[raw,ZIP.compress(np.packbits(bits,bitorder="little").tobytes()),ranked(bits)]
    mode=min(range(len(candidates)),key=lambda i:len(candidates[i]))
    return bytes([mode])+candidates[mode]


def decode(data,known):
    mode=data[0]; body=data[1:]
    if mode==0: return codec.mask_unpack(body,known.shape)
    if mode==1:
        expected=(known.size+7)//8
        payload=UNZIP.decompress(body,max_output_size=expected)
        if len(payload)!=expected: raise ValueError("Wrong sorted mask size")
        bits=np.unpackbits(np.frombuffer(payload,"u1"),bitorder="little",count=known.size)
    elif mode==2: bits=unrank(body,known.size)
    else: raise ValueError("Unknown foreground mask format")
    mask=np.empty(known.size,bool)
    mask[permutation(known)]=bits
    return mask.reshape(known.shape)
