"""Paired E0-E4 checkerboard placement and decoding-schedule experiments."""
from mrnet_path_study import CHECK, ANCHOR, ALL, Predictor, source, split
from mrnet_lattice import (HEADER, ZIP, UNZIP, a6, np, codec, anchor_encode, anchor_decode,
                           cdf_for, prior_bytes, fit_regression, sample, causal, predicted,
                           NCLASS, tile_ids, native, library, hash_array)
from mrnet_refinement import unpack, prior_table
from mrnet_texture_scale import texture, fit_model, quantized_scales, fit_offsets, scales
from mrnet_cdf_fit import Fit, adjust, NBIN, NCTX
import mrnet_mask_order as support
from pathlib import Path
from dataclasses import dataclass
from time import perf_counter
import sys

WORK=Path(__file__).resolve().parent
OUT=WORK.parent/"outputs/mrnet-checker3d"
SCRATCH=WORK/"mrnet-checker3d"
MAGIC=b"ML3DCHK1"
MODES=("E0","E1","E2","E3","E4")


def schedule(d,mode):
    alternating=mode in (1,3,4)
    sequence=((z,p) for p in range(2) for z in range(d)) if mode>=2 else (
              (z,p) for z in range(d) for p in range(2))
    for z,p in sequence:
        keys=[k for k in ALL if (k[0]+k[1]+(z if alternating else 0))%2==p]
        yield z,p,keys


def guide_grids(anchor):
    padded=np.pad(anchor.astype("i4"),((0,0),(0,1),(0,1)),mode="edge")
    a=padded[:,:-1,:-1]
    right=padded[:,:-1,1:]
    down=padded[:,1:,:-1]
    return {(0,1):((a+right+1)//2).astype("u1"),
            (1,0):((a+down+1)//2).astype("u1"),
            (1,1):((a+right+down+padded[:,1:,1:]+2)//4).astype("u1")}


def shift(a,y,x):
    h,w=a.shape
    pad=np.pad(a,1,mode="edge")
    return pad[1+y:1+y+h,1+x:1+x+w]


class State:
    def __init__(self,anchor):
        self.anchor=anchor
        self.guide=guide_grids(anchor)
        self.grid={k:np.empty_like(anchor) for k in ALL}
        self.grid[ANCHOR]=anchor
        self.ready={k:np.zeros(len(anchor),bool) for k in ALL}
        self.ready[ANCHOR]=np.ones(len(anchor),bool)
        self.stats=[dict(events=0,n=0,zprev=0,znext=0,interior=0,both_z=0,six=0) for _ in range(2)]

    def commit(self,z,results):
        for key,pixels in results:
            if self.ready[key][z]: raise ValueError("Duplicate voxel write")
            self.grid[key][z]=pixels
            self.ready[key][z]=True

    def finish(self):
        if any(not np.all(values) for values in self.ready.values()): raise ValueError("Missing voxels")
        d,h,w=self.anchor.shape
        volume=np.empty((d,2*h,2*w),"u1")
        for (y,x),values in self.grid.items(): volume[:,y::2,x::2]=values
        return volume

    def frame(self,z,p,key,special):
        if self.ready[key][z]: raise ValueError("Target already reconstructed")
        # Predictor receives only the reconstructed subgrids of this slice.
        refs={k:v[z:z+1] for k,v in self.grid.items() if self.ready[k][z]}
        xy=Predictor(refs,key)
        center,x,g,rough=xy.features(None,0)
        depth,h,w=self.anchor.shape
        guide=self.guide[key][z].astype("i4")
        axial=[]
        known=[]
        neighbors=[]
        for dz in (-1,1):
            zp=z+dz
            ok=0<=zp<depth and self.ready[key][zp]
            known.append(bool(ok))
            gp=self.guide[key][min(max(zp,0),depth-1)].astype("i4")
            plane=self.grid[key][zp].astype("i4") if ok else gp
            axial.append(plane-center)
            neighbors.append((gp,plane,ok))
        # Replace the two single-slice dummy Z columns with actual available
        # cross-slice predictors. A missing direct value uses anchor interpolation.
        x[:,:,-2]=axial[0]
        x[:,:,-1]=axial[1]
        prev=neighbors[0][1]-neighbors[0][0]
        if special:
            extra=[]
            for gp,plane,ok in neighbors:
                if not ok:
                    extra.extend([np.zeros_like(guide)]*3)
                    continue
                detail=plane-gp
                diff=abs(guide-gp)
                best_cost=np.full_like(guide,100000)
                best=np.zeros_like(guide)
                # Match a 5-point anchor patch within one coarse-grid step. Only
                # a completed neighbor subgrid supplies its intensity details.
                for dy,dx in ((0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
                    delta=abs(guide-shift(gp,dy,dx))
                    cost=2*delta+sum(shift(delta,r,c) for r,c in ((0,-1),(0,1),(-1,0),(1,0)))+3*(abs(dy)+abs(dx))
                    use=cost<best_cost
                    best=np.where(use,shift(detail,dy,dx),best)
                    best_cost=np.minimum(best_cost,cost)
                extra.extend((detail,best,np.where(diff<=8,detail,0)))
            x=np.concatenate((x,np.stack(extra,axis=-1)),axis=-1)
        stat=self.stats[p]
        stat["events"]+=1
        stat["n"]+=h*w
        stat["zprev"]+=known[0]*h*w
        stat["znext"]+=known[1]*h*w
        # At either row parity there are h-1 positions with two in-bounds
        # row neighbors; the analogous count in the other axis is w-1.
        interior=(h-1)*(w-1) if 0<z<depth-1 else 0
        has_xy=self.ready[(1-key[0],key[1])][z] and self.ready[(key[0],1-key[1])][z]
        stat["interior"]+=interior
        stat["both_z"]+=int(all(known))*interior
        stat["six"]+=int(all(known) and has_xy)*interior
        return center,x,g,rough,np.ascontiguousarray(prev,"i4")


@dataclass
class Frame:
    z:int
    key:tuple
    y:object
    center:object
    x:object
    group:object
    rough:object
    prev:object


def phase_encode(frames,guide,tables):
    width=frames[0].x.shape[2]
    masks=np.stack([f.y!=0 for f in frames])
    guides=np.stack([guide[f.key][f.z] for f in frames])
    mask_packet=support.encode(masks,guides,codec.mask_pack(masks))
    c1=fit_regression([sample(f.x,f.y-f.center,f.group,f.rough,m) for f,m in zip(frames,masks)],width)
    ar_data=[]
    for f in frames:
        base=predicted(f.center,f.x.astype("i4"),f.group,c1)
        ar,band=causal(f.y-base,f.prev)
        ar_data.append((base,ar,band))
    c2=fit_regression([sample(ar,f.y-base,f.group,f.rough,m)
                       for f,m,(base,ar,_) in zip(frames,masks,ar_data)],8)
    training=[]
    cache=[]
    for f,m,(base,ar,band) in zip(frames,masks,ar_data):
        mu=predicted(base,ar,f.group,c2)
        t=texture(guide[f.key],f.z,base)
        err=abs(f.y-mu)
        idx=np.flatnonzero(m)[::4]
        training.append((t.reshape(-1,t.shape[-1])[idx],err.ravel()[idx],band.ravel()[idx]))
        cache.append((base,mu,band,t,err))
    model=fit_model(training)
    tile=tile_ids(masks.shape[1:])
    counts=Fit()
    offsets=[]
    symbols=[]
    sum_abs=0
    for f,m,(base,mu,band,t,err) in zip(frames,masks,cache):
        q=quantized_scales(t,model)
        side=fit_offsets(q,base,band,tile,err,m)
        offsets.append(side)
        q=scales(q,base,tile,side)
        ss=np.take_along_axis(q,band[...,None],axis=2)[...,0][m]
        observed=f.y[m].astype("i4")
        pred=mu[m]
        counts.add(tables[f.z],ss,pred,observed)
        symbols.append((ss,pred,observed))
        sum_abs+=int(err[m].sum())
    calibration=counts.finish()
    params=[ZIP.compress(c1.tobytes()+c2.tobytes()),mask_packet,ZIP.compress(model.tobytes()),
            ZIP.compress(calibration),ZIP.compress(b"".join(offsets))]
    packets={}
    current_z=-1
    for f,(ss,pred,y) in zip(frames,symbols):
        if f.z!=current_z:
            table=adjust(tables[f.z],calibration)
            current_z=f.z
        low=table[ss,pred,y-1]
        freq=table[ss,pred,y]-low
        buf=np.empty(3*len(y)+16,"u1")
        start=native().pack_symbols(len(y),low.ctypes.data,freq.ctypes.data,buf.ctypes.data,len(buf))
        if start<0: raise ValueError("rANS encoding failed")
        packets[(f.z,f.key)]=codec.PACK(buf[start:].tobytes())
    header=b"".join(codec.PACK(v) for v in params)
    return codec.PACK(header),packets,dict(nonzero=int(masks.sum()),sum_abs=sum_abs)


def encode(src,mode,common):
    if src.dtype!=np.uint8 or src.ndim!=3 or src.shape[1:]!=(256,256): raise ValueError("Bad MRNet shape or dtype")
    anchor=split(src,ANCHOR)
    stored,anchor_stream=common
    priors=prior_table(stored,len(src))
    tables=[cdf_for(p) for p in priors]
    state=State(anchor)
    groups=[[],[]]
    events=[]
    for z,p,keys in schedule(len(src),mode):
        batch=[]
        for key in keys:
            center,x,g,rough,prev=state.frame(z,p,key,mode==4 and p==1)
            y=np.ascontiguousarray(src[z,key[0]::2,key[1]::2])
            groups[p].append(Frame(z,key,y,center,x.astype("i2"),g,rough,prev))
            events.append((z,p,key))
            batch.append((key,y))
        state.commit(z,batch)
    if not np.array_equal(state.finish(),src): raise ValueError("Encoder did not cover the whole volume")
    common_body=codec.PACK(stored)+codec.PACK(anchor_stream)
    parts=[HEADER.pack(MAGIC,mode,*src.shape),common_body]
    common_bytes=sum(map(len,parts))
    packets=[]
    ledger=[]
    for p,frames in enumerate(groups):
        header,blocks,metrics=phase_encode(frames,state.guide,tables)
        parts.append(header)
        packets.append(blocks)
        payload_size=sum(map(len,blocks.values()))
        ledger.append(dict(**state.stats[p],**metrics,side_bytes=len(header),packet_bytes=payload_size,
                           bytes=len(header)+payload_size))
    parts.extend(packets[p][(z,key)] for z,p,key in events)
    data=b"".join(parts)
    if len(data)!=common_bytes+sum(r["bytes"] for r in ledger): raise ValueError("Incomplete byte ledger")
    return data,dict(common_bytes=common_bytes,phase=ledger)


class PhaseDecoder:
    def __init__(self,header,events,guide,tables):
        r=codec.Reader(header)
        self.coefficients=UNZIP.decompress(bytes(r.packet()))
        guides=np.stack([guide[k][z] for z,k in events])
        self.masks=np.ascontiguousarray(support.decode(bytes(r.packet()),guides),"u1")
        self.model=np.frombuffer(UNZIP.decompress(bytes(r.packet()),max_output_size=150),"<i2").reshape(5,15)
        self.calibration=UNZIP.decompress(bytes(r.packet()),max_output_size=NCTX*NBIN)
        self.tile=tile_ids(guides.shape[1:])
        self.stride=int(8+self.tile.max()+1)
        self.meta=UNZIP.decompress(bytes(r.packet()),max_output_size=len(events)*self.stride)
        if len(self.meta)!=len(events)*self.stride or r.at!=len(r.b): raise ValueError("Bad phase header")
        self.events=events
        self.index=0
        self.guide=guide
        self.tables=tables
        self.current_z=-1

    def read(self,state,z,p,key,packet,special):
        i=self.index
        if self.events[i]!=(z,key): raise ValueError("Wrong scheduling")
        self.index+=1
        center,x,g,_,prev=state.frame(z,p,key,special)
        width=x.shape[-1]
        co=np.frombuffer(self.coefficients,"<i2")
        c1=co[:NCLASS*width].reshape(NCLASS,width)
        c2=co[NCLASS*width:].reshape(NCLASS,8)
        base=predicted(center,x,g,c1)
        q=quantized_scales(texture(self.guide[key],z,base),self.model)
        ss=scales(q,base,self.tile,self.meta[i*self.stride:(i+1)*self.stride])
        if z!=self.current_z:
            self.table=adjust(self.tables[z],self.calibration)
            self.current_z=z
        data=np.frombuffer(packet,"u1")
        y=np.empty(base.shape,"u1")
        status=library().refine(data.ctypes.data,len(data),*base.shape,
               *[a.ctypes.data for a in (self.masks[i],base,g,c2,prev,ss,self.table,y)])
        if status: raise ValueError(f"rANS decoder failed {status}")
        return y


def decode(data):
    magic,mode,d,h,w=HEADER.unpack_from(data)
    if magic!=MAGIC or mode>=len(MODES) or not d or (h,w)!=(256,256): raise ValueError("Invalid header")
    r=codec.Reader(data[HEADER.size:])
    priors=prior_table(bytes(r.packet()),d)
    anchor=anchor_decode(bytes(r.packet()),(d,h//2,w//2),priors.tobytes())
    state=State(anchor)
    tables=[cdf_for(q) for q in priors]
    orders=[[],[]]
    for z,p,keys in schedule(d,mode): orders[p].extend((z,k) for k in keys)
    phases=[PhaseDecoder(bytes(r.packet()),ev,state.guide,tables) for ev in orders]
    for z,p,keys in schedule(d,mode):
        batch=[(k,phases[p].read(state,z,p,k,r.packet(),mode==4 and p==1)) for k in keys]
        state.commit(z,batch)
    if r.at!=len(r.b) or any(v.index!=len(v.events) for v in phases): raise ValueError("Incomplete decode")
    return state.finish(),state.stats


def common_from_source(src):
    raw=prior_bytes(src)
    return ZIP.compress(raw),anchor_encode(split(src,ANCHOR),raw)


def execute(case,action):
    folder=SCRATCH/case
    folder.mkdir(parents=True,exist_ok=True)
    reference=WORK/"mrnet-refinement"/case/"scale-mask.stream"
    proof=a6.read(OUT.parent/"mrnet-coronal-refinement"/f"{case}-scale-mask.json")
    if codec.sha_bytes(reference.read_bytes())!=proof["stream_sha256"]: raise ValueError("Frozen reference changed")
    common=unpack(reference.read_bytes())[1][:2]
    records={}
    for mode,name in enumerate(MODES):
        path=folder/(name+".stream")
        record_path=folder/(name+".json")
        start=perf_counter()
        if action=="encode":
            src=source(case)
            if hash_array(src)!=proof["voxel_sha256"]: raise ValueError("Case mismatch")
            data,record=encode(src,mode,common)
            a6.atomic_data(path,data)
            record.update(encode_seconds=perf_counter()-start,stream_sha256=codec.sha_bytes(data),bytes=len(data))
            a6.write(record_path,record)
        elif action=="verify":
            data=path.read_bytes()
            recovered,stats=decode(data)
            src=source(case)
            record=a6.read(record_path)
            if not (src.dtype==recovered.dtype and np.array_equal(recovered,src) and record["stream_sha256"]==codec.sha_bytes(data)):
                raise ValueError("Stream identity or independent decode mismatch")
            if any(any(record["phase"][p][k]!=v for k,v in s.items()) for p,s in enumerate(stats)):
                raise ValueError("Encoder and decoder disagree on visible neighborhood")
            record.update(exact=True,voxel_sha256=hash_array(recovered),decode_seconds=perf_counter()-start)
            records[name]=record
        else: raise ValueError(action)
        print(case,action,name,len(data),flush=True)
    if action=="verify":
        OUT.mkdir(parents=True,exist_ok=True)
        a6.write(OUT/(case+".json"),dict(case=case,shape=list(src.shape),voxels=src.size,arms=records,
            reference_bytes=proof["bytes"],reference_sha256=proof["stream_sha256"],common_sha256=[codec.sha_bytes(v) for v in common]))


if __name__=="__main__":
    a6.impl.vc.pilot.initialize()
    action,*args=sys.argv[1:]
    if action=="encode-file":
        mode,inp,out=args
        src=np.load(inp,allow_pickle=False)
        data,_=encode(src,MODES.index(mode),common_from_source(src))
        with Path(out).open("xb") as f: f.write(data)
    elif action=="decode-file":
        inp,out=args
        arr,_=decode(Path(inp).read_bytes())
        with Path(out).open("xb") as f: np.save(f,arr,allow_pickle=False)
    else:
        for case in args: execute(case,action)
