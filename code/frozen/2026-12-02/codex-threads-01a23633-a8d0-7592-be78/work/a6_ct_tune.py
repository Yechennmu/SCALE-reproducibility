"""Tune the A6 C2 predictor fit and residual entropy on the frozen MosMedData split."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import ctypes
from functools import lru_cache
import json
from zipfile import ZipFile

from run_mosmed import ARCHIVES, WORK, a6, hash_array, load_manifest, load_volume, verify_archive
from run_mosmed_anchor import original as formal_streams
from capture_entropy import codec, np, profile
from replay_entropy import HEADER, Range, capture_dir, jobs, make_prefix, original_packets, read_frames
from validate_residual_representation import DirectRange
from copy import deepcopy

STATE = WORK / "a6-ct-tune"
MAGIC = b"CTTUNA01"
CONTEXT_COUNTS = (77,539,1617)
FROZEN_RECIPE = {"mode":"E1","k":[3,4,4,5,6,6,7,7,8,9,9]}
ZI = np.arange(65536,dtype="i4")
SHIFT = np.maximum(0,np.frexp(ZI)[1]-3)
TOKEN = (ZI >> SHIFT)+4*SHIFT
ZIP = codec.zstd.ZstdCompressor(level=7)
UNZIP = codec.zstd.ZstdDecompressor()

FIT_PROFILES = {
    "frozen": {},
    "robust": {"floor":8,"spread":.10,"ridge":48,"huber":1.1,"iterations":4,"fit_stride":4},
    "ct-edges": {"edges":[-1050,-960,-850,-550,-230,-50,125], "floor":10, "spread":.11,
                 "huber":1.2,"ridge":40,"iterations":4,"fit_stride":4},
    "ct-detail": {"edges":[-1020,-940,-760,-425,-180,-30,110], "floor":16,"spread":.14,
                  "huber":.85,"ridge":60,"iterations":5,"fit_stride":4},
    "ct-dense": {"edges":[-1050,-985,-945,-875,-750,-550,-310,-155,-70,0,85,200],
                 "floor":12,"spread":.15,"huber":1.1,"ridge":72,"iterations":4,"fit_stride":4},
    "ct-light": {"edges":[-1000,-875,-400,-100,70],"floor":15,"spread":.09,"huber":.95,
                 "ridge":12,"iterations":3,"fit_stride":3},
}
REFINED_FITS = {
    "ct-detail-small": {**FIT_PROFILES["ct-detail"],"floor":8,"ridge":24,"fit_stride":5,"iterations":5},
    "ct-detail-hard": {**FIT_PROFILES["ct-detail"],"floor":5,"spread":.1,"huber":.60,"ridge":48,"fit_stride":4},
    "ct-detail-ridge": {**FIT_PROFILES["ct-detail"],"ridge":140,"fit_stride":5},
    "ct-edges-mid": {**FIT_PROFILES["ct-edges"],"floor":9,"huber":.88,"ridge":32,"fit_stride":4},
    "ct-edges-fast": {**FIT_PROFILES["ct-edges"],"fit_stride":7,"iterations":3},
    "ct-edges-soft": {**FIT_PROFILES["ct-edges"],"floor":14,"spread":.25,"huber":.9,"ridge":30,"fit_stride":5},
}


@lru_cache(1)
def native():
    dll=ctypes.CDLL(str(WORK/"a6_ct_context.dll"))
    ptr, integer=ctypes.c_void_p,ctypes.c_int
    dll.collect_context.argtypes=[ptr,ptr,ptr,ptr,integer,integer,ptr]
    dll.collect_context.restype=None
    dll.pack_context.argtypes=[ptr,ptr,integer,ptr,ptr,integer]
    dll.unpack_context.argtypes=[ptr,ptr,ptr,integer,integer,ptr,ptr,integer,ptr]
    return dll


def preset_for(fit):
    p=deepcopy(base_preset())
    p["settings"].update(fit)
    return p


@lru_cache(1)
def base_preset():
    return profile("C2")


@lru_cache(1)
def initialize():
    codec.vc.pilot.initialize()


def frame_arrays(delta,static,k,detail):
    return (np.ascontiguousarray(delta,dtype="<i2"),np.ascontiguousarray(static,dtype="<i4"),
            np.ascontiguousarray(k,dtype="u1"),np.ascontiguousarray(detail,dtype="u1"))


def contexts(frame,mode):
    delta,static,k,detail=frame
    output=np.empty(len(delta),"<u2")
    native().collect_context(*(x.ctypes.data for x in frame), len(delta),mode,output.ctypes.data)
    return output


def cdf_for(hist,prior):
    broad=(hist.sum(axis=0)+1).astype("f8")
    prob=hist+prior*broad/broad.sum()
    cumulative=np.cumsum(prob/prob.sum(axis=1,keepdims=True)*32704,axis=1)
    upper=np.rint(cumulative).astype("<u2")+np.arange(1,65,dtype="<u2")
    return np.concatenate([np.zeros((len(hist),1),"<u2"),upper],axis=1)


def rans_payloads(data,stages,mode,prior,split):
    hist=np.zeros((split,CONTEXT_COUNTS[mode],64),"i8")
    context_rows=[]
    bands=[0 if split==1 else min(split-1,stage*split//8) for stage in stages]
    for frame,band in zip(data,bands,strict=True):
        x=contexts(frame,mode)
        context_rows.append(x)
        d=frame[0].astype("i4")
        symbols=TOKEN[np.where(d<0,-2*d-1,2*d)]
        hist[band]+=np.bincount(x.astype("i4")*64+symbols,minlength=hist.shape[1]*64).reshape(hist.shape[1:])
    tables=[cdf_for(row,prior) for row in hist]
    packed_model=ZIP.compress(b"".join(np.diff(row,axis=1).tobytes() for row in tables))
    for i,(frame,x,band) in enumerate(zip(data,context_rows,bands,strict=True)):
        delta=frame[0]
        buf=np.empty(5*len(delta)+16,"u1")
        start=native().pack_context(delta.ctypes.data,x.ctypes.data,len(x),tables[band].ctypes.data,
                                    buf.ctypes.data,len(buf))
        if start<0:
            raise ValueError(f"Native rANS failed ({start})")
        yield (codec.PACK(packed_model) if i==0 else b"")+buf[start:].tobytes()


class ContextDecoder:
    def __init__(self,mode,split,stages):
        self.mode,self.split,self.stages=mode,split,iter(stages)
        self.cdf=None

    def frame(self,signed,static,k,detail,payload):
        if self.cdf is None:
            reader=codec.Reader(payload)
            n=self.split*CONTEXT_COUNTS[self.mode]*64
            freq=np.frombuffer(UNZIP.decompress(reader.packet(),max_output_size=2*n),"<u2").reshape(self.split,-1,64)
            if np.any(freq==0) or not np.all(freq.sum(axis=2)==32768):
                raise ValueError("Invalid A6 context frequencies")
            self.cdf=np.zeros((*freq.shape[:2],65),"<u2")
            np.cumsum(freq,axis=2,out=self.cdf[:,:,1:])
            payload=reader.b[reader.at:]
        stage=next(self.stages)
        band=min(self.split-1,stage*self.split//8)
        _,static,k,detail=frame_arrays(np.empty(0,"i2"),static,k,detail)
        delta=np.empty(len(static),"i4")
        b=np.frombuffer(payload,"u1")
        rc=native().unpack_context(static.ctypes.data,k.ctypes.data,detail.ctypes.data,len(static),
                                   self.mode,self.cdf[band].ctypes.data,b.ctypes.data,len(b),delta.ctypes.data)
        if rc:
            raise ValueError(f"Native A6 context decode failed ({rc})")
        return (delta+static).astype("<i2").astype("i4")-static


def frame_stages(mask,settings):
    for level in reversed(range(settings["levels"])):
        grid=mask[:,::1<<level,::1<<level]
        for index,tag in enumerate(("A","B")):
            positions=next(p for lev,_,s,p in codec.vc.flat._layout(mask.shape[1:],settings["levels"])[1]
                           if lev==level and s==tag)
            rr,cc=positions.T
            for z in codec.vc.slice_order(len(grid),settings["spacing"]):
                if np.any(grid[z,rr,cc]):
                    yield 2*(settings["levels"]-1-level)+index


def body_parts(body,preset):
    top=codec.Reader(body[len(codec.MAGIC):])
    mask=bytes(top.packet())
    extra=bytes(top.packet())
    reader=codec.Reader(codec.unwrap_brotli(top.b[top.at:]))
    hdr=bytes(reader.packet())
    shape=json.loads(hdr)["shape"]
    coeff=bytes(reader.packet())
    coarse=[bytes(reader.packet()) for _ in range(shape[0])]
    frames=[]
    while reader.at<len(reader.b):
        frames.append((bytes(reader.packet()),bytes(reader.packet())))
    stages=list(frame_stages(codec.mask_unpack(mask,shape),preset["settings"]))
    if len(stages)!=len(frames):
        raise ValueError("Unexpected A6 frame count")
    prefix=codec.MAGIC+codec.PACK(mask)+codec.PACK(extra)
    return prefix,[codec.PACK(x) for x in (hdr,coeff,*coarse)],frames,stages


@contextmanager
def install_state(state):
    saved=codec.entropy_state
    @contextmanager
    def install(cfg,settings,measure=False):
        yield state
    codec.entropy_state=install
    try:
        yield
    finally:
        codec.entropy_state=saved


class Capture:
    def __init__(self):
        self.state=Range({}, "E1",FROZEN_RECIPE["k"])
        self.data=[]

    def frame(self,signed,static,k,detail,payload):
        result=self.state.frame(signed,static,k,detail,payload)
        self.data.append(frame_arrays(result,static,k,detail))
        return result


def capture_existing(path,job,expected,preset):
    payload=path.read_bytes()
    if not payload.startswith(HEADER):
        raise ValueError("Expected historical E1 stream")
    r=codec.Reader(payload[len(HEADER):])
    if json.loads(bytes(r.packet()))!=FROZEN_RECIPE:
        raise ValueError("Historical E1 recipe differs")
    body=bytes(r.b[r.at:])
    parts=body_parts(body,preset)
    state=Capture()
    with install_state(state):
        rebuilt,_=codec.decode(body,"cuda",{},presets={"ct":preset},expected_stream=("ct",job["group"]))
    if rebuilt.dtype.str!="<i2" or hash_array(rebuilt)!=expected:
        raise ValueError("Capture source does not match the existing lossless proof")
    if len(state.data)!=len(parts[2]):
        raise ValueError("Incomplete E1 residual capture")
    return parts,state.data


def build_stream(parts,data,fit,entropy):
    prefix,side,frames,stages=parts
    kind=entropy["kind"]
    if kind=="rans":
        payloads=rans_payloads(data,stages,entropy["context"],entropy["prior"],entropy["split"])
    elif kind=="e1":
        st=Range({},"E1",FROZEN_RECIPE["k"])
        payloads=(st.frame(d.astype("i4"),p,k,g) for d,p,k,g in data)
    else:
        settings={**base_preset()["settings"]["entropy"],**entropy["options"]}
        st=DirectRange(settings)
        payloads=(st.encode(d.astype("i4"),k,g) for d,p,k,g in data)
    try:
        inner=b"".join([*side,*(codec.PACK(x) for (hint,_),payload in zip(frames,payloads,strict=True)
                              for x in (hint,payload))])
    finally:
        if kind=="arith":
            st.close()
    experiment=json.dumps({"fit":fit,"entropy":entropy},sort_keys=True,separators=(",",":")).encode()
    return MAGIC+codec.PACK(experiment)+prefix+codec.vc.imagecodecs.brotli_encode(inner,level=entropy.get("brotli",1))


def decode_tuned(stream,group):
    if not stream.startswith(MAGIC):
        raise ValueError("Wrong A6 tuned stream")
    r=codec.Reader(stream[len(MAGIC):])
    recipe=json.loads(bytes(r.packet()))
    body=bytes(r.b[r.at:])
    preset=preset_for(recipe["fit"])
    entropy=recipe["entropy"]
    if entropy["kind"]=="rans":
        stages=body_parts(body,preset)[3]
        state=ContextDecoder(entropy["context"],entropy["split"],stages)
    elif entropy["kind"]=="e1":
        state=Range({},"E1",FROZEN_RECIPE["k"])
    else:
        state=DirectRange({**preset["settings"]["entropy"],**entropy["options"]})
    try:
        with install_state(state):
            recovered,_=codec.decode(body,"cuda",{},presets={"ct":preset},expected_stream=("ct",group))
        return recovered
    finally:
        if hasattr(state,"close"):
            state.close()


def read_source(job):
    with ZipFile(ARCHIVES["ct"]) as archive:
        verify_archive(archive,job)
        return load_volume(archive,job)[0]


def extract(job,source):
    preset=preset_for({})
    net=codec.Predictor(preset["config"],job["group"],"cuda",{},source!=-2048,preset=preset)
    coarse,entries,_=codec.extract(source,net)
    return coarse,entries,net


def tuned_fit(entries,settings):
    """Use the A6 grouping and loss, with faster normal-equation accumulation."""
    width=entries[0][1].shape[1]
    coeff=np.zeros((18*2*(1+len(settings["edges"])),width),"<i2")
    stride=settings["fit_stride"]
    for phase in sorted({e[6] for e in entries}):
        subset=[e for e in entries if e[6]==phase]
        p,x,spread,detail,y=(np.concatenate([e[j][::stride] for e in subset]) for j in range(5))
        groups=codec.vc.groups(p,phase,detail,settings)
        order=np.argsort(groups,kind="stable")
        unique,starts=np.unique(groups[order],return_index=True)
        for group,index in zip(unique,np.split(order,starts[1:]),strict=True):
            scale=settings["floor"]+settings["spread"]*spread[index]
            a=(x[index]/scale[:,None]).astype("f4")
            b=(y[index]/scale).astype("f4")
            val=np.zeros(width,"f4")
            ridge=np.eye(width,dtype="f4")*settings["ridge"]
            for _ in range(settings["iterations"]):
                w=np.minimum(1,settings["huber"]/np.maximum(abs(b-a@val),1e-8))
                wa=a.T*w
                val=np.linalg.solve(wa@a+ridge,wa@b)
            coeff[group]=np.rint(val*128).clip(-2048,2048)
    return coeff


def generate_fit(job,source,prepared,fit):
    coarse,entries,net=prepared
    settings=preset_for(fit)["settings"]
    coeff=tuned_fit(entries,settings)
    header=dict(config=net.cfg,mode=job["group"],shape=list(source.shape),dtype=source.dtype.str,
                assets=net.identity,refs=[None,None],width=coeff.shape[1])
    mask=codec.mask_pack(net.mask)
    prefix=codec.MAGIC+codec.PACK(mask)+codec.PACK(b"")
    side=[codec.PACK(x) for x in (json.dumps(header,sort_keys=True,separators=(",",":")).encode(),
                                  coeff.tobytes(),*coarse)]
    frames=[]
    data=[]
    stages=[]
    for p,x,_,detail,symbols,k,phase,hints,_,level,stage,_,_ in entries:
        x=x.astype("i4",copy=False)
        ids=codec.vc.groups(p,phase,detail,settings)
        static=codec.raster_components(p,x,ids,coeff)[2]
        estimate=codec.corrected(p,x,ids,coeff).astype("i4")
        delta=(symbols+p-estimate).astype("<i2")
        data.append(frame_arrays(delta,static,k,detail))
        frames.append((hints,b""))
        stages.append(2*(settings["levels"]-1-level)+int(stage=="B"))
    return (prefix,side,frames,stages),data


def dev_job(job):
    folder=capture_dir(job)
    captured=a6.read(folder/"capture.json")
    body=(folder/"E1.stream").read_bytes()
    r=codec.Reader(body[len(HEADER):]); r.packet()
    parts=body_parts(bytes(r.b[r.at:]),preset_for({}))
    data=[frame_arrays(*frame) for frame in read_frames(folder,captured["frames"])]
    return parts,data,captured["voxel_sha256"],len(body)


def entropy_candidates():
    yield "rice",{"kind":"e1","brotli":11}
    for history,strength,mag in ((1023,64,8),(255,32,8),(1023,64,2),(255,32,2),(255,16,4),(4095,64,4)):
        yield f"range-{history}-{strength}-{mag}",{"kind":"arith","brotli":3,
              "options":{"history":history,"strength":strength,"mag_step":mag}}
    for c in range(3):
        for split in (1,2,4):
            for prior in (8,40):
                yield f"rans-{c}-{split}-{prior}",{"kind":"rans","context":c,"split":split,"prior":prior,"brotli":1}


def write_trial(case,name,stream,expected,fit,entropy,prior):
    path=STATE/"development"/case/name
    a6.atomic_data(path.with_suffix(".stream"),stream)
    record=dict(case=case,name=name,fit=fit,entropy=entropy,bytes=len(stream),prior_bytes=prior,
                sha256=a6.digest(path.with_suffix(".stream")),source_sha256=expected)
    a6.write(path.with_suffix(".json"),record)
    print(case,name,len(stream),flush=True)


def screen_entropy():
    for job in jobs("development"):
        if job["dataset"]!="ct":
            continue
        parts,data,expected,prior=dev_job(job)
        for name,entropy in entropy_candidates():
            trial=STATE/"development"/job["case"]/f"{name}.json"
            if not trial.is_file():
                write_trial(job["case"],name,build_stream(parts,data,{},entropy),expected,{},entropy,prior)


def screen_fit(job,entropy,refine=False):
    initialize()
    source=read_source(job)
    _,_,expected,prior=dev_job(job)
    if hash_array(source)!=expected:
        raise ValueError("Development archive source changed")
    prepared=extract(job,source)
    for name,fit in (REFINED_FITS if refine else FIT_PROFILES).items():
        if not fit:
            continue
        parts,data=generate_fit(job,source,prepared,fit)
        write_trial(job["case"],name,build_stream(parts,data,fit,entropy),expected,fit,entropy,prior)


def repack(source,level):
    reader=codec.Reader(source[len(MAGIC):])
    recipe=json.loads(bytes(reader.packet()))
    body=bytes(reader.b[reader.at:])
    top=codec.Reader(body[len(codec.MAGIC):])
    top.packet()
    top.packet()
    offset=len(codec.MAGIC)+top.at
    content=codec.unwrap_brotli(body[offset:])
    recipe["entropy"]["brotli"]=level
    header=json.dumps(recipe,sort_keys=True,separators=(",",":")).encode()
    packed=codec.vc.imagecodecs.brotli_encode(content,level=level)
    return MAGIC+codec.PACK(header)+body[:offset]+packed,recipe


def screen_packing(names):
    for case in ("study_1033","study_1063"):
        directory=STATE/"development"/case
        for name in names:
            row=a6.read(directory/f"{name}.json")
            data=(directory/f"{name}.stream").read_bytes()
            for level in (6,9,11):
                result,recipe=repack(data,level)
                write_trial(case,f"{name}-br{level}",result,row["source_sha256"],recipe["fit"],
                            recipe["entropy"],row["prior_bytes"])


def formal(job,setup):
    initialize()
    source=read_source(job)
    expected=hash_array(source)
    source_dir,proof=formal_streams(job)
    fit,entropy=setup["fit"],setup["entropy"]
    if fit:
        parts,data=generate_fit(job,source,extract(job,source),fit)
    else:
        parts,data=capture_existing(source_dir/"candidate.stream",job,expected,preset_for({}))
    stream=build_stream(parts,data,fit,entropy)
    dest=STATE/"formal"/job["case"]
    a6.atomic_data(dest/"tuned.stream",stream)
    row=dict(job=job,source_sha256=expected,shape=list(source.shape),voxels=int(source.size),bytes=len(stream),
             stream_sha256=a6.digest(dest/"tuned.stream"),a6_bytes=proof["candidate_bytes"],
             jpegxl_bytes=proof["jpegxl_bytes"],fit=fit,entropy=entropy)
    a6.write(dest/"encoded.json",row)
    print("encoded", job["case"],len(stream),flush=True)
    return row


def verify(job,path,proof):
    initialize()
    stream=path.read_bytes()
    expected=proof["source_sha256"]
    rebuilt=decode_tuned(stream,job["group"])
    source=read_source(job)
    if rebuilt.dtype.str!="<i2" or hash_array(rebuilt)!=expected or not np.array_equal(rebuilt,source):
        raise ValueError(f"Voxel check failed for {job['case']}")
    a6.write(path.with_suffix(".proof.json"),{**proof,"exact":True})
    print("verified",job["case"],len(stream),flush=True)


def run_formal(setup,workers):
    queued,_=load_manifest()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[]
        for job in queued:
            dest=STATE/"formal"/job["case"]
            if not (dest/"encoded.json").is_file():
                futures.append(pool.submit(formal,job,setup))
        for task in as_completed(futures):
            task.result()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[]
        for job in queued:
            dest=STATE/"formal"/job["case"]
            path=dest/"tuned.stream"
            if not path.with_suffix(".proof.json").is_file():
                row=a6.read(dest/"encoded.json")
                if any(row[k]!=setup[k] for k in ("fit","entropy")) or a6.digest(path)!=row["stream_sha256"]:
                    raise ValueError("Wrong saved formal stream")
                futures.append(pool.submit(verify,job,path,row))
        for task in as_completed(futures):
            task.result()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["entropy","fit","refine","packing","verify-dev","formal"])
    parser.add_argument("--selection")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--names",nargs="+",default=[])
    args=parser.parse_args()
    selected=a6.read(STATE/args.selection) if args.selection else None
    if args.stage=="entropy":
        screen_entropy()
    elif args.stage in ("fit","refine"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for task in as_completed([pool.submit(screen_fit,j,selected["entropy"],args.stage=="refine") for j in jobs("development")
                                      if j["dataset"]=="ct"]):
                task.result()
    elif args.stage=="packing":
        screen_packing(args.names)
    elif args.stage=="verify-dev":
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks=[]
            for j in jobs("development"):
                if j["dataset"]=="ct":
                    path=STATE/"development"/j["case"]/(selected["name"]+".stream")
                    tasks.append(pool.submit(verify,j,path,a6.read(path.with_suffix(".json"))))
            for task in as_completed(tasks):
                task.result()
    else:
        run_formal(selected,args.workers)
