"""Replay identical residual frames, measure exact bytes, and integrate the best candidate."""
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import json
from functools import lru_cache
from pathlib import Path
from struct import Struct
import subprocess
import sys

from capture_entropy import OUT, STATE, DIAGNOSTIC_STREAMS, RELEASE_ROOT, a6, lock, profile, np, codec, hash_array
from build_entropy import DLL
from medlossless.rice_codec import rice_encode, rice_decode

HEADER = b"MLER0001"
PARAMS = ("history","strength","mag_step","scale_weight","activity_bins","smooth")
MODES = {
 "E0":{},
 "P2-Magnitude":{"mag_step":2},
 "P2-Activity":{"activity_bins":4},
 "P2-History":{"history":255,"strength":32},
 "P5-Magnitude-History":{"mag_step":2,"history":255,"strength":32},
 "E1":{},
 "E2":{},
}
REPLAY = OUT / "replay"


@lru_cache
def library():
    dll = ct.CDLL(str(DLL))
    for name in ("model_new", "hist_new"):
        getattr(dll, name).restype = ct.c_void_p
    dll.model_new.argtypes = [ct.c_int]*6
    for name in ("model_free","audit_set"):
        getattr(dll,name).argtypes = [ct.c_void_p]
    for name in ("audit_read","occupancy_read"):
        getattr(dll,name).argtypes = [ct.c_void_p,ct.c_void_p]
    dll.frame.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int]+[ct.c_void_p]*4
    dll.histogram_frame.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int]+[ct.c_void_p]*3
    return dll


class Range:
    def __init__(self, entropy, variant, mapping=None, audit=False):
        self.variant = variant
        self.mapping = None if mapping is None else np.asarray(mapping, dtype="u1")
        self.state = None
        if variant == "E1":
            return
        self.dll = library()
        self.state = self.dll.hist_new() if variant == "E2" else self.dll.model_new(*(entropy[key] for key in PARAMS))
        if self.state is None:
            raise MemoryError("Cannot allocate coder model")
        if audit:
            self.dll.audit_set(self.state)

    def close(self):
        if self.state is not None:
            self.dll.model_free(self.state)

    def metrics(self):
        values = np.empty(43 if DLL.parent.name=="by-index" else 32, dtype="f8")
        occupancy = np.empty((11,32,32),dtype="u4")
        self.dll.audit_read(self.state, values.ctypes.data)
        self.dll.occupancy_read(self.state, occupancy.ctypes.data)
        fine = occupancy[occupancy > 0]
        return values, {"occupied_contexts":int(len(fine)), "contexts_under_32":int(np.count_nonzero(fine<32)),
                        "symbols_in_contexts_under_32":int(fine[fine<32].sum())}

    def frame(self, signed, static, k, detail, payload=None):
        reading = payload is not None
        scale = self.mapping[k] if self.mapping is not None else k
        if self.variant in ("E1","E2"):
            if not reading:
                values = (signed+static).astype("<i2").astype("i4")-static
                values = values.astype("<i2").astype("i4")
            else:
                values = np.zeros(len(static),dtype="i4")
            if self.variant == "E1":
                if reading:
                    delta = rice_decode(payload, scale, len(static))
                else:
                    return rice_encode(values, scale)
            else:
                delta = self.native(values, static, scale, detail, payload, histogram=True)
                if not reading:
                    return delta
            return (delta+static).astype("<i2").astype("i4")-static
        return self.native(signed,static,scale,detail,payload)

    def native(self, values, static, k, detail, payload, histogram=False):
        z = [np.ascontiguousarray(arr,dtype=dtype)
             for arr,dtype in zip((values,static,k,detail),("i4","i4","u1","u1"))]
        if payload is None:
            data = np.empty(64*len(values)+16,dtype="u1")
        else:
            data = np.frombuffer(payload,dtype="u1")
        pointers = [arr.ctypes.data for arr in z]
        function = self.dll.frame
        if histogram:
            function = self.dll.histogram_frame
            pointers.pop(1)
        ret = function(self.state,data.ctypes.data,len(data),int(payload is not None),len(values),*pointers)
        if ret < 0:
            raise ValueError(f"{self.variant} native range error {ret}")
        return z[0] if payload is not None else data[:ret].tobytes()


def original(job):
    if job["dataset"] == "trabit":
        return (RELEASE_ROOT / "work/masklink-a6/pilot/trabit" / job["case"] / "T1.stream").read_bytes()
    if job["split"] == "calibration":
        return (STATE / "calibration" / f'{job["dataset"]}-{job["case"]}' / "baseline.stream").read_bytes()
    return (DIAGNOSTIC_STREAMS / job["arm"] / job["group"] / (job["case"] + ".stream")).read_bytes()


def capture_dir(job):
    label = job["case"] if job["dataset"]=="trabit" else f'{job["dataset"]}-{job["case"]}'
    return STATE / job["split"] / label


def original_packets(data, count):
    top = codec.Reader(data[len(codec.MAGIC):])
    mask = bytes(top.packet())
    extra = bytes(top.packet())
    reader = codec.Reader(codec.unwrap_brotli(top.b[top.at:]))
    header = bytes(reader.packet())
    depth = json.loads(header)["shape"][0]
    coefficient = bytes(reader.packet())
    coarse = [bytes(reader.packet()) for _ in range(depth)]
    frames = [(bytes(reader.packet()),bytes(reader.packet())) for _ in range(count)]
    if reader.at != len(reader.b):
        raise ValueError("Capture does not match packet count")
    prefix = codec.MAGIC + codec.PACK(mask) + codec.PACK(extra)
    parts = [codec.PACK(content) for content in (header,coefficient,*coarse)]
    return prefix, parts, frames, {"mask_bytes":len(mask),"float_bytes":len(extra),
              "coarse_bytes":sum(map(len,coarse)),"coefficient_raw_bytes":len(coefficient),
              "rounding_bytes":sum(len(h) for h,_ in frames),"header_raw_bytes":len(header)}


def read_frames(directory, indices):
    path=directory/"frames.bin"
    with path.open("rb") as file:
        for n,_ in indices:
            raw=file.read(6*n)
            if len(raw)!=6*n:
                raise ValueError("Truncated capture")
            yield (np.frombuffer(raw,"<i2",n,0).astype("i4"),
                   np.frombuffer(raw,"<i2",n,2*n).astype("i4"),
                   np.frombuffer(raw,"u1",n,4*n),
                   np.frombuffer(raw,"u1",n,5*n))
        if file.read(1):
            raise ValueError("Capture contains trailing bytes")


def fit_maps(job):
    directory=capture_dir(job)
    meta=a6.read(directory/"capture.json")
    observations=np.zeros((11,65536),dtype="i8")
    for delta,_,k,_ in read_frames(directory,meta["frames"]):
        zigzag=np.where(delta<0,-2*delta-1,2*delta)
        observations += np.bincount((k.astype("i4")<<16)+zigzag,minlength=11*65536).reshape(11,-1)
    weight=observations.sum(axis=1)
    rice=np.array([1+r+(observations @ (np.arange(65536)>>r))/np.maximum(1,weight) for r in range(11)])
    rice_lut=np.maximum.accumulate(np.argmin(rice,axis=0))
    scale=(observations @ ((np.arange(65536)+1)//2))/np.maximum(1,weight)
    for i in range(11):
        if not weight[i]:
            known=np.flatnonzero(weight)
            scale[i]=np.interp(i,known,scale[known])
    scale=np.maximum.accumulate(scale)
    proxy=64*np.exp((np.arange(11)-5)/2.4)
    mapped=np.argmin(np.abs(np.log(np.maximum(scale,1))[:,None]-np.log(proxy)[None,:]),axis=1)
    # A separate 11-byte contextual LUT spreads calibrated scales over useful indices.
    spread=np.clip(np.round(2+1.5*np.log2(np.maximum(scale,1))),0,10).astype(int)
    return {"laplace":mapped.tolist(),"spread":spread.tolist(),"rice":rice_lut.tolist(),
            "mean_abs":scale.tolist(),"sample_count":weight.tolist()}


class ResidualAudit:
    def __init__(self):
        self.counts=np.zeros((4,11),dtype="i8")

    def update(self, delta, static, k):
        absolute=np.abs(delta)
        wrapped=(delta+static).astype("<i2").astype("i4")
        shifted=np.abs(wrapped-static)
        for index in range(11):
            take=k==index
            values=absolute[take]
            self.counts[:,index]+=(len(values),np.count_nonzero(values),values.sum(),np.count_nonzero(wrapped[take]==0))
        if np.any(shifted>65535):
            raise ValueError("Unexpected range distance")

    def result(self,state,packet_bytes):
        metrics,occupancy=state.metrics()
        scale=[]
        for k,(count,nonzero,abs_sum,symbol_zero) in enumerate(self.counts.T):
            if count:
                scale.append({"k":k,"count":int(count),"percent":float(100*count/self.counts[0].sum()),
                              "proxy_scale":float(64*np.exp((k-5)/2.4)),
                              "nonzero_absolute_residual_mean":float(abs_sum/max(1,nonzero)),
                              "integer_residual_zero_count":int(count-nonzero),"mapped_zero_count":int(symbol_zero),
                              "ideal_bits_per_residual":float(metrics[8+k]/count)})
        costs={name:{"ideal_bits":float(metrics[i]),"events":int(metrics[i+4])}
               for i,name in enumerate(("mapped_zero","mapped_sign","rank_exponent","rank_mantissa"))}
        return {"scale":scale,"events":costs,"context_occupancy":occupancy,
                "rank_tail_count":int(metrics[30]),"rank_tail_magnitude_bits":float(metrics[31]),
                "range_actual_bytes":packet_bytes,"range_padding_bits":8*packet_bytes-float(metrics[:4].sum())}


def candidates(maps):
    result={name:(name,None) for name in MODES if name!="P5-Magnitude-History"}
    if maps:
        result["E1"]=("E1",maps["rice"])
        result["P1-Laplace"]=("P1",maps["laplace"])
        result["P1-Spread"]=("P1",maps["spread"])
    else:
        del result["E1"]
    return result


def derive_recipe(name,kind,mapping):
    result={"mode":kind}
    if mapping is not None:
        result["k"]=mapping
    if name in MODES and MODES[name]:
        result["entropy"]=MODES[name]
    return result


def make_prefix(recipe):
    return HEADER+codec.PACK(json.dumps(recipe,separators=(",",":"),sort_keys=True).encode())


class PreviousSlice:
    """Use the aligned, already decoded residual at the preceding z position."""
    def __init__(self,data):
        top=codec.Reader(data[len(codec.MAGIC):])
        packed=bytes(top.packet())
        top.packet()
        inner=codec.Reader(codec.unwrap_brotli(top.b[top.at:]))
        header=json.loads(bytes(inner.packet()))
        self.mask=codec.mask_unpack(packed,header["shape"])
        self.schedule=self.positions()
        self.cross=np.zeros((11,2,2),dtype="i8")

    def positions(self):
        depth,height,width=self.mask.shape
        for level,_,stage,pos in codec.vc.flat._layout((height,width),4)[1]:
            step=1<<level
            previous=np.full(self.mask[:,::step,::step].shape[1:],-1,dtype="i4")
            index=tuple(pos.T)
            for z in range(depth):
                active=self.mask[z,::step,::step][index]
                if not active.any():
                    previous.fill(-1)
                    continue
                yield previous, tuple(pos[active].T)

    def before(self, detail):
        self.previous,self.pos=next(self.schedule)
        self.context=self.previous[self.pos]
        if len(self.context)!=len(detail):
            raise ValueError("Inter-slice schedule differs from decoded frame")
        frequent=np.where(self.context>=0,self.context>=8,(detail//2)&1)
        return ((detail//4)*4+2*frequent).astype("u1")

    def update(self,delta,k):
        absolute=np.abs(delta)
        valid=self.context>=0
        bins=4*k[valid]+2*(self.context[valid]>=8)+(absolute[valid]>=8)
        self.cross+=np.bincount(bins,minlength=44).reshape(11,2,2)
        self.previous.fill(-1)
        self.previous[self.pos]=absolute


def replay(job, variants, keep=False, previous=False):
    directory=capture_dir(job)
    meta=a6.read(directory/"capture.json")
    basestream=original(job)
    if sha256(basestream).hexdigest()!=meta["stream_sha256"]:
        raise ValueError("Capture and original stream differ")
    settings=a6.impl.SETTINGS["entropy"]
    prefix, parts, frames, side=original_packets(basestream,len(meta["frames"]))
    audit=ResidualAudit()
    inter=PreviousSlice(basestream) if previous else None
    hold={}
    for name,(kind,mapping) in variants.items():
        recipe=derive_recipe(name,kind,mapping)
        if name=="P4":
            recipe["previous"]=8
        hold[name]=(recipe,Range({**settings,**recipe.get("entropy",{})},kind,mapping,audit=(name=="E0")),
                    Range({**settings,**recipe.get("entropy",{})},kind,mapping),[])
    try:
        for (delta,static,k,detail),(hints,payload) in zip(read_frames(directory,meta["frames"]),frames):
            audit.update(delta,static,k)
            signed=(delta+static).astype("<i2").astype("i4")-static
            prior_detail=inter.before(detail) if inter is not None else None
            for name,(_,state,verify,packets) in hold.items():
                contextual=prior_detail if name=="P4" else detail
                coded=state.frame(signed,static,k,contextual)
                if name=="E0" and coded!=payload:
                    raise ValueError("Instrumented E0 is not byte-identical")
                decoded=verify.frame(np.zeros_like(static),static,k,contextual,coded)
                if not np.array_equal(decoded,signed):
                    raise ValueError(f"Fixed residual replay mismatch for {name}")
                packets.append(coded)
            if inter is not None:
                inter.update(delta,k)
        rows={}
        for name,(recipe,state,_,packets) in hold.items():
            total=sum(map(len,packets))
            payload=b"".join([*parts,*(codec.PACK(b) for (h,_),data in zip(frames,packets) for b in (h,data))])
            stream=prefix+codec.vc.imagecodecs.brotli_encode(payload,level=11)
            if name=="E0":
                if stream!=basestream:
                    raise ValueError("Rebuilt E0 physical stream differs")
                base_audit=audit.result(state,total)
            else:
                stream=make_prefix(recipe)+stream
            if keep and name!="E0":
                a6.atomic_data(directory/(name+".stream"),stream)
            rows[name]={"range_bytes":total,"physical_bytes":len(stream),
                        "physical_bpv":8*len(stream)/int(np.prod(meta["source_shape"])),
                        "recipe":recipe,"sha256":sha256(stream).hexdigest(),"residual_roundtrip":True}
        return {"case":job["case"],"dataset":job["dataset"],"split":job["split"],"voxels":int(np.prod(meta["source_shape"])),
                "counters":base_audit,"side_information":side,"variants":rows,
                "inter_slice_previous_abs_ge_8_by_scale": None if inter is None else inter.cross.tolist()}
    finally:
        for _,state,verify,_ in hold.values():
            state.close()

def jobs(mode):
    if mode != "trabit":
        return a6.read(OUT/"protocol.json")[mode]
    pilot=a6.read(RELEASE_ROOT/"outputs/masklink-a6/pilot-manifest.json")
    return [{"case":str(r["case"]),"dataset":"trabit","split":"trabit","group":"T1"}
            for r in pilot["volumes"] if r["dataset"]=="trabit"]


def verify_full(job, name):
    stream = (capture_dir(job)/(name+".stream")).read_bytes()
    expected=a6.read(capture_dir(job)/"capture.json")
    print(json.dumps(decode_selected(job, stream, expected["voxel_sha256"])))


def decode_selected(job,stream,expected_hash):
    reader=codec.Reader(stream[len(HEADER):])
    if not stream.startswith(HEADER):
        raise ValueError("Unexpected candidate magic")
    recipe=json.loads(bytes(reader.packet()))
    body=bytes(reader.b[reader.at:])
    preset=profile(job["arm"])
    return decode_with_preset(job, stream, expected_hash, recipe, body, preset)


def decode_with_preset(job,stream,expected_hash,recipe,body,preset):
    old=codec.entropy_state
    inter=PreviousSlice(body) if recipe.get("previous") else None

    class InterRange:
        def __init__(self,state):
            self.state=state

        def frame(self,signed,static,k,detail,payload=None):
            contextual=inter.before(detail)
            decoded=self.state.frame(signed,static,k,contextual,payload)
            delta=((decoded+static).astype("<i2").astype("i4")-static).astype("<i2").astype("i4")
            inter.update(delta,k)
            return decoded

    @contextmanager
    def variant_state(cfg, settings, measure=False):
        entropy={**settings["entropy"],**recipe.get("entropy",{})}
        if recipe["mode"] not in ("E1","E2") and recipe.get("k") is None:
            state=codec.vc.AdaptiveRange(entropy)
        else:
            state=Range(entropy,recipe["mode"],recipe.get("k"))
        try:
            yield InterRange(state) if inter is not None else state
        finally:
            state.close()

    try:
        codec.entropy_state=variant_state
        rebuilt,_=codec.decode(body,"cuda",{},presets={job["dataset"]:preset},
                               expected_stream=(job["dataset"],job["group"]))
    finally:
        codec.entropy_state=old
    if job["dataset"]=="mrnet":
        if not 0<=rebuilt.min()<=rebuilt.max()<=255:
            raise ValueError("MRNet no longer reconstructs into uint8")
        rebuilt=rebuilt.astype("u1")
    digest=hash_array(rebuilt)
    if digest!=expected_hash:
        raise ValueError(f"Full reconstruction mismatch {job['case']}")
    return {"exact":True,"sha256":sha256(stream).hexdigest(),"voxel_sha256":digest,"bytes":len(stream)}


def run(scope):
    case=jobs(scope)
    calibration={job["dataset"]:job for job in jobs("calibration")}
    REPLAY.mkdir(parents=True,exist_ok=True)
    for job in case:
        domain=job["dataset"]
        path=REPLAY/f'{scope}-{domain}-{job["case"]}.json'
        if path.exists():
            continue
        maps=None
        if scope=="trabit":
            variants={"E0":("E0",None)}
        else:
            map_name=REPLAY/f"map-{domain}.json"
            if map_name.exists():
                maps=a6.read(map_name)
            else:
                maps=fit_maps(calibration[domain])
                a6.write(map_name,maps)
            variants=candidates(maps)
        print("replaying",scope,domain,job["case"],flush=True)
        result=replay(job,variants,keep=scope=="development")
        a6.write(path,result)
        print(job["case"],{k:round(v["physical_bpv"],5) for k,v in result["variants"].items()},flush=True)


if __name__=="__main__":
    if sys.argv[1]=="verify":
        a6.impl.vc.pilot.initialize()
        domain,case,name=sys.argv[2:5]
        job=next(j for j in jobs("development") if j["dataset"]==domain and j["case"]==case)
        verify_full(job,name)
    elif sys.argv[1]=="inter":
        for job in jobs("development"):
            if job["dataset"]=="ct":
                result=replay(job,{"E0":("E0",None),"P4":("P4",None)},keep=True,previous=True)
                a6.write(REPLAY/f'inter-ct-{job["case"]}.json',result)
                print(job["case"],{k:v["physical_bpv"] for k,v in result["variants"].items()},flush=True)
    elif sys.argv[1]=="combined":
        for job in jobs("development"):
            if job["dataset"]=="mrnet":
                name="P5-Magnitude-History"
                result=replay(job,{"E0":("E0",None),name:(name,None)},keep=True)
                a6.write(REPLAY/f'combined-mrnet-{job["case"]}.json',result)
                print(job["case"],{k:v["physical_bpv"] for k,v in result["variants"].items()},flush=True)
    elif sys.argv[1]=="emission":
        DLL=DLL.parent/"by-index"/DLL.name
        for scope in ("development","trabit"):
            for job in jobs(scope):
                cap=capture_dir(job)
                sizes=a6.read(cap/"capture.json")["frames"]
                _,_,frames,_=original_packets(original(job),len(sizes))
                state=Range(a6.impl.SETTINGS["entropy"],"E0",audit=True)
                try:
                    for (delta,static,k,detail),(_,packet) in zip(read_frames(cap,sizes),frames):
                        signed=(delta+static).astype("<i2").astype("i4")-static
                        if state.frame(signed,static,k,detail)!=packet:
                            raise ValueError("Tracing affected the actual E0 output")
                    values,_=state.metrics()
                    emitted=values[32:43].astype("i8")
                    finalization=sum(len(p) for _,p in frames)-int(emitted.sum())
                    if finalization < 0:
                        raise ValueError("Range byte accounting failed")
                    a6.write(REPLAY/f'emission-{job["dataset"]}-{job["case"]}.json',
                             {"emitted_bytes_per_index":emitted.tolist(),"finalization_bytes":finalization})
                    print(job["dataset"],job["case"],flush=True)
                finally:
                    state.close()
    else:
        run(sys.argv[1])


