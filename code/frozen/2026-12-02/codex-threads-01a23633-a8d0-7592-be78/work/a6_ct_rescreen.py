"""Screen A6 C2 fitting and arithmetic parameters on the existing CT-2 development split."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json

import a6_ct_tune as tuned
from a6_ct_tune import a6, codec, np, WORK
from replay_entropy import jobs

STATE = WORK / "a6-ct-rescreen"
OUT = WORK.parent / "outputs/mosmeddata-a6-rescreen"
BASELINE = a6.read(WORK.parent / "outputs/mosmeddata-a6-tuned/configuration.json")
EXTERNAL = tuned.WORK / "a6-ct-tune/development"
MAGIC = b"CTA6S201"
FIT_PARAMS = {
    "base": {},
    "fit-narrow": {"edges":[-1050,-960,-850,-425,-180,-40,115]},
    "fit-air": {"edges":[-1070,-1010,-965,-895,-740,-440,-220,-70,125]},
    "fit-tissue": {"edges":[-1050,-960,-850,-550,-230,-125,-50,20,90,175]},
    "fit-fine": {"fit_stride":2},
    "fit-ridge-low": {"ridge":8,"iterations":5},
    "fit-ridge-high": {"ridge":100,"iterations":5},
    "fit-huber-low": {"huber":0.55,"iterations":6},
    "fit-huber-high": {"huber":1.25,"iterations":6},
    "fit-local-low": {"floor":5,"spread":0.07,"ridge":38,"iterations":5},
    "fit-local-high": {"floor":16,"spread":0.15,"ridge":36,"iterations":5},
    "fit-local-flat": {"floor":9,"spread":0.03,"ridge":64,"iterations":5},
}
RANGE_GRID = (
    (127,16,8,2),(255,32,8,2),(511,48,8,2),(2047,80,8,2),(4095,96,8,2),(8191,80,8,2),
    (1023,16,8,2),(1023,32,8,2),(1023,96,8,2),(1023,128,8,2),
    (511,32,8,1),(1023,64,8,1),(1023,64,8,3),(1023,64,8,4),(2047,64,8,3),
    (1023,64,4,2),(1023,64,6,2),(1023,64,4,3),(1023,64,6,3),
    (4095,64,4,3),(2047,48,6,2),(2047,96,6,3),
)


def dev_jobs():
    return [j for j in jobs("development") if j["dataset"] == "ct"]


def check_jobs():
    p = WORK.parent.parent / "yo/outputs/masklink-entropy/stability/manifest.json"
    records = a6.read(p)["cases"]
    cases = {"study_1040","study_0997","study_1007","study_0999"}
    return [r for r in records if r["dataset"] == "ct" and r["case"] in cases]


class Arithmetic:
    def __init__(self,probability):
        opts = {**tuned.base_preset()["settings"]["entropy"],**probability["options"]}
        self.state = codec.vc.AdaptiveRange(opts)
        self.context = probability.get("context","detail")

    def detail(self,static,detail):
        if self.context == "detail":
            return detail
        if self.context == "intensity":
            return (2*np.searchsorted([-980,-350,30],static,side="right")).astype("u1")
        if self.context == "intensity-detail":
            return ((static > -850)*4 + (detail >= 2)*2).astype("u1")
        if self.context == "intensity-detail-soft":
            return ((static > -180)*4 + (detail >= 2)*2).astype("u1")
        raise ValueError(f"Unknown A6 context {self.context}")

    def encode(self,frame):
        delta,static,k,detail=frame
        return self.state.frame(delta.astype("i4"),np.zeros_like(static),k,self.detail(static,detail))

    def frame(self,signed,static,k,detail,payload):
        delta = self.state.frame(signed,np.zeros_like(static),k,self.detail(static,detail),payload)
        return (delta+static).astype("<i2").astype("i4")-static

    def close(self):
        self.state.close()


def exact_body(parts, frames, probability):
    preamble,side,frame_packets,_=parts
    state=Arithmetic(probability)
    try:
        chunks=[*side]
        for (hint,_),frame in zip(frame_packets,frames,strict=True):
            chunks.extend((codec.PACK(hint),codec.PACK(state.encode(frame))))
        payload=b"".join(chunks)
    finally:
        state.close()
    return preamble,payload


def stream_for(preamble,payload,fit,entropy):
    if "context" not in entropy:
        magic=tuned.MAGIC
    else:
        magic=MAGIC
    metadata=json.dumps(dict(fit=fit,entropy=entropy),sort_keys=True,separators=(",",":")).encode()
    return magic+codec.PACK(metadata)+preamble+codec.vc.imagecodecs.brotli_encode(payload,level=entropy["brotli"])


def decode(stream,group):
    if stream.startswith(tuned.MAGIC):
        return tuned.decode_tuned(stream,group)
    if not stream.startswith(MAGIC):
        raise ValueError("Invalid A6 arithmetic stream")
    prefix=codec.Reader(stream[len(MAGIC):])
    recipe=json.loads(bytes(prefix.packet()))
    preset=tuned.preset_for(recipe["fit"])
    state=Arithmetic(recipe["entropy"])
    try:
        with tuned.install_state(state):
            source,_=codec.decode(bytes(prefix.b[prefix.at:]),"cuda",{},presets={"ct":preset},
                                  expected_stream=("ct",group))
        return source
    finally:
        state.close()


def candidate(name,fit,entropy):
    return dict(name=name,fit=fit,entropy=entropy)


def entropy_variant(options=None,context=None,level=11):
    base=BASELINE["entropy"]
    record=dict(base,brotli=level,options={**base["options"],**(options or {})})
    if context is not None:
        record["context"]=context
    return record


def table_file(phase,job):
    return STATE/phase/job["case"]/"results.json"


def all_probabilities():
    values=[]
    for history,strength,bins,smooth in RANGE_GRID:
        options=dict(history=history,strength=strength,activity_bins=bins,smooth=smooth)
        values.append((f"range-{history}-{strength}-{bins}-{smooth}",entropy_variant(options)))
    for mode in ("intensity","intensity-detail","intensity-detail-soft"):
        for history,strength,bins,smooth in ((511,32,4,2),(1023,64,4,2),(1023,64,6,2),(1023,64,8,2),(2047,96,6,3)):
            options=dict(history=history,strength=strength,activity_bins=bins,smooth=smooth)
            values.append((f"{mode}-{history}-{strength}-{bins}-{smooth}",entropy_variant(options,mode)))
    return values


def make_prepared(job):
    tuned.initialize()
    source=tuned.read_source(job)
    return source,tuned.extract(job,source)


def finish_screen(job,phase,rows):
    a6.write(table_file(phase,job),rows)


def measure(job,phase,setup,parts,frames,keep=False):
    preamble,payload=exact_body(parts,frames,setup["entropy"])
    stream=stream_for(preamble,payload,setup["fit"],setup["entropy"])
    row={**setup,"case":job["case"],"bytes":len(stream),"sha256":hashlib.sha256(stream).hexdigest()}
    if keep:
        a6.atomic_data(STATE/phase/job["case"]/(setup["name"]+".stream"),stream)
    print(phase,job["case"],setup["name"],row["bytes"],flush=True)
    return row


def fit_screen(job):
    source,prepared=make_prepared(job)
    rows=[]
    for name,options in FIT_PARAMS.items():
        fit={**BASELINE["fit"],**options}
        parts,frames=tuned.generate_fit(job,source,prepared,fit)
        if name=="base":
            # Keep the frozen stream comparable and retain inexpensive residual captures for probability replay.
            p=STATE/"captures"/job["case"]
            p.mkdir(parents=True,exist_ok=True)
            import pickle
            with (p/"frames.pkl.part").open("wb") as file:
                pickle.dump((parts,frames),file,protocol=5)
            (p/"frames.pkl.part").replace(p/"frames.pkl")
        rows.append(measure(job,"fit",candidate(name,fit,entropy_variant(level=3)),parts,frames,keep=True))
    finish_screen(job,"fit",rows)


def entropy_screen(job):
    import pickle
    with (STATE/"captures"/job["case"]/"frames.pkl").open("rb") as file:
        parts,frames=pickle.load(file)
    rows=[]
    anchor=candidate("base",BASELINE["fit"],BASELINE["entropy"])
    actual=measure(job,"probability",anchor,parts,frames)
    old=a6.read(EXTERNAL/job["case"]/"ct-edges-mid-br11.proof.json")
    if actual["sha256"] != old["sha256"]:
        raise ValueError(f"Prior development stream differs for {job['case']}")
    rows.append(actual)
    for name,entropy in all_probabilities():
        prob={**entropy,"brotli":3}
        rows.append(measure(job,"probability",candidate(name,BASELINE["fit"],prob),parts,frames,keep=True))
    finish_screen(job,"probability",rows)


def rank(rows):
    by_name={}
    for row in rows:
        by_name.setdefault(row["name"],[]).append(row)
    if not all(len(items)==2 for items in by_name.values()):
        raise ValueError("Development comparison is incomplete")
    return sorted(by_name,key=lambda n:sum(r["bytes"] for r in by_name[n]))


def phase_rows(name,panel):
    return [r for job in panel for r in a6.read(table_file(name,job))]


def finalists():
    panel=dev_jobs()
    fit=phase_rows("fit",panel)
    prob=phase_rows("probability",panel)
    best_fits=rank(fit)[:3]
    best_probs=rank([r for r in prob if r["name"]!="base"])[:4]
    fit_table={r["name"]:r["fit"] for r in fit}
    prob_table={r["name"]:{**r["entropy"],"brotli":11} for r in prob}
    names=[("base","base"), *[(f,"base") for f in best_fits if f!="base"]]
    names.extend(("base",e) for e in best_probs)
    names.extend((f,e) for f in best_fits if f!="base" for e in best_probs[:2])
    result=[candidate(f if e=="base" else f+"__"+e,fit_table[f],prob_table[e]) for f,e in names]
    a6.write(STATE/"finalists.json",result)
    return result


def combined(job,setups,phase):
    source,prepared=make_prepared(job)
    rows=[]
    for fit_key in dict.fromkeys(json.dumps(s["fit"],sort_keys=True) for s in setups):
        fit=json.loads(fit_key)
        parts,frames=tuned.generate_fit(job,source,prepared,fit)
        for setup in setups:
            if setup["fit"]==fit:
                rows.append(measure(job,phase,setup,parts,frames,keep=True))
    for row in rows:
        row.update(voxels=int(source.size),source_sha256=tuned.hash_array(source))
    finish_screen(job,phase,rows)


def validation_configs():
    rows=phase_rows("combined",dev_jobs())
    selected=rank(rows)
    table={r["name"]:r for r in rows}
    configs=[candidate(n,table[n]["fit"],table[n]["entropy"]) for n in
             ["base",*[x for x in selected if x!="base"][:2]]]
    a6.write(STATE/"validation-configs.json",configs)
    return configs


def verify_case(job,phase,names):
    tuned.initialize()
    table={r["name"]:r for r in a6.read(table_file(phase,job))}
    source=tuned.read_source(job)
    for name in names:
        row=table[name]
        path=STATE/phase/job["case"]/(name+".stream")
        stream=path.read_bytes()
        if hashlib.sha256(stream).hexdigest()!=row["sha256"] or len(stream)!=row["bytes"]:
            raise ValueError(f"Invalid stream proof for {job['case']} {name}")
        restored=decode(stream,job["group"])
        if restored.dtype.str!="<i2" or restored.shape!=source.shape or not np.array_equal(restored,source):
            raise ValueError(f"Lossless decode failed for {job['case']} {name}")
        a6.write(path.with_suffix(".proof.json"),{**row,"exact":True})
        print("verified",phase,job["case"],name,flush=True)


def parallel(fn,panel,workers,*args):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(fn,job,*args) for job in panel]):
            future.result()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["fit","probability","combined","validate","verify"])
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    stage=args.stage
    if stage=="fit":
        parallel(fit_screen,dev_jobs(),args.workers)
    elif stage=="probability":
        parallel(entropy_screen,dev_jobs(),args.workers)
    elif stage=="combined":
        parallel(combined,dev_jobs(),args.workers,finalists(),stage)
    elif stage=="validate":
        parallel(combined,check_jobs(),args.workers,validation_configs(),stage)
    else:
        names=[s["name"] for s in a6.read(STATE/"validation-configs.json")]
        parallel(verify_case,dev_jobs(),args.workers,"combined",names)
        parallel(verify_case,check_jobs(),args.workers,"validate",names)


if __name__=="__main__":
    main()
