"""Evaluate frozen entropy recipes on the previously exposed formal cohorts."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import zip_longest
from zipfile import ZipFile

from capture_entropy import OUT, STATE, a6, profile, codec, hash_array, np
from evaluate_external import OUT as FORMAL, ARCHIVES, jpegxl, load_volume
from replay_entropy import Range, make_prefix, original_packets, decode_selected, REPLAY, jobs

DEST = OUT/"formal"


def freeze():
    choices={"mrnet":"P5-Magnitude-History", "ct":"E1"}
    selected={}
    for domain, mode in choices.items():
        proofs=[]
        for job in jobs("development"):
            if job["dataset"]!=domain:
                continue
            name=job["case"]
            source=(REPLAY/f"combined-mrnet-{name}.json" if domain=="mrnet"
                    else REPLAY/f"development-ct-{name}.json")
            trial=a6.read(source)["variants"][mode]
            proof=a6.read(OUT/f"verify-{domain}-{name}.json")
            if not proof["exact"] or proof["sha256"]!=trial["sha256"]:
                raise ValueError(f"Independent proof does not match {domain}/{name}")
            if proofs and recipe!=trial["recipe"]:
                raise ValueError("Codec recipe differs across paired cases")
            recipe=trial["recipe"]
            proofs.append(proof["sha256"])
        selected[domain]={"mode":mode,"recipe":recipe,"development_proofs":proofs}
    a6.write(OUT/"frozen-candidates.json",selected,immutable=True)
    return selected


class Pair:
    def __init__(self,settings,recipe):
        self.base=codec.vc.AdaptiveRange(settings)
        self.candidate=Range({**settings,**recipe.get("entropy",{})},recipe["mode"],recipe.get("k"))
        self.packets=[]
        self.sizes=[]

    def close(self):
        self.base.close()
        self.candidate.close()

    def frame(self,signed,static,k,detail,payload=None):
        initial=self.base.frame(signed,static,k,detail)
        self.packets.append(self.candidate.frame(signed,static,k,detail))
        self.sizes.append(len(initial))
        return initial


def encode_pair(source, job, recipe):
    preset=profile(job["arm"])
    integer=source.astype("<i2",copy=False)
    support=integer != preset["config"].get("constant_value",0)
    predictor=codec.Predictor(preset["config"],job["group"],"cuda",{},support,preset=preset)
    old=codec.entropy_state
    pair=Pair(preset["settings"]["entropy"],recipe)

    @contextmanager
    def pair_state(cfg,settings,measure=False):
        yield pair

    codec.entropy_state=pair_state
    try:
        baseline,_,_,_=codec.encode(integer,predictor,job["group"])
    finally:
        codec.entropy_state=old
        pair.close()
    prefix,parts,frames,_=original_packets(baseline,len(pair.packets))
    if pair.sizes!=[len(payload) for _,payload in frames]:
        raise ValueError("Paired range packet lengths differ")
    inner=b"".join([*parts,*(codec.PACK(x) for (h,_),data in zip(frames,pair.packets) for x in (h,data))])
    candidate=make_prefix(recipe)+prefix+codec.vc.imagecodecs.brotli_encode(inner,level=11)
    return baseline,candidate


def independent(job, basestream, candidate, expected, jpeg):
    proof=decode_selected(job,candidate.read_bytes(),expected)
    preset=profile(job["arm"])
    rebuilt,_=codec.decode(basestream.read_bytes(),"cuda",{},presets={job["dataset"]:preset},
                           expected_stream=(job["dataset"],job["group"]))
    if job["dataset"]=="mrnet":
        if not 0<=rebuilt.min()<=rebuilt.max()<=255:
            raise ValueError("MRNet E0 output outside uint8")
        rebuilt=rebuilt.astype("u1")
    if hash_array(rebuilt)!=expected or not jpeg["exact"]:
        raise ValueError("Control decoder or JPEG XL differed")
    return proof


def run():
    a6.impl.vc.pilot.initialize()
    selection=freeze()
    from summarize_entropy import summarize
    summarize()
    original=a6.read(FORMAL/"split.json")["datasets"]
    mr=[{**j,"arm":"M0"} for j in original["mrnet"]["test"] if j["group"]=="coronal"]
    ct=[{**j,"group":"CT-2","source_group":"CT-3","arm":"C2"} for j in original["ct"]["test"]]
    queue=[j for pair in zip_longest(mr,ct) for j in pair if j is not None]
    a6.write(DEST/"manifest.json",{"candidates":selection,"case_counts":{"mrnet":len(mr),"ct":len(ct)},
                                "historical_exposure":"Previously launched formal queue. This run applies frozen recipes.",
                                "ct_mode_tag":"Codec uses its CT-2 training-profile tag. Source scans here are CT-3.",
                                "cases":queue},immutable=True)
    proofs=defaultdict(list)
    with ExitStack() as stack, ProcessPoolExecutor(max_workers=1,initializer=a6.impl.vc.pilot.initialize) as decoder:
        archives={name:stack.enter_context(ZipFile(path)) for name,path in ARCHIVES.items()}
        for job in queue:
            name=job["dataset"]
            directory=STATE/"formal"/name/job["case"]
            proof=directory/"proof.json"
            if proof.exists():
                row=a6.read(proof)
                if row["job"]!=job or row["candidate_sha256"]!=a6.digest(directory/"candidate.stream"):
                    raise ValueError("Existing formal proof input differs")
            else:
                print("encoding",name,job["case"],flush=True)
                source,_=load_volume(archives[name],job)
                jpeg=jpegxl(source)
                baseline,candidate=encode_pair(source,job,selection[name]["recipe"])
                b_path,c_path=directory/"baseline.stream",directory/"candidate.stream"
                a6.atomic_data(b_path,baseline)
                a6.atomic_data(c_path,candidate)
                # The worker decodes both streams without reading source volumes.
                verified=decoder.submit(independent,job,b_path,c_path,hash_array(source),jpeg).result()
                row={"job":job,"voxels":int(source.size),"baseline_bytes":len(baseline),
                     "candidate_bytes":len(candidate),"jpegxl_bytes":jpeg["bytes"],
                     "candidate_sha256":verified["sha256"],"exact":verified["exact"]}
                a6.write(proof,row)
            proofs[name].append(row)
            totals={}
            for domain,rows in proofs.items():
                voxels=sum(r["voxels"] for r in rows)
                totals[domain]={"verified":len(rows),"target":len(mr) if domain=="mrnet" else len(ct)}
                for key in ("baseline","candidate","jpegxl"):
                    totals[domain][key+"_bpv"]=8*sum(r[key+"_bytes"] for r in rows)/voxels
            a6.write(DEST/"progress.json",totals)
            print("verified",name,job["case"],totals[name],flush=True)


if __name__=="__main__":
    run()

