"""Tune the MRNet Coronal codec with its frozen neural A6 anchor."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from csv import DictWriter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import sha256
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import mrnet_lattice as lattice
import mrnet_refinement as refinement
import mrnet_texture_scale as texture
from mrnet_final_tuning import finish_with_pseudocount, prior_with_sigma
from mrnet_uint8 import make_preset, profile
from run_mrnet_coronal_formal import OUT as FORMAL, SCRATCH as FORMAL_STREAMS, initialize, load_case

a6, codec, np = refinement.a6, refinement.codec, refinement.np
WORK = Path(__file__).resolve().parent
OUT = WORK.parent/"outputs/mrnet-a6-tuning"
STREAMS = WORK/"mrnet-a6-tuning"
OLD_DEVELOPMENT = WORK/"mrnet-refinement"
OLD_CONFORM = WORK.parent/"outputs/mrnet-coronal-refinement"


@dataclass(frozen=True)
class Parameters:
    sigma: float = 3.0
    cdf_count: int = 36
    gray_count: int = 24
    tile_count: int = 16
    anchor_stride: int = 2
    anchor_ridge: float = 24.
    anchor_floor: float = 32.


BASE = Parameters()
SCREEN = {
    "baseline": BASE,
    "prior-1": replace(BASE, sigma=1.),
    "prior-1.5": replace(BASE, sigma=1.5),
    "prior-5": replace(BASE, sigma=5.),
    "cdf-8": replace(BASE, cdf_count=8),
    "cdf-96": replace(BASE, cdf_count=96),
    "scale-low": replace(BASE, gray_count=8, tile_count=4),
    "scale-high": replace(BASE, gray_count=72, tile_count=48),
    "anchor-dense": replace(BASE, anchor_stride=1, anchor_ridge=12.),
    "anchor-robust": replace(BASE, anchor_stride=1, anchor_floor=12., anchor_ridge=32.),
    "anchor-regularized": replace(BASE, anchor_ridge=96.),
}


def scale_offsets(levels, base, activity, tile, error, mask, params):
    bands = np.searchsorted(texture.GRAY_EDGES, base)
    level = np.take_along_axis(levels, activity[..., None], axis=2)[..., 0][mask]
    key = bands[mask]
    ratio = error[mask]/texture.MEANS[level.clip(0, 35)]
    gray = texture.offsets(np.bincount(key, weights=ratio, minlength=8),
                           np.bincount(key, minlength=8), params.gray_count)
    ratio = error[mask]/texture.MEANS[(level+gray[key]).clip(0, 35)]
    tiles = tile[mask]
    tile_count = int(tile.max())+1
    local = texture.offsets(np.bincount(tiles, weights=ratio, minlength=tile_count),
                            np.bincount(tiles, minlength=tile_count), params.tile_count)
    return gray.tobytes()+local.tobytes()


def tuned_encode(source, params, coarse_reference):
    """Rebuild the four physical packets using encoder-side parameters."""
    header, reference = refinement.unpack(coarse_reference)
    if source.shape != header[2:] or source.dtype != np.uint8:
        raise ValueError("Reference geometry differs")
    changes = {key for key, value in asdict(params).items() if value != getattr(BASE, key)}
    if not changes:
        return coarse_reference
    prior = reference[0]
    if "sigma" in changes:
        prior = refinement.ZIP.compress(prior_with_sigma(source,params.sigma))
    table = refinement.prior_table(prior,len(source))
    anchor = reference[1]
    if changes.intersection({"sigma","anchor_stride","anchor_ridge","anchor_floor"}):
        preset = make_preset(0)
        preset["settings"].update(fit_stride=params.anchor_stride,ridge=params.anchor_ridge,
                                  floor=params.anchor_floor)
        with patch.object(lattice,"make_preset",return_value=preset):
            anchor = lattice.anchor_encode(np.ascontiguousarray(source[:,::2,::2]),table.tobytes())
    detail = reference[2:]
    if changes.intersection({"sigma","cdf_count","gray_count","tile_count"}):
        with ExitStack() as stack:
            if params.cdf_count != BASE.cdf_count:
                stack.enter_context(patch.object(texture.Fit,"finish",
                    lambda fit: finish_with_pseudocount(fit,params.cdf_count)))
            if (params.gray_count,params.tile_count)!=(BASE.gray_count,BASE.tile_count):
                stack.enter_context(patch.object(texture,"fit_offsets",
                    lambda *args: scale_offsets(*args,params)))
            tables = [refinement.cdf_for(p) for p in table]
            tuned = []
            for plane, old in zip(refinement.directional_planes(source),detail,strict=True):
                known = np.ascontiguousarray(plane[:,:,::2])
                target = np.ascontiguousarray(plane[:,:,1::2])
                # encode_plane expects the pre-reordering mask in its input prefix.
                reader = codec.Reader(old)
                coefficients = codec.PACK(bytes(reader.packet()))
                ordered_mask = bytes(reader.packet())
                original_prefix = coefficients+codec.PACK(codec.mask_pack(target!=0))
                import mrnet_mask_order
                with patch.object(mrnet_mask_order,"encode",return_value=ordered_mask):
                    tuned.append(texture.encode_plane(known,target,table,tables,original_prefix,True))
            detail = tuned
    return refinement.combine(source.shape,[prior,anchor,*detail],4)


@lru_cache(maxsize=1)
def source_for(job_key):
    case,member = job_key
    return load_case(dict(dataset="mrnet",case=case,member=member))


def stream_file(case, tag):
    return STREAMS/case/(tag+".stream")


def proof_file(case, tag):
    return STREAMS/case/(tag+".json")


def baseline(job, raw):
    case = job["case"]
    reference = proof_file(case,"baseline")
    path = stream_file(case,"baseline")
    if reference.is_file():
        record = a6.read(reference)
        assert record["source_sha256"]==lattice.hash_array(raw) and record["sha256"]==a6.digest(path)
        return path.read_bytes()
    if int(case)>=1130:
        frozen = FORMAL_STREAMS/case
        proof = a6.read(frozen/"proof.json")
        data = (frozen/"selected.stream").read_bytes()
        assert proof["source_sha256"]==lattice.hash_array(raw)
        assert proof["exact"] and codec.sha_bytes(data)==proof["selected_sha256"]
    else:
        data = refinement.encode(raw,4)
        old = OLD_DEVELOPMENT/case/"scale-mask.stream"
        proof_path = OLD_CONFORM/(case+"-scale-mask.json")
        if old.exists() and proof_path.exists():
            proof = a6.read(proof_path)
            assert proof["exact"] and old.read_bytes()==data
    a6.atomic_data(path,data)
    a6.write(reference,dict(case=case,tag="baseline",params=asdict(BASE),voxels=int(raw.size),
                            bytes=len(data),sha256=codec.sha_bytes(data),source_sha256=lattice.hash_array(raw)))
    return data


def encode_job(job, configs):
    case = job["case"]
    raw = source_for((case,job["member"]))
    data = baseline(job,raw)
    control = a6.read(proof_file(case,"baseline"))
    rows = []
    for tag, params in configs.items():
        if params==BASE:
            rows.append(dict(control,tag=tag))
            continue
        stream, proof = stream_file(case,tag), proof_file(case,tag)
        if proof.exists():
            record = a6.read(proof)
            assert record["params"]==asdict(params) and record["source_sha256"]==control["source_sha256"]
            assert record["sha256"]==a6.digest(stream)
        else:
            candidate = tuned_encode(raw,params,data)
            a6.atomic_data(stream,candidate)
            record = dict(control,tag=tag,params=asdict(params),bytes=len(candidate),
                          sha256=codec.sha_bytes(candidate))
            a6.write(proof,record)
        rows.append(record)
        print("encoded",case,tag,record["bytes"],flush=True)
    return rows


def verify_job(job, row):
    raw = source_for((job["case"],job["member"]))
    tag = "baseline" if row["params"]==asdict(BASE) else row["tag"]
    path = stream_file(job["case"],tag)
    data = path.read_bytes()
    assert len(data)==row["bytes"] and codec.sha_bytes(data)==row["sha256"]
    assert lattice.hash_array(raw)==row["source_sha256"]
    stamp = path.with_suffix(".verified.json")
    if stamp.exists():
        assert a6.read(stamp)==row["sha256"]
    else:
        restored = refinement.decode(data)
        if restored.dtype!=raw.dtype or not np.array_equal(restored,raw):
            raise ValueError(f"{job['case']} {tag} failed exact recovery")
        a6.write(stamp,row["sha256"])
    return dict(row,exact=True)


def ranked(rows):
    totals = {}
    for row in rows:
        totals[row["tag"]] = totals.get(row["tag"],0)+row["bytes"]
    return sorted(totals,key=lambda t:(totals[t],t!="baseline",t)), totals


def combined(rows):
    order,_ = ranked(rows)
    picks = {}
    for prefix in ("prior-","cdf-","scale-","anchor-"):
        tag = next(t for t in order if t.startswith(prefix) or t=="baseline")
        picks.update({k:v for k,v in asdict(SCREEN[tag]).items() if v!=getattr(BASE,k)})
    return replace(BASE,**picks)


def write_rows(path, rows):
    buffer = StringIO(newline="")
    csv = DictWriter(buffer,fieldnames=list(rows[0]))
    csv.writeheader()
    csv.writerows(rows)
    a6.atomic_data(path,buffer.getvalue().encode("utf-8"))


def cases():
    manifest = a6.read(FORMAL/"manifest.json")
    original = WORK.parent/"outputs/masklink-a6-from-scratch/split.json"
    assert a6.digest(original)==manifest["split_sha256"]
    assert profile("M0")["assets"]["calibrator"]==manifest["checkpoint"]
    train = {r["case"]:r for r in a6.read(original)["datasets"]["mrnet"]["train"] if r["group"]=="coronal"}
    seeded = sorted(set(train)-{"0017","0685"},key=lambda c:sha256(f"mrnet-a6-coronal:{c}".encode()).digest())
    search = [train[c] for c in ["0017","0685",*seeded[:2]]]
    confirm = [train[c] for c in seeded[2:8]]
    return manifest, search, confirm


def compare(rows, jobs, configs):
    groups = {tag:{r["case"]:r for r in rows if r["tag"]==tag} for tag in configs}
    expected = {j["case"] for j in jobs}
    assert all(set(g)==expected for g in groups.values())
    return groups


def report(results, winner, development, confirmation, manifest):
    official = FORMAL_STREAMS
    rows = []
    for r in sorted(results,key=lambda r:r["case"]):
        baseline = a6.read(official/r["case"]/"proof.json")
        assert r["source_sha256"]==baseline["source_sha256"] and r["voxels"]==baseline["voxels"] and r["exact"]
        rows.append(dict(r,baseline_bytes=baseline["selected_bytes"],jpegxl_bytes=baseline["jpegxl_bytes"]))
    voxels = sum(r["voxels"] for r in rows)
    totals = {key:sum(r[key] for r in rows) for key in ("bytes","baseline_bytes","jpegxl_bytes")}
    summary = dict(winner=winner,verified=len(rows),voxels=voxels,**totals,
                   bpv={k:8*v/voxels for k,v in totals.items()},
                   wins_jpegxl=sum(r["bytes"]<r["jpegxl_bytes"] for r in rows),
                   target_hits=sum(8000*r["bytes"]<=3461*r["voxels"] for r in rows),
                   amortized_bpv=8*(totals["bytes"]+manifest["shared_bytes"])/voxels)
    a6.write(OUT/"summary.json",summary)
    write_rows(OUT/"test-volumes.csv",rows)
    a6.write(OUT/"development.json",dict(screen=development,confirmation=confirmation))
    bpv = summary["bpv"]
    lines = ["# MRNet Coronal A6 神经版调参","",
        "使用从头训练的 M0 权重参与粗层锚点预测。参数按训练池内四卷筛选并在另六卷确认。两个面板与正式 120 卷互斥。"
        "除原诊断留出的两卷外，训练域病例可能参与 M0 拟合。正式队列已有前期评测记录。","",
        f"冻结配置为 `{winner['tag']}`，参数为 `{winner['params']}`。","",
        "| 120 卷评测 | bpv |","|---|---:|",
        f"| 调参后 A6 | {bpv['bytes']:.6f} |",f"| 原 A6 | {bpv['baseline_bytes']:.6f} |",
        f"| JPEG XL | {bpv['jpegxl_bytes']:.6f} |","",
        f"共 {len(rows)} 卷通过独立进程逐体素无损校验。相对原 A6 节省 {100*(1-totals['bytes']/totals['baseline_bytes']):.3f}%，"
        f"{summary['wins_jpegxl']}/120 卷小于 JPEG XL，{summary['target_hits']}/120 卷达到 3.461 bpv。"
        f"计入共享资源后为 {summary['amortized_bpv']:.6f} bpv。",""]
    a6.atomic_data(OUT/"results.md","\n".join(lines).encode("utf-8"))
    print(summary,flush=True)


def run(workers):
    manifest, search, confirm = cases()
    a6.write(OUT/"protocol.json",dict(checkpoint=manifest["checkpoint"],split=manifest["split_sha256"],
             search=[j["case"] for j in search],confirm=[j["case"] for j in confirm],
             screen={tag:asdict(p) for tag,p in SCREEN.items()},
             selection="Best individual candidate and combined candidate on the confirmation panel, with baseline eligible",
             objective="total complete physical stream bytes for each matched cohort"),immutable=True)
    with ProcessPoolExecutor(workers,initializer=initialize) as encoder, \
            ProcessPoolExecutor(min(2,workers),initializer=initialize) as decoder:
        def encode_batch(jobs, configurations):
            tasks = [encoder.submit(encode_job,j,configurations) for j in jobs]
            return [r for f in as_completed(tasks) for r in f.result()]

        def verify_batch(jobs, rows):
            by_case = {j["case"]:j for j in jobs}
            tasks = [decoder.submit(verify_job,by_case[r["case"]],r) for r in rows]
            results = []
            for f in as_completed(tasks):
                row = f.result()
                results.append(row)
                print("verified",len(results),len(tasks),row["case"],row["tag"],flush=True)
            return results

        development = encode_batch(search,SCREEN)
        compare(development,search,SCREEN)
        order, totals = ranked(development)
        a6.write(OUT/"screen.json",dict(order=order,bytes=totals,rows=development))
        finalists = {"baseline":BASE}
        if order[0]!="baseline":
            finalists[order[0]] = SCREEN[order[0]]
        merged = combined(development)
        if merged not in finalists.values():
            finalists["combined"] = merged
        confirmation = verify_batch(confirm,encode_batch(confirm,finalists))
        compare(confirmation,confirm,finalists)
        pick, points = ranked(confirmation)
        winner = dict(tag=pick[0],params=asdict(finalists[pick[0]]),confirmation_bytes=points)
        a6.write(OUT/"selection.json",winner,immutable=True)
        print("frozen",winner,flush=True)
        test = manifest["cases"]
        # Bound encode and verification queues so successes are available during the run.
        completed = []
        for at in range(0,len(test),workers*3):
            batch = test[at:at+workers*3]
            completed.extend(verify_batch(batch,encode_batch(batch,{pick[0]:finalists[pick[0]]})))
            a6.write(OUT/"progress.json",dict(verified=len(completed),target=120))
    assert len(completed)==120
    report(completed,winner,development,confirmation,manifest)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    run(args.workers)
