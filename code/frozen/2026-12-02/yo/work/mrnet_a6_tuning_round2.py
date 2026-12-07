"""Encoder-only tuning of the existing A6 coefficient and local-scale packets."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
from functools import partial
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import mrnet_a6_tuning as prev
from mrnet_a6_tuning import a6, codec, np, lattice, refinement, texture

OUT = prev.OUT.with_name("mrnet-a6-tuning-round2")
STREAMS = prev.STREAMS.with_name("mrnet-a6-tuning-round2")
CONFIGS = {"offset": (False, 1, 1.), "offset-iter": (False, 2, .5),
           "dense-offset": (True, 2, .5)}
LENGTH = 15 - np.log2(np.arange(32769).clip(1))
CONTROL = prev.Parameters(**a6.read(prev.OUT/"selection.json")["params"])


def control(job, raw):
    case = job["case"]
    path = prev.stream_file(case, "combined")
    if path.is_file():
        record = a6.read(prev.proof_file(case, "combined"))
        assert record["source_sha256"] == lattice.hash_array(raw)
        data = path.read_bytes()
        assert record["sha256"] == codec.sha_bytes(data) and record["params"] == vars(CONTROL)
        return data
    return prev.tuned_encode(raw, CONTROL, prev.baseline(job, raw))


def refit(known, target):
    def samples(first):
        prev_error = np.zeros(known.shape[1:], "i4")
        for z, obs in enumerate(target):
            center, x, g, rough = lattice.design(known,z)
            if first is not None:
                center = lattice.predicted(center,x,g,first)
                error = obs - center
                x, _ = lattice.causal(error,prev_error)
                prev_error = error
            active = obs != 0
            yield x[active], (obs-center)[active], g[active], rough[active]
    data = list(samples(None))
    c1 = lattice.fit_regression(data,data[0][0].shape[-1])
    del data
    c2 = lattice.fit_regression(list(samples(c1)),8)
    return lattice.ZIP.compress(c1.tobytes()+c2.tobytes())


def tune_offsets(table, level, center, obs, gray, tile, start, penalty):
    gray_bias = start[:8].astype("i2")
    local = start[8:].astype("i2")
    shifts = (0,-1,1,-2,2,-3,3,-5,5,-8,8)
    def update(bias, groups, other):
        base = level + other
        costs = []
        choices = []
        for shift in shifts:
            candidate = (bias+shift).clip(-20,20)
            idx = (base+candidate[groups]).clip(0,35)
            freq = table[idx,center,obs] - table[idx,center,obs-1]
            cost = np.bincount(groups,weights=LENGTH[freq],minlength=len(bias))
            costs.append(cost + penalty*np.abs(candidate))
            choices.append(candidate)
        return np.take_along_axis(np.stack(choices),np.argmin(costs,axis=0)[None,:],axis=0)[0]
    gray_bias = update(gray_bias,gray,local[tile])
    local = update(local,tile,gray_bias[gray])
    return np.concatenate((gray_bias,local)).astype("i1")


def tune_plane(plane,tables,old,dense,iterations,penalty):
    known = np.ascontiguousarray(plane[:,:,::2])
    target = np.ascontiguousarray(plane[:,:,1::2])
    reader = codec.Reader(old)
    coefficients, mask, model_packet, cal_packet, side_packet = (bytes(reader.packet()) for _ in range(5))
    if dense:
        coefficients = refit(known,target)
    c1,c2 = texture.means(coefficients,known)
    model = np.frombuffer(lattice.UNZIP.decompress(model_packet),"i2").reshape(5,15)
    cal = lattice.UNZIP.decompress(cal_packet)
    tiles = lattice.tile_ids(known.shape[1:])
    stride = 9+int(tiles.max())
    sides = np.frombuffer(lattice.UNZIP.decompress(side_packet),"i1").reshape(len(known),stride)
    rows = []
    prev_error = np.zeros(known.shape[1:],"i4")
    for z, obs in enumerate(target):
        center,x,g,_ = lattice.design(known,z)
        base = lattice.predicted(center,x,g,c1)
        error = obs-base
        ar,activity = lattice.causal(error,prev_error)
        final = lattice.predicted(base,ar,g,c2)
        prev_error = error
        q = texture.quantized_scales(texture.texture(known,z,base),model)
        m = obs!=0
        level = np.take_along_axis(q,activity[...,None],axis=2)[...,0][m]
        rows.append((level,final[m],obs[m].astype("i4"),np.searchsorted(texture.GRAY_EDGES,base[m]),tiles[m]))
    best = old
    for _ in range(iterations):
        fit = texture.Fit()
        indices, new_sides = [], []
        for z,(level,center,obs,gray,tile) in enumerate(rows):
            table = texture.adjust(tables[z],cal)
            side = tune_offsets(table,level,center,obs,gray,tile,sides[z],penalty)
            index = (level+side[gray]+side[8+tile]).clip(0,35)
            fit.add(tables[z],index,center,obs)
            indices.append(index)
            new_sides.append(side)
        sides = np.stack(new_sides)
        cal = fit.finish()
        packets = [coefficients,mask,model_packet,lattice.ZIP.compress(cal),lattice.ZIP.compress(sides.tobytes())]
        for z,(_,center,obs,_,_) in enumerate(rows):
            table = texture.adjust(tables[z],cal)
            idx = indices[z]
            low = table[idx,center,obs-1]
            freq = table[idx,center,obs]-low
            buf = np.empty(3*len(obs)+16,"u1")
            start = texture.native().pack_symbols(len(obs),low.ctypes.data,freq.ctypes.data,buf.ctypes.data,len(buf))
            if start<0:
                raise ValueError("rANS packing failed")
            packets.append(buf[start:].tobytes())
        candidate = b"".join(map(codec.PACK,packets))
        if len(candidate)<len(best):
            best = candidate
    return best


def encode(job,tags):
    case = job["case"]
    raw = prev.source_for((case,job["member"]))
    folder = STREAMS/case
    folder.mkdir(parents=True,exist_ok=True)
    initial = control(job,raw)
    header, parts = refinement.unpack(initial)
    assert header[1]==4 and header[2:]==raw.shape
    prior = refinement.prior_table(parts[0],len(raw))
    rows = []
    tables = None
    for tag in tags:
        clock = perf_counter()
        stamp, stream = folder/(tag+".json"),folder/(tag+".stream")
        if stamp.exists():
            row = a6.read(stamp)
            assert a6.digest(stream)==row["sha256"] and row["source_sha256"]==lattice.hash_array(raw)
        else:
            if tables is None:
                tables = [refinement.cdf_for(p) for p in prior]
            details = [tune_plane(plane,tables,old,*CONFIGS[tag]) for plane,old in
                       zip(refinement.directional_planes(raw),parts[2:],strict=True)]
            data = refinement.combine(raw.shape,[*parts[:2],*details],4)
            a6.atomic_data(stream,data)
            row = dict(case=case,tag=tag,voxels=int(raw.size),bytes=len(data),previous=len(initial),
                       sha256=codec.sha_bytes(data),source_sha256=lattice.hash_array(raw),
                       seconds=round(perf_counter()-clock,2))
            a6.write(stamp,row)
        rows.append(row)
        print("encoded",case,tag,row["bytes"]-row["previous"],row["seconds"],flush=True)
    return rows


def verify(job,row):
    raw = prev.source_for((job["case"],job["member"]))
    data = (STREAMS/job["case"]/(row["tag"]+".stream")).read_bytes()
    assert codec.sha_bytes(data)==row["sha256"] and lattice.hash_array(raw)==row["source_sha256"]
    actual = refinement.decode(data)
    if actual.dtype!=raw.dtype or not np.array_equal(actual,raw):
        raise ValueError("Lossless verification failed for "+job["case"])
    return dict(row,exact=True)


def main():
    manifest, search, confirm = prev.cases()
    tests = manifest["cases"]
    assert len({j["case"] for j in [*search,*confirm,*tests]})==130
    OUT.mkdir(parents=True,exist_ok=True)
    a6.write(OUT/"protocol.json",dict(search=[j["case"] for j in search],confirm=[j["case"] for j in confirm],
             target_bpv=3.78,configs=CONFIGS,checkpoint=manifest["checkpoint"],split=manifest["split_sha256"],
             choice="Lowest sum of complete stream bytes on four training cases. Check on six other training cases, then freeze. Each detail packet retains smallest trial including control."),immutable=True)
    with ProcessPoolExecutor(3,initializer=prev.initialize) as enc, ProcessPoolExecutor(2,initializer=prev.initialize) as dec:
        def process(jobs,tags,check):
            pending = {enc.submit(encode,j,tags):j for j in jobs}
            rows, proofs = [], []
            for task in as_completed(pending):
                for row in task.result():
                    if check:
                        proofs.append(dec.submit(verify,pending[task],row))
                    else:
                        rows.append(row)
            for proof in as_completed(proofs):
                rows.append(proof.result())
            return rows
        screen = process(search,list(CONFIGS),False)
        totals = {tag:sum(r["bytes"] for r in screen if r["tag"]==tag) for tag in CONFIGS}
        winner = min(CONFIGS,key=totals.get)
        a6.write(OUT/"screen.json",dict(rows=screen,bytes=totals,winner=winner))
        confirmation = process(confirm,[winner],True)
        assert sum(r["bytes"] for r in confirmation)<=sum(r["previous"] for r in confirmation)
        a6.write(OUT/"selection.json",dict(tag=winner,config=CONFIGS[winner],verification=confirmation),immutable=True)
        official = []
        for at in range(0,len(tests),6):
            official.extend(process(tests[at:at+6],[winner],True))
            a6.write(OUT/"progress.json",dict(verified=len(official),total=120))
            print("verified",len(official),"/120",flush=True)
    assert len({r["case"] for r in official})==len(official)==120
    for r in official:
        proof = a6.read(prev.FORMAL_STREAMS/r["case"]/"proof.json")
        assert r["source_sha256"]==proof["source_sha256"] and r["voxels"]==proof["voxels"]
        r["jpegxl"] = proof["jpegxl_bytes"]
    official.sort(key=lambda r:r["case"])
    prev.write_rows(OUT/"test-volumes.csv",official)
    voxels = sum(r["voxels"] for r in official)
    totals = {k:sum(r[k] for r in official) for k in ("bytes","previous","jpegxl")}
    assert totals["previous"]==a6.read(prev.OUT/"summary.json")["bytes"]
    bpv = {k:8*v/voxels for k,v in totals.items()}
    report = dict(config=winner,verified=len(official),voxels=voxels,totals=totals,bpv=bpv,
                  reached_target=bpv["bytes"]<=3.78,quota_bytes=voxels*378//800,
                  shared_bytes=manifest["shared_bytes"],amortized_bpv=8*(totals["bytes"]+manifest["shared_bytes"])/voxels,
                  wins_jpegxl=sum(r["bytes"]<r["jpegxl"] for r in official))
    a6.write(OUT/"summary.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
