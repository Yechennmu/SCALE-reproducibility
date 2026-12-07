"""Check published single-volume streams and independently repeat one run per sequence."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from io import StringIO
import json
from pathlib import Path
import sys

from evaluate_external import RELEASE_ROOT, a6, np
import evaluate_pilot as pilot

WORK = Path(__file__).resolve().parent
STATE = WORK/"a6-single-sequence"
OUT = WORK.parent/"outputs/a6-single-sequence"
SERIES = {"brats":("t1","t1ce","t2","flair"), "ixi":("T2","PD")}


def jobs():
    result = []
    protocol = a6.read(a6.impl.DOMAINS/"frozen-test-protocol.json")
    for dataset,stem in (("brats","full"),("ixi","ixi-full")):
        manifest = a6.read(a6.HERE/f"{stem}-manifest.json")
        assert manifest["release_sha256"] == a6.digest(a6.RELEASE)
        batch = [j for j in manifest["volumes"] if j["dataset"] == dataset]
        keys = [pilot.volume_id(j) for j in batch]
        assert len(set(keys))==len(keys) and keys==list(map(tuple,protocol["datasets"][dataset]["test"]))
        result.extend(batch)
    return result


def sample_jobs(all_jobs):
    selected = []
    for ds,modes in SERIES.items():
        for mode in modes:
            candidates = [j for j in all_jobs if j["dataset"]==ds and j["modality"]==mode]
            if ds=="brats" and mode=="flair":
                candidates = [j for j in candidates if a6.read(pilot.proof_path(j))["dtype"]=="<f4"]
            if ds=="ixi" and mode=="PD":
                extra = a6.read(a6.HERE/"ixi-full-manifest.json")["standalone_cases"]
                candidates = [j for j in candidates if j["case"] in extra]
            selected.append(candidates[0])
    return selected


def path_for(j):
    return STATE/j["dataset"]/j["case"]/(j["modality"]+".stream")


def repeat_encode(j):
    ds,_,mode = pilot.volume_id(j)
    src = pilot.load(j)
    assert a6.impl.sha_bytes(src)==j["sha256"]
    data,_ = a6.encode_volume(src,ds,mode)
    a6.atomic_data(path_for(j),data)
    print("encoded",ds,j["case"],mode,len(data),flush=True)


def repeat_decode(j):
    ds,case,mode = pilot.volume_id(j)
    data = path_for(j).read_bytes()
    restored = a6.decode_volume(data,expected=(ds,mode))
    src = pilot.load(j)
    assert restored.shape==src.shape and restored.dtype==src.dtype
    assert np.array_equal(restored.view("u1"),src.view("u1")) and a6.impl.sha_bytes(restored)==j["sha256"]
    proof = a6.read(pilot.proof_path(j))
    match = a6.impl.sha_bytes(data)==proof["stream_sha256"]
    print("verified",ds,case,mode,len(data),"byte_identical",match,flush=True)
    return dict(dataset=ds,case=case,modality=mode,exact=True,bytes=len(data),original_bytes=proof["bytes"],
                byte_identical=match,sha256=a6.impl.sha_bytes(data),voxel_sha256=j["sha256"])


def repeat():
    batch = sample_jobs(jobs())
    with ProcessPoolExecutor(2,initializer=a6.initialize) as enc, ProcessPoolExecutor(1,initializer=a6.initialize) as dec:
        encodings = [(enc.submit(repeat_encode,j),j) for j in batch]
        checks = []
        for future,j in encodings:
            future.result()
            checks.append(dec.submit(repeat_decode,j))
        samples = [f.result() for f in checks]
    a6.write(OUT/"rerun.json",samples)


def audit_one(j):
    ds,case,mode = pilot.volume_id(j)
    proof = a6.read(pilot.proof_path(j))
    stream = pilot.folder(j)/(mode+".stream")
    data = stream.read_bytes()
    assert proof["job"]==j and proof["release_sha256"]==RELEASE_SHA and proof["exact"]
    assert len(data)==proof["bytes"] and data.startswith(a6.impl.MAGIC)
    assert proof["stream_sha256"]==proof["decode"]["stream_sha256"]==a6.impl.sha_bytes(data)
    top = a6.impl.Reader(data[len(a6.impl.MAGIC):])
    assert len(top.packet())>0
    top.packet()
    inner = a6.impl.Reader(a6.impl.unwrap_brotli(top.b[top.at:]))
    hdr = json.loads(bytes(inner.packet()))
    assert hdr["mode"]==mode and hdr["config"]==PRESETS[ds]["config"]
    assert hdr["refs"]==[None,None] and hdr["config"]["support"]=="independent"
    assert hdr["assets"]=={k:v["sha256"] for k,v in PRESETS[ds]["assets"].items()}
    assert proof["decode"]["shape"]==proof["shape"]==hdr["shape"]
    assert proof["decode"]["dtype"]==proof["dtype"]==hdr["dtype"]
    src = pilot.load(j)
    assert list(src.shape)==hdr["shape"] and src.dtype.str==hdr["dtype"] and src.size==j["voxels"]
    assert a6.impl.sha_bytes(src)==proof["decode"]["sha256"]==j["sha256"]
    jpeg = a6.read(RELEASE_ROOT/"work/brats-ixi-round3/jpegxl"/ds/case/(mode+".json"))
    jpeg_file = Path(jpeg["path"])
    assert jpeg["exact"] and jpeg["source_sha"]==j["sha256"] and jpeg["voxels"]==j["voxels"]
    assert jpeg_file.stat().st_size==jpeg["bytes"]==j["jpegxl_bytes"]
    assert a6.digest(jpeg_file)==jpeg["stream_sha"]
    return dict(dataset=ds,case=case,modality=mode,dtype=src.dtype.str,shape="x".join(map(str,src.shape)),
                voxels=src.size,a6_bytes=len(data),jpegxl_bytes=jpeg["bytes"],a6_bpv=8*len(data)/src.size,
                jpegxl_bpv=8*jpeg["bytes"]/src.size,external_reference_count=0,exact=True,
                voxel_sha256=j["sha256"],a6_stream_sha256=proof["stream_sha256"],jpegxl_stream_sha256=jpeg["stream_sha"])


def agg(rows):
    v,a,j = (sum(r[k] for r in rows) for k in ("voxels","a6_bytes","jpegxl_bytes"))
    return dict(cases=len({r["case"] for r in rows}),volumes=len(rows),voxels=v,a6_bytes=a,jpegxl_bytes=j,
                a6_bpv=8*a/v,jpegxl_bpv=8*j/v,savings_pct=100*(1-a/j),
                wins=sum(r["a6_bytes"]<r["jpegxl_bytes"] for r in rows),
                ties=sum(r["a6_bytes"]==r["jpegxl_bytes"] for r in rows))


def provenance():
    """Match the release, single-sequence and older Round 3 streams by source volume."""
    def read_csv(path):
        with path.open(newline="",encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    single = {(r["dataset"],r["case"],r["modality"]):r for r in read_csv(OUT/"volumes.csv")}
    published = {}
    for ds,stem in (("brats","full"),("ixi","ixi-full")):
        for r in read_csv(a6.HERE/f"{stem}-volumes.csv"):
            if r["dataset"]==ds:
                published[ds,r["case"],r["modality"]] = r
    history = {(r["dataset"],r["case"],r["mode"]):r for r in a6.read(a6.impl.DOMAINS/"test-volumes.json")}
    xi = a6.read(a6.HERE/"ixi-full-manifest.json")
    paired = set(xi["paired_cases"])
    protocol = a6.read(a6.impl.DOMAINS/"frozen-test-protocol.json")
    assert set(single)==set(published)==set(history) and len(single)==734

    def check(job):
        key = pilot.volume_id(job)
        ds,case,mode = key
        s,p,old = single[key],published[key],history[key]
        assert s["voxel_sha256"]==p["sha256"]==old["source_sha"]==job["sha256"]
        assert int(s["voxels"])==int(p["voxels"])==old["voxels"]==job["voxels"]
        data = (pilot.folder(job)/(mode+".stream")).read_bytes()
        assert data.startswith(a6.impl.MAGIC) and len(data)==int(s["a6_bytes"])==int(p["bytes"])
        assert a6.impl.sha_bytes(data)==s["a6_stream_sha256"]==p["stream_sha256"]
        outer = a6.impl.Reader(data[len(a6.impl.MAGIC):])
        assert len(outer.packet())>0
        outer.packet()
        inner = a6.impl.Reader(a6.impl.unwrap_brotli(outer.b[outer.at:]))
        h = json.loads(bytes(inner.packet()))
        assert h["mode"]==mode and h["refs"]==[None,None] and not h["config"]["m2"]
        arm = protocol["selection"][ds]["arm"]
        folder = RELEASE_ROOT/"work/brats-ixi-round3/cases"/ds/arm/case
        proof = a6.read(folder/"cuda-cuda.json")
        encoded,decoded = proof["encoded"][mode],proof["decoded"][mode]
        archive = (folder/(mode+".cuda.stream")).read_bytes()
        assert archive.startswith(b"MRI3DOM1") and proof["exact"] and old["exact"]
        assert len(archive)==old["bytes"]==encoded["bytes"]
        assert a6.impl.sha_bytes(archive)==old["sha"]==encoded["sha"]==decoded["sha"]
        assert decoded["voxels_sha"]==encoded["source_sha"]==job["sha256"]
        meta = json.loads(bytes(a6.impl.Reader(archive[8:]).packet()))
        assert meta["dataset"]==ds and meta["modality"]==mode
        is_extra = ds=="ixi" and case not in paired
        expected = protocol["datasets"][ds]["references"]["standalone" if is_extra else mode]
        assert meta["ref_names"]==encoded["references"]==expected
        assert [v is not None for v in meta["reference_hashes"]]==[v is not None for v in expected]
        return {"dataset":ds,"extra":is_extra,"voxels":old["voxels"],"a6":len(data),
                "round3":len(archive),"round3_references":int(any(expected))}

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(check,jobs()))
    groups = {"brats":[r for r in rows if r["dataset"]=="brats"],
              "ixi_paired":[r for r in rows if r["dataset"]=="ixi" and not r["extra"]],
              "ixi_additional":[r for r in rows if r["extra"]],
              "ixi_all":[r for r in rows if r["dataset"]=="ixi"]}
    result = {}
    for name,group in groups.items():
        voxels = sum(r["voxels"] for r in group)
        result[name] = dict(volumes=len(group),voxels=voxels,a6_reused=len(group),a6_with_references=0,
                            round3_with_references=sum(r["round3_references"] for r in group),
                            a6_bpv=8*sum(r["a6"] for r in group)/voxels,
                            round3_bpv=8*sum(r["round3"] for r in group)/voxels)
    a6.write(OUT/"provenance.json",result)
    print(json.dumps(result,indent=2))


def audit():
    global RELEASE_SHA,PRESETS
    PRESETS = a6.presets()
    RELEASE_SHA = a6.digest(a6.RELEASE)
    with ThreadPoolExecutor(4) as pool:
        rows = []
        for row in pool.map(audit_one,jobs()):
            rows.append(row)
            if len(rows)%100==0:
                print("audited",len(rows),flush=True)
    totals = {}
    for ds,modes in SERIES.items():
        cohort = [r for r in rows if r["dataset"]==ds]
        totals[ds] = {mode:agg([r for r in cohort if r["modality"]==mode]) for mode in modes}
        totals[ds]["all"] = agg(cohort)
    assert len(rows)==734
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    a6.atomic_data(OUT/"volumes.csv",buf.getvalue().encode("utf8"))
    a6.write(OUT/"summary.json",totals)


def report():
    stats = a6.read(OUT/"summary.json")
    samples = a6.read(OUT/"rerun.json")
    assert len(samples)==6 and all(s["exact"] for s in samples)
    display = {"brats":"BraTS 2021","ixi":"IXI","t1":"T1","t1ce":"T1ce","t2":"T2","flair":"FLAIR","all":"合计"}
    lines = ["# A6 对 BraTS 2021 和 IXI 的单序列无损压缩", "",
             "采用 masklink-a6-v1 发布版，每个数据集加载自己的 213,602 参数校正网络。"
             "按既定测试划分，每个病例的每个序列作为一份原始三维体素数组输入，码流单独包含该序列的空间掩码。", "",
             "| 数据集 | 序列 | 卷数 | A6 bpv | JPEG XL bpv | A6 节省 | A6 逐卷胜出 |","|---|---|---:|---:|---:|---:|---:|"]
    for ds,modes in SERIES.items():
        for mode in (*modes,"all"):
            r=stats[ds][mode]
            lines.append(f"| {display[ds]} | {display.get(mode,mode)} | {r['volumes']} | {r['a6_bpv']:.5f} | "
                         f"{r['jpegxl_bpv']:.5f} | {r['savings_pct']:.2f}% | {r['wins']}/{r['volumes']} |")
    n = sum(s["byte_identical"] for s in samples)
    lines.extend(["", "BraTS 2021 为 125 人、4 序列。IXI 沿用发布版 T2/PD 测试清单，包括 116 人的 232 个配对网格卷，"
                  "另纳入 1 人的 2 个单独列入清单的卷。", "",
                  "码率按 8 倍物理文件总字节数除以原始总体素数计算，计入卷内侧信息与浮点原始位模式的恢复数据。"
                  "JPEG XL 使用既有同源逐切片对照。表中共享模型、解码库及 NIfTI 元数据另计。", "",
                  f"本次核对既有 734 个码流的文件哈希、实际字节、码流头、源体素和既有独立解码证明。"
                  f"734 个码流的两个跨序列参考字段均为空。另对六种序列各重新编码一卷，并在独立进程解码，"
                  f"6/6 与原始体素逐字节相同，{n}/6 重新编码的文件与存档逐字节相同。", "",
                  "逐卷明细见 volumes.csv，六卷复跑的病例和指纹见 rerun.json。", ""])
    if (OUT/"provenance.json").exists():
        origin = a6.read(OUT/"provenance.json")
        lines += ["## A6 与历史联合编码的来源核对", "",
                  "上表复用 A6 发布评测的同一批独立码流。逐卷核对源体素指纹、文件字节数和码流 SHA-256 后，确认 734 份 A6 码流的跨序列参考字段全部为空。IXI 的“配对”指同一病例进入队列的 T2 和 PD。", "",
                  "| 同一队列 | 卷数 | 发布版 A6 独立编码 bpv | 旧版 Round 3 bpv | 旧版实际引用其他序列的卷数 |",
                  "|---|---:|---:|---:|---:|"]
        for key,label in (("brats","BraTS 四序列"),("ixi_paired","IXI 配对"),("ixi_additional","IXI 补充单序列"),("ixi_all","IXI 全部")):
            r = origin[key]
            lines.append(f"| {label} | {r['volumes']} | {r['a6_bpv']:.6f} | {r['round3_bpv']:.6f} | {r['round3_with_references']} |")
        lines += ["", "旧版 Round 3 使用 M2。BraTS 的 T2 引用 T1，FLAIR 引用 T1 和 T2。IXI 配对病例的 PD 引用 T2。"
                  "两列均按全部存储体素计算。两版预测器配置有差异，跨序列参考本身的收益需要同一模型开关参考的配对实验。", "",
                  "以上 A6 独立码流按每卷一张掩码计费。同病例共享一张掩码的 A6 结果另列，见[共享掩码核算](../a6-shared-support/results.md)。", ""]
    (OUT/"results.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    {"repeat":repeat,"audit":audit,"provenance":provenance,"report":report}[sys.argv[1]]()
