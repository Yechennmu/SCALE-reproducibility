"""Score the fixed anchor substitution against the previously audited 120 streams."""
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import StringIO
from zipfile import ZipFile, ZIP_DEFLATED
from mrnet_anchor_study import OUT, STATE, WORK, a6, np, encode, decode, hash_array, unpack
from evaluate_external import ARCHIVES, load_volume
from run_mrnet_coronal_formal import initialize

OLD = WORK/"mrnet-coronal-formal"
BASE_OUT = OUT.parent/"mrnet-coronal-formal"


def one(job, op):
    case = job["case"]
    new_file = STATE/"formal"/f"{case}.stream"
    old_file = OLD/case/"selected.stream"
    ref = a6.read(OLD/case/"proof.json")
    if a6.digest(old_file)!=ref["selected_sha256"] or not ref["exact"]:
        raise ValueError("Frozen reference mismatch")
    with ZipFile(ARCHIVES["mrnet"]) as archive:
        src = load_volume(archive, job)[0]
    if hash_array(src)!=ref["source_sha256"]:
        raise ValueError("Input volume mismatch")
    old = old_file.read_bytes()
    if op=="encode":
        a6.atomic_data(new_file,encode(src,"raster",old))
        return None
    data = new_file.read_bytes()
    rec = decode(data)
    if rec.dtype!=src.dtype or not np.array_equal(rec,src):
        raise ValueError(f"Voxel mismatch for {case}")
    _,a = unpack(old)
    header,b = unpack(data)
    if header[1]!=0 or a[0]!=b[0] or a[2:]!=b[2:] or len(old)-len(data)!=len(a[1])-len(b[1]):
        raise ValueError(f"Byte ledger mismatch for {case}")
    jxl = OLD/case/"jpegxl.stream"
    if a6.digest(jxl)!=ref["jpegxl_sha256"] or jxl.stat().st_size!=ref["jpegxl_bytes"]:
        raise ValueError("JPEG XL reference mismatch")
    row = dict(case=case,voxels=src.size,baseline_bytes=len(old),candidate_bytes=len(data),
               baseline_anchor=len(a[1]),candidate_anchor=len(b[1]),jpegxl_bytes=ref["jpegxl_bytes"],
               source_sha256=ref["source_sha256"],baseline_sha256=ref["selected_sha256"],
               stream_sha256=a6.digest(new_file),jpegxl_sha256=ref["jpegxl_sha256"],exact=True)
    a6.write(STATE/"formal"/f"{case}.json",row)
    return row


def aggregate(rows,shared):
    voxels = sum(r["voxels"] for r in rows)
    size = {k:sum(r[k] for r in rows) for k in
            ("baseline_bytes","candidate_bytes","jpegxl_bytes","baseline_anchor","candidate_anchor")}
    old,new,jxl = (size[k] for k in ("baseline_bytes","candidate_bytes","jpegxl_bytes"))
    assert old-new==size["baseline_anchor"]-size["candidate_anchor"]
    return dict(n=len(rows),voxels=voxels,**size,bpv=8*new/voxels,baseline_bpv=8*old/voxels,jpegxl_bpv=8*jxl/voxels,
             savings_pct=100*(1-new/old),jpegxl_savings_pct=100*(1-new/jxl),savings_bytes=old-new,
             anchor_savings_pct=100*(1-size["candidate_anchor"]/size["baseline_anchor"]),
             wins_base=sum(r["candidate_bytes"]<r["baseline_bytes"] for r in rows),
             wins_jpegxl=sum(r["candidate_bytes"]<r["jpegxl_bytes"] for r in rows),
             ties_jpegxl=sum(r["candidate_bytes"]==r["jpegxl_bytes"] for r in rows),
             target_hits=sum(8000*r["candidate_bytes"]<=3461*r["voxels"] for r in rows),
             target_reduction_pct=max(0.,100*(1-3.461/(8*new/voxels))),
             amortized_bpv=8*(new+shared)/voxels)


def report(formal, lock):
    shared = a6.read(BASE_OUT/"summary.json")["shared_bytes"]
    dll_size = (STATE/"mrnet_anchor_raster.dll").stat().st_size
    shared += dll_size
    reference = {r["case"]:r for r in a6.read(OUT.parent/"mrnet-coronal-refinement"/"summary.json")["cases"]}
    def panel(cases,mode):
        return [dict(a6.read(OUT/f"{c}-{mode}.json"),jpegxl_bytes=reference[c]["jxl"]) for c in cases]
    groups = {"development":panel(lock["dev"],"raster"), "development_jxl_anchor":panel(lock["dev"],"jxl"),
              "check":panel(lock["check"],"raster"),"formal":formal}
    stats = {key:aggregate(rows,shared) for key,rows in groups.items()}
    formal_stats = stats["formal"]
    a6.write(OUT/"summary.json",dict(groups=stats,added_dll_bytes=dll_size,conservative_shared_bytes=shared))
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf,fieldnames=[*formal[0],"baseline_bpv","candidate_bpv","jpegxl_bpv"])
    writer.writeheader()
    for row in formal:
        writer.writerow(dict(row,**{k+"_bpv":8*row[k+"_bytes"]/row["voxels"] for k in ("baseline","candidate","jpegxl")}))
    a6.atomic_data(OUT/"volumes.csv",buf.getvalue().encode("utf8"))
    lines = ["# MRNet Coronal 粗层锚点优化", "",
        "每张切片在偶行偶列的 128×128 锚点网格上沿数组行方向优先扫描。按因果邻域的强度、梯度和方向分组，"
        "用已恢复的面内邻居、前一切片及其局部梯度预测当前灰度。预测系数按卷拟合并随码流发送，"
        "像素概率使用有符号预测误差的尺度、切片灰度先验、逐卷校准和 rANS。另行编码零值掩码。"
        "开发集对照使用同样的完整码流，单独将锚点替换为逐切片 8 位无损 JPEG XL。", "",
        "| 病例组／方案 | 原冻结版 bpv | 新版 bpv | 整卷节省 | 同卷原图 JPEG XL bpv | 胜原版 | 胜 JPEG XL |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for key,label in (("development_jxl_anchor","两卷开发，JPEG XL 锚点"),("development","两卷开发，自研栅格锚点"),
                      ("check","六卷训练域复核，自研栅格锚点"),("formal","120 卷正式复评，自研栅格锚点")):
        s = stats[key]
        lines.append(f"| {label} | {s['baseline_bpv']:.6f} | {s['bpv']:.6f} | {s['savings_pct']:.3f}% | "
                     f"{s['jpegxl_bpv']:.6f} | {s['wins_base']}/{s['n']} | {s['wins_jpegxl']}/{s['n']} |")
    s = formal_stats
    lines += ["", f"正式队列合计 {s['voxels']:,} 个原始 uint8 体素，锚点从 {s['baseline_anchor']:,} 字节降至 "
              f"{s['candidate_anchor']:,} 字节（−{s['anchor_savings_pct']:.2f}%）。每卷的灰度先验及两个细化包与冻结版逐字节一致。"
              f"合计节省 {s['savings_bytes']:,} 字节，原图 JPEG XL 对照的相对节省为 {s['jpegxl_savings_pct']:.2f}%。"
              f"达到 3.461 bpv 的病例为 {s['target_hits']}/120，整体达到目标还需降低 {s['target_reduction_pct']:.2f}%。", "",
              f"按以前共享资源全额加计一份新解码库（{dll_size:,} 字节）的保守口径，共享资源为 {shared:,} 字节，"
              f"在 120 卷上摊销后的码率为 {s['amortized_bpv']:.6f} bpv。一般 Python 运行环境及系统库按既有口径另计。"
              "新编解码路径使用统计预测，无需加载 A6 神经权重。该 MRNet 专用结果应与原 A6 神经配置分别标注。", "",
              "配置根据两卷开发数据固定，六例为训练域复核。正式 1130–1249 这 120 卷此前已有旧版全量结果。"
              "新码流在独立于编码进程的进程中解码，并逐体素与原 NPY 核对。批量实验复用已验证的相同细化包。"
              "另从原始开发卷独立编码并解码，所得码流与复用路径逐字节相同。JPEG XL 对照使用同卷先前独立验证的码流并复核哈希。", "",
              "增量复现包解压至既有 Coronal 实验目录。文件入口为 "
              "`python mrnet_anchor_study.py encode-file raster input.npy new.stream` 和 "
              "`python mrnet_anchor_study.py decode-file new.stream restored.npy`。", ""]
    (OUT/"results.md").write_text("\n".join(lines),encoding="utf8")
    with ZipFile(OUT/"anchor-update.zip","w",ZIP_DEFLATED) as z:
        for p in [WORK/"mrnet_anchor_study.py",WORK/"mrnet_anchor_raster.c",WORK/"run_mrnet_anchor_formal.py",
                  STATE/"build.cmd",STATE/"mrnet_anchor_raster.dll"]:
            z.write(p,p.relative_to(WORK))
    print(formal_stats,flush=True)


def main():
    lock = a6.read(OUT/"selection.json")
    for name,digest in lock["source_hashes"].items():
        if a6.digest((STATE if name.endswith(".dll") else WORK)/name)!=digest:
            raise ValueError("Frozen source differs")
    for case in lock["check"]:
        r=a6.read(OUT/f"{case}-raster.json")
        if not r["exact"] or r["candidate_bytes"]>=r["baseline_bytes"]:
            raise ValueError("Training-domain confirmation did not pass")
    assert a6.read(OUT/"cli.json")["reference_identical"]
    jobs = a6.read(BASE_OUT/"manifest.json")["cases"]
    if [j["case"] for j in jobs]!=[str(i) for i in range(1130,1250)]:
        raise ValueError("Cohort mismatch")
    rows = []
    for op in ("encode","verify"):
        with ProcessPoolExecutor(5,initializer=initialize) as pool:
            futures = [pool.submit(one,job,op) for job in jobs]
            for n,f in enumerate(as_completed(futures),1):
                value = f.result()
                if value: rows.append(value)
                if n%10==0: print(op,n,flush=True)
    rows.sort(key=lambda r:r["case"])
    assert [r["case"] for r in rows]==[j["case"] for j in jobs]
    report(rows,lock)


if __name__=="__main__":
    main()
