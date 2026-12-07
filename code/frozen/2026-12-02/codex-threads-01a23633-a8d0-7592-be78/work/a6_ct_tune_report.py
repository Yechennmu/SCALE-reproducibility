"""Verify and report the fixed A6 configuration on the existing CT-3 cohort."""
import csv
import json

from a6_ct_tune import STATE, WORK, a6, load_manifest, FROZEN_RECIPE

OUT = WORK.parent / "outputs/mosmeddata-a6-tuned"


def save_table(name, rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report():
    selection=a6.read(STATE/"selection.json")
    formal,_=load_manifest()
    benchmarks={r["case"]:r for r in a6.read(WORK/"ct-lattice-scale/jpegxl-proof.json")}
    with (WORK.parent/"outputs/mosmeddata-ct3/volumes.csv").open(encoding="utf-8-sig") as file:
        frozen={r["case"]:r for r in csv.DictReader(file)}
    with (WORK.parent/"outputs/mosmeddata-raster/volumes.csv").open(encoding="utf-8-sig") as file:
        original={r["case"]:r for r in csv.DictReader(file)}
    rows=[]
    for job in formal:
        case=job["case"]
        volume=STATE/"formal"/case
        path=volume/"tuned.stream"
        proof=a6.read(path.with_suffix(".proof.json"))
        base=frozen[case]
        if (proof["job"]!=job or not proof["exact"] or proof["source_sha256"]!=original[case]["source_sha256"]
                or proof["fit"]!=selection["fit"] or proof["entropy"]!=selection["entropy"]
                or proof["stream_sha256"]!=a6.digest(path) or proof["bytes"]!=path.stat().st_size
                or int(base["candidate_bytes"])!=proof["a6_bytes"] or int(base["voxels"])!=proof["voxels"]
                or benchmarks[case]["bytes"]!=proof["jpegxl_bytes"] or not benchmarks[case]["exact"]):
            raise ValueError(f"Unverified or mismatched CT-3 volume {case}")
        v=proof["voxels"]
        rows.append(dict(case=case,voxels=v,tuned_bytes=proof["bytes"],baseline_e1_bytes=proof["a6_bytes"],
                         jpegxl_bytes=proof["jpegxl_bytes"],tuned_bpv=8*proof["bytes"]/v,
                         baseline_e1_bpv=8*proof["a6_bytes"]/v,jpegxl_bpv=8*proof["jpegxl_bytes"]/v,
                         dtype="int16",exact=True,source_sha256=proof["source_sha256"],
                         stream_sha256=proof["stream_sha256"]))
    trials=[]
    selected_dev=[]
    for case in ("study_1033","study_1063"):
        folder=STATE/"development"/case
        selected_dev.append(a6.read(folder/(selection["name"]+".proof.json")))
        for path in sorted(folder.glob("*.json")):
            if path.name.endswith(".proof.json"):
                continue
            row=a6.read(path)
            path_stream=path.with_suffix(".stream")
            if path_stream.stat().st_size!=row["bytes"] or a6.digest(path_stream)!=row["sha256"]:
                raise ValueError(f"Development stream differs for {path}")
            trials.append(dict(case=case,variant=row["name"],bytes=row["bytes"],
                    frozen_e1_bytes=row["prior_bytes"],selected=row["name"]==selection["name"],
                    fit=json.dumps(row["fit"],sort_keys=True),entropy=json.dumps(row["entropy"],sort_keys=True)))
    if not all(r["exact"] for r in selected_dev):
        raise ValueError("Selected development streams did not pass losslessness checks")
    OUT.mkdir(parents=True,exist_ok=True)
    save_table("volumes.csv",rows)
    save_table("development.csv",trials)
    totals={key:sum(r[key] for r in rows) for key in ("voxels","tuned_bytes","baseline_e1_bytes","jpegxl_bytes")}
    v=totals["voxels"]
    t,b,j=(totals[key] for key in ("tuned_bytes","baseline_e1_bytes","jpegxl_bytes"))
    shared=a6.read(WORK.parent/"outputs/mosmeddata-ct3/summary.json")
    shared_bytes=shared["e1_shared_weight_bytes"]+shared["e1_shared_library_bytes"]
    bpv={name:8*n/v for name,n in (("tuned",t),("baseline_e1",b),("jpegxl",j))}
    xlsave=100*(1-t/j)
    a6save=100*(1-t/b)
    xlswin=sum(r["tuned_bytes"]<r["jpegxl_bytes"] for r in rows)
    a6swin=sum(r["tuned_bytes"]<r["baseline_e1_bytes"] for r in rows)
    one_time=8*(t+shared_bytes)/v
    dev_save=100*(1-sum(r["bytes"] for r in selected_dev)/sum(r["prior_bytes"] for r in selected_dev))
    summary=dict(cohort="MosMedData CT-3",verified_cases=len(rows),max_abs_error=0,totals=totals,
                 bpv=bpv,saving_pct_vs_jpegxl=xlsave,saving_pct_vs_frozen_e1=a6save,
                 wins_vs_jpegxl=xlswin,wins_vs_frozen_e1=a6swin,shared_bytes=shared_bytes,
                 tuned_bpv_including_shared=one_time,fit=selection["fit"],entropy=selection["entropy"],
                 frozen_e1_recipe=FROZEN_RECIPE,development_trials=len(trials),development_saving_pct=dev_save)
    a6.write(OUT/"summary.json",summary)
    a6.write(OUT/"configuration.json",dict(baseline="A6 MosMedData C2",**{k:selection[k] for k in ("fit","entropy")}))
    different=abs(j-t)
    xldir="少" if t<j else ("多" if t>j else "相差")
    lines=[
        "# A6 MosMedData CT-3 参数复评","",
        f"45/45 卷通过独立整卷解码，原始 int16 体素最大绝对误差为 0。"
        f"调参版为 **{bpv['tuned']:.5f} bpv**，较冻结 A6 C2＋E1 节省 **{a6save:.2f}%**。"
        f"较同卷 JPEG XL {xldir} **{different:,} 字节（{abs(xlsave):.2f}%）**。","",
        "| 同一批 CT-3 45 卷 | 完整码流字节 | 位/体素 |","|---|---:|---:|",
        f"| A6 调参版 | {t:,} | {bpv['tuned']:.5f} |",
        f"| 冻结 A6 C2＋E1 | {b:,} | {bpv['baseline_e1']:.5f} |",
        f"| 逐切片无损 JPEG XL | {j:,} | {bpv['jpegxl']:.5f} |","",
        f"逐卷比较，调参版在 {a6swin}/45 卷上小于冻结 E1，在 {xlswin}/45 卷上小于 JPEG XL。"
        f"一次性计入 {shared_bytes:,} 字节的 A6 共享权重与原生解码库后，码率为 **{one_time:.5f} bpv**。","",
        "调参基于既有 A6 C2 检查点和原 polyphase 细化，在 CT 强度域重新划分回归分组，"
        "联合筛选回归的抽样步长、迭代数、Huber 阈值、岭惩罚和残差尺度。"
        "残差采用 A6 现有的自适应算术编码器直接编码有符号误差，Brotli 封装等级为 11。"
        "完整码流计入参数头、逐卷回归系数、背景支撑和所有帧。","",
        f"在固定的两卷 CT-2 开发数据 study_1033、study_1063 上记录了 {len(trials)} 项病例与配置组合，"
        f"按完整码流合计字节选择同一配置，两卷均经过独立解码，合计较冻结 E1 节省 {dev_save:.2f}%。"
        "随后用冻结配置复评此前已见的 45 卷 CT-3 队列。JPEG XL 采用本地逐卷独立验证过的同一 16 位对照。"
        "NIfTI 文件头及几何元数据另计。","",
    ]
    a6.atomic_data(OUT/"results.md",chr(10).join(lines).encode("utf-8"))
    print(json.dumps(summary))


if __name__=="__main__":
    report()
