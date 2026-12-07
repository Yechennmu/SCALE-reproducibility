import hashlib
import json
from pathlib import Path
from struct import unpack_from
from zipfile import ZipFile, ZIP_DEFLATED

WORK=Path(__file__).resolve().parent
OUT=WORK.parent/"outputs/mrnet-coronal-lattice"
OLD=OUT.parent/"mrnet-coronal-3461"
SCRATCH=WORK/"mrnet-lattice"
PANELS={"开发卷":["0017","0685"],"原四卷复核":["0501","0282","0086","0578"],"新增两卷复核":["0481","0116"]}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ledger(path):
    stream=path.read_bytes()
    offset=15
    groups={"header":offset}
    for name in ["slice_prior","a6_anchor","rows","columns"]:
        n=unpack_from("<I",stream,offset)[0]
        groups[name]=n+4
        offset+=4+n
    assert offset==len(stream)
    return groups


def stats(records,shared):
    n=sum(r["voxels"] for r in records)
    sizes={k:sum(r[k] for r in records) for k in ["old","new","jxl"]}
    rates={k:v*8/n for k,v in sizes.items()}
    return {"n":len(records),"voxels":n,"bpv":rates,"bytes":sizes,
            "gain_vs_previous_pct":100*(1-sizes["new"]/sizes["old"]),
            "gain_vs_jxl_pct":100*(1-sizes["new"]/sizes["jxl"]),
            "wins_jxl":sum(r["new"]<r["jxl"] for r in records),
            "wins_old":sum(r["new"]<r["old"] for r in records),
            "target_hits":sum(r["new"]*8/r["voxels"]<=3.461 for r in records),
            "needed_for_target_pct":100*(1-3.461/rates["new"]),
            "new_amortized_bpv":(sizes["new"]+shared)*8/n}


def main():
    selected=read(OUT/"selection.json")["selected"]
    assert selected=="rows-cdf"
    dev=read(OUT.parent/"masklink-entropy/residual-representation/summary.json")["volumes"]
    jpeg_dev={r["case"]:r["jpegxl_bytes"] for r in dev if r["dataset"]=="mrnet"}
    rows=[]
    for panel,cases in PANELS.items():
        for c in cases:
            proof=read(OUT/f"{c}-{selected}.json")
            path=SCRATCH/f"{c}-{selected}.stream"
            assert proof["exact"] and digest(path)==proof["stream_sha256"] and path.stat().st_size==proof["bytes"]
            if panel=="新增两卷复核":
                prev=read(OUT/f"{c}-previous.json")
                jxl=read(OUT/f"{c}-jpegxl.json")
                assert jxl["exact"] and jxl["voxel_sha256"]==proof["voxel_sha256"]
                jxl_bytes=jxl["bytes"]
            else:
                prev=read(OLD/f"{c}-original.json")
                jxl_bytes=jpeg_dev[c] if c in jpeg_dev else read(WORK/f"masklink-entropy/stability/mrnet/{c}/proof.json")["sizes"]["JPEG XL"]
            assert prev["exact"] and prev["voxel_sha256"]==proof["voxel_sha256"]
            rows.append(dict(case=c,panel=panel,voxels=proof["voxels"],old=prev["bytes"],new=proof["bytes"],
                             jxl=jxl_bytes,full_stream_ledger=ledger(path),voxel_sha256=proof["voxel_sha256"]))
    shared=read(OUT.parent/"masklink-entropy/residual-representation/manifest.json")["shared_resources"]["mrnet"]["R0"]
    shared+=(WORK/"mrnet-uint8/mrnet_ans.dll").stat().st_size+(SCRATCH/"mrnet_lattice.dll").stat().st_size
    panels={p:stats([r for r in rows if r["panel"]==p],shared) for p in PANELS}
    panels["全部六卷复核"]=stats([r for r in rows if r["panel"]!="开发卷"],shared)
    details={"configuration":selected,"resource_bytes":shared,"panels":panels,"cases":rows}
    (OUT/"summary.json").write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding="utf8")
    lines=["# MRNet Coronal 分方向无损编码","",
           "A6 使用既有 M0 权重编码偶数行、偶数列交点上的四分之一体素。其余体素分两步依次恢复，统计预测使用同层已知样本及邻层信息。逐卷拟合的线性系数、非零掩码、残差尺度、概率校准表和方向标识均计入物理码流。","",
           "| 病例组 | 上轮最优 | 本轮固定配置 | 原图 JPEG XL | 较上轮节省 | 胜 JPEG XL | 达到 3.461 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for panel,s in panels.items():
        b=s["bpv"]
        lines.append(f"| {panel} | {b['old']:.5f} | {b['new']:.5f} | {b['jxl']:.5f} | {s['gain_vs_previous_pct']:.2f}% | {s['wins_jxl']}/{s['n']} | {s['target_hits']}/{s['n']} |")
    lines+=["","单位为 bpv，各组均按总字节与总体素数计算。六卷复核包括原四卷和新增两卷。后两例为早已固定的训练域六例列表中的余下病例，三种方法都在同卷上完成逐体素核验。六卷都来自 A6 神经拟合训练池，正式 120 卷尚无本轮结果。","",
            "| 开发配置 | 物理字节 | bpv |","|---|---:|---:|"]
    labels={"rows":"先补行再补列","cols":"先补列再补行","rows-cdf":"先补行再补列，加逐卷概率校准"}
    for mode in ("cols","rows","rows-cdf"):
        proofs=[read(OUT/f"{c}-{mode}.json") for c in PANELS["开发卷"]]
        size=sum(r["bytes"] for r in proofs)
        assert all(r["exact"] for r in proofs)
        lines.append(f"| {labels[mode]} | {size:,} | {size*8/sum(r['voxels'] for r in proofs):.5f} |")
    lines+=["","在两例开发卷上选择合计字节数最小的设置，再将该设置用于六例复核。概率校准仅在已选的方向顺序上尝试。","",
            "| 病例 | 组别 | 上轮字节 | 本轮字节 | JPEG XL 字节 | 本轮 bpv |","|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['panel']} | {r['old']:,} | {r['new']:,} | {r['jxl']:,} | {r['new']*8/r['voxels']:.5f} |")
    lines+=["",f"每个新码流均在独立进程恢复为原尺寸的 uint8 数组，逐体素与归档 NPY 比较。表中按码流计费。按既有实验的权重及原生库口径，共享资源为 {shared:,} 字节，其中本轮新增原生库 {(SCRATCH/'mrnet_lattice.dll').stat().st_size:,} 字节。按六卷摊销后本轮为 {panels['全部六卷复核']['new_amortized_bpv']:.5f} bpv。Python、CUDA 与通用运行环境另计。","",
            "复现包可解压到同一 A6 实验环境的 work 目录。编码入口为 `python mrnet_lattice.py encode-file rows-cdf input.npy new.stream`，解码入口为 `python mrnet_lattice.py decode-file new.stream restored.npy`。需要现有 A6 发布版和 MRNet M0 检查点。",""]
    (OUT/"results.md").write_text("\n".join(lines),encoding="utf8")
    files=["mrnet_lattice.py","mrnet_cdf_fit.py","mrnet_lattice.c","mrnet-lattice/build.cmd","mrnet-lattice/mrnet_lattice.dll",
           "mrnet_uint8.py","mrnet_ans.c","mrnet-uint8/mrnet_ans.dll","mrnet-uint8/build.cmd","mrnet_fresh_check.py","report_mrnet_lattice.py"]
    with ZipFile(OUT/"mrnet-lattice-update.zip","w",ZIP_DEFLATED) as archive:
        for name in files: archive.write(WORK/name,name)
    print(json.dumps(panels,ensure_ascii=True,indent=2))


if __name__=="__main__": main()
