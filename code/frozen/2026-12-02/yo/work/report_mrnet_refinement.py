"""Byte ledger and matched lossless evidence for the separated experiment."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack_from
from zipfile import ZipFile, ZIP_DEFLATED

WORK=Path(__file__).resolve().parent
OUT=WORK.parent/"outputs/mrnet-coronal-refinement"
PRIOR=OUT.parent/"mrnet-coronal-lattice"
SCRATCH=WORK/"mrnet-refinement"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def packets(data,offset=0):
    while offset<len(data):
        n=unpack_from("<I",data,offset)[0]
        part=data[offset+4:offset+4+n]
        if len(part)!=n: raise ValueError("Incomplete packet")
        yield part
        offset+=4+n


def ledger(data,new):
    prior,anchor,*details=packets(data,15)
    counts=Counter(common=15+8+len(prior)+len(anchor))
    for detail in details:
        parts=list(packets(detail))
        counts["common"]+=4+len(parts[0])+4
        counts["mask"]+=len(parts[1])+4
        end=5 if new else 4
        counts["scale_cdf_side"]+=sum(len(p)+4 for p in parts[2:end])
        counts["rans"]+=sum(len(p)+4 for p in parts[end:])
    assert sum(counts.values())==len(data)
    return counts


def stats(rows,assets):
    n=sum(r["voxels"] for r in rows)
    sizes={k:sum(r[k] for r in rows) for k in ("baseline","selected","jxl")}
    bpv={k:v*8/n for k,v in sizes.items()}
    return dict(n=len(rows),voxels=n,bytes=sizes,bpv=bpv,save_bytes=sizes["baseline"]-sizes["selected"],
             improvement_pct=100*(1-sizes["selected"]/sizes["baseline"]),
             jxl_savings_pct=100*(1-sizes["selected"]/sizes["jxl"]),
             gap_to_target_pct=100*(1-3.461/bpv["selected"]),wins_baseline=sum(r["selected"]<r["baseline"] for r in rows),
             wins_jxl=sum(r["selected"]<r["jxl"] for r in rows),target_hits=sum(8*r["selected"]<=3.461*r["voxels"] for r in rows),
             amortized_bpv=(sizes["selected"]+assets)*8/n,
             ledger_savings={k:sum(r["old_ledger"][k]-r["new_ledger"][k] for r in rows) for k in rows[0]["old_ledger"]})


def main():
    choice=read(OUT/"selection.json")
    mode=choice["selection"]
    assert mode=="scale-mask" and read(OUT/"cli.json")["byte_identical"]
    previous=read(PRIOR/"summary.json")
    comparisons={r["case"]:r for r in previous["cases"]}
    rows=[]
    for panel in ("dev","check"):
        for case in choice[panel]:
            cand=read(OUT/f"{case}-{mode}.json")
            old=read(PRIOR/f"{case}-rows-cdf.json")
            stream=(SCRATCH/case/(mode+".stream")).read_bytes()
            base=(WORK/"mrnet-lattice"/f"{case}-rows-cdf.stream").read_bytes()
            assert cand["exact"] and old["exact"] and cand["voxel_sha256"]==old["voxel_sha256"]
            assert sha256(stream).hexdigest()==cand["stream_sha256"]
            assert sha256(base).hexdigest()==cand["baseline_sha256"]==old["stream_sha256"]
            assert len(stream)==cand["bytes"] and len(base)==comparisons[case]["new"]
            assert cand["voxel_sha256"]==comparisons[case]["voxel_sha256"]
            rows.append(dict(case=case,panel=panel,voxels=cand["voxels"],selected=len(stream),
                         baseline=len(base),jxl=comparisons[case]["jxl"],old_ledger=ledger(base,False),
                         new_ledger=ledger(stream,True),voxel_sha256=cand["voxel_sha256"]))
    assets=previous["resource_bytes"]
    groups={p:stats([r for r in rows if r["panel"]==p],assets) for p in ("dev","check")}
    labels={"baseline":"上一版固定先行","coarse":"粗层再细化一级","scale":"细层按纹理估计残差尺度",
            "both":"粗层细化加纹理尺度","scale-mask":"纹理尺度加掩码重排"}
    lines=["# MRNet Coronal 固定先行版优化","",
           "在两个既有开发病例上选择完整码流最短的配置，然后冻结配置，复核既定六卷。原基线的八个码流 SHA-256 均与上一轮逐卷证明相符。","",
           "| 病例组 | 原版 bpv | 本轮 bpv | JPEG XL bpv | 较原版节省 | 胜 JPEG XL |","|---|---:|---:|---:|---:|---:|"]
    for p,label in (("dev","两卷开发"),("check","六卷训练域复核")):
        s=groups[p]; b=s["bpv"]
        lines.append(f"| {label} | {b['baseline']:.5f} | {b['selected']:.5f} | {b['jxl']:.5f} | {s['improvement_pct']:.2f}% | {s['wins_jxl']}/{s['n']} |")
    lines+=["","按总字节和总体素数汇总。六个复核病例参与过既有神经权重的拟合。正式 120 卷本轮未运行。","",
            "| 开发配置 | 码流字节合计 | bpv |","|---|---:|---:|"]
    for entry in choice["candidates"]:
        size=entry["bytes"]
        lines.append(f"| {labels[entry['mode']]} | {size:,} | {8*size/groups['dev']['voxels']:.5f} |")
    lines+=["","最短配置沿用原粗层锚点、细层强度预测系数和神经权重。细层按解码端可见的梯度、曲率、亮度和邻层差估计绝对残差，逐卷传输量化的尺度系数，再传输逐层亮度及分块偏移。前景掩码用已解码邻域的亮度排序。编码器在原掩码、排序后压缩的位图和分块组合秩编码中择短，每个细化阶段明确写入一个模式字节。","",
            "| 六卷物理字节项目 | 原版减本轮，正值为节省 |","|---|---:|"]
    s=groups["check"]
    for k,label in [("common","共用卷头长度、先验、锚点、强度系数及外层包头"),("mask","前景掩码及模式"),
                    ("scale_cdf_side","尺度、概率校准及相关包头"),("rans","rANS 载荷及逐层包头")]:
        lines.append(f"| {label} | {s['ledger_savings'][k]:+,} |")
    lines+=["",f"六卷累计节省 {s['save_bytes']:,} 字节。获胜配置复用原版的权重与原生库，按既有实验口径为 {assets:,} 字节。单次计入这批六卷后，本轮为 {s['amortized_bpv']:.5f} bpv。Python 源码及通用运行环境沿用既有资源核算口径，另行提供。","",
            "| 病例 | 原版字节 | 本轮字节 | JPEG XL 字节 | 本轮 bpv |","|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['baseline']:,} | {r['selected']:,} | {r['jxl']:,} | {8*r['selected']/r['voxels']:.5f} |")
    lines+=["","四个开发配置在独立进程中逐体素无损验收，获胜配置在六个复核病例上按同样方式验收。额外从 0017 的原始 NPY 独立编码并解码，得到与实验码流逐字节一致的文件和逐体素相同的 uint8 数组。","",
            "增量包解压到已有 A6 / MRNet 方向先行实验的 work 目录。文件入口为 `python mrnet_refinement.py encode-file scale-mask input.npy out.stream` 与 `python mrnet_refinement.py decode-file out.stream decoded.npy`。当前编码入口先生成原版预测系数和参考包，尚未优化编码耗时。解码只读取新码流及共享资源。",""]
    (OUT/"results.md").write_text("\n".join(lines),encoding="utf8")
    (OUT/"summary.json").write_text(json.dumps(dict(choice=mode,shared_bytes=assets,groups=groups,cases=rows),indent=2),encoding="utf8")
    with ZipFile(OUT/"mrnet-refinement-update.zip","w",ZIP_DEFLATED) as archive:
        for name in ("mrnet_refinement.py","mrnet_texture_scale.py","mrnet_mask_order.py","report_mrnet_refinement.py"):
            archive.write(WORK/name,name)
    print(json.dumps(groups,indent=2))


if __name__=="__main__": main()
