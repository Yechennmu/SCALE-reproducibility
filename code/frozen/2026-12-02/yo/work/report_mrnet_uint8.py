from pathlib import Path
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent / "outputs"
OUT = ROOT / "mrnet-coronal-3461"
ENT = ROOT / "masklink-entropy"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


old = read(ENT / "residual-representation/summary.json")
dev = {r["case"]:r for r in old["volumes"] if r["dataset"] == "mrnet"}
panels = {"开发卷":["0017","0685"], "训练域复核卷":["0501","0282","0086","0578"]}
rows = []
for panel, cases in panels.items():
    for case in cases:
        new = read(OUT / (case+"-original.json"))
        if case in dev:
            previous = dev[case]
            p5 = previous["streams"]["R0"]["bytes"]
            jxl = previous["jpegxl_bytes"]
            sha = previous["independent"]["R2"]["voxel_sha256"]
        else:
            previous = read(WORK / f"masklink-entropy/stability/mrnet/{case}/proof.json")
            p5, jxl = [previous["sizes"][k] for k in ("selected","JPEG XL")]
            sha = previous["source_sha256"]
        assert new["exact"] and new["voxel_sha256"] == sha
        for mode in (["original","grouped","spatial"] if case in dev else ["original"]):
            rec = read(OUT / f"{case}-{mode}.json")
            stream = WORK / f"mrnet-uint8/{case}-{mode}.stream"
            assert rec["exact"] and rec["voxel_sha256"] == sha and rec["bytes"] == stream.stat().st_size
            assert rec["stream_sha256"] == digest(stream)
        rows.append(dict(panel=panel,case=case,voxels=new["voxels"],p5=p5,jxl=jxl,
                         candidate=new["bytes"],voxel_sha256=sha))

lines = ["# MRNet Coronal 的 3.461 bpv 目标复核", "",
         "网络沿用 M0 从随机初始化训练的权重。候选在 A6 的多尺度预测上，用每层 8 位灰度频率和分块残差尺度建立条件概率表，再用 rANS 编码。每卷文件包含灰度先验、分块尺度、模式标识以及 A6 的预测系数、空间支撑、粗层与舍入信息。", "",
         "| 病例组 | 卷数 | P5 | 8 位条件编码 | JPEG XL | 较 P5 节省 | 到目标尚需降低 |",
         "|---|---:|---:|---:|---:|---:|---:|"]
extra_lib = (WORK/"mrnet-uint8/mrnet_ans.dll").stat().st_size
base_assets = read(ENT/"residual-representation/manifest.json")["shared_resources"]["mrnet"]["R0"]
for panel in panels:
    records = [r for r in rows if r["panel"] == panel]
    n = sum(r["voxels"] for r in records)
    p5, cand, xl = [sum(r[k] for r in records)*8/n for k in ("p5","candidate","jxl")]
    lines.append(f"| {panel} | {len(records)} | {p5:.5f} | {cand:.5f} | {xl:.5f} | {(1-cand/p5)*100:.2f}% | {(1-3.461/cand)*100:.2f}% |")
lines += ["","单位为完整物理码流的位/体素，按总字节数和总体素数汇总。每组单独核算。四例复核卷参与过旧权重拟合。120 卷正式队列本轮未评测。","",
          "| 病例 | 体素数 | P5 字节 | 候选字节 | JPEG XL 字节 | 候选 bpv |",
          "|---|---:|---:|---:|---:|---:|"]
for r in rows:
    lines.append(f"| {r['case']} | {r['voxels']} | {r['p5']} | {r['candidate']} | {r['jxl']} | {r['candidate']*8/r['voxels']:.5f} |")
lines += ["","开发卷同时试过调整 8 位强度分组和额外的逐帧空间预测校正。两者的分组阈值或回归系数均可由解码端获得。"]
for mode,label in [("grouped","调整强度分组"),("spatial","逐帧空间校正")]:
    records = [read(OUT / f"{case}-{mode}.json") for case in panels["开发卷"]]
    lines.append(f"{label}的两卷合计码率为 {8*sum(r['bytes'] for r in records)/sum(r['voxels'] for r in records):.5f} bpv。")
lines += ["","独立进程从物理码流恢复尺寸和 uint8 数组，逐体素与原始 NPY 比较。所有候选的码流和重建指纹记录于同目录的逐卷 JSON。按原评测共享资源口径，A6 权重及原生库共 "+f"{base_assets:,} 字节，候选另需 {extra_lib:,} 字节的 rANS 动态库，均按部署一次计。"]
for panel in panels:
    rr=[r for r in rows if r["panel"]==panel]
    nv=sum(r["voxels"] for r in rr)
    pp=(base_assets+sum(r["p5"] for r in rr))*8/nv
    cc=(base_assets+extra_lib+sum(r["candidate"] for r in rr))*8/nv
    lines.append(f"{panel}按此口径摊销后 P5 为 {pp:.5f}、候选为 {cc:.5f} bpv。")
lines += ["以上共享资源口径沿用既有实验，Python 实现、CUDA 及运行环境另计。复现实验压缩包保存新增源码、编译命令和实测动态库，解压至当前实验的 work 目录后复用原 A6 环境和检查点。",""]
(OUT/"results.md").write_text("\n".join(lines),encoding="utf8")
with ZipFile(OUT/"mrnet-codec-update.zip","w",ZIP_DEFLATED) as archive:
    for name in ["mrnet_uint8.py","mrnet_spatial.py","mrnet_ans.c","mrnet-uint8/build.cmd","mrnet-uint8/mrnet_ans.dll"]:
        archive.write(WORK/name,name)
print("\n".join(lines[4:8]))
