"""Recompute all rate and neighborhood results against an independent voxel-mask oracle."""
import json
from collections import Counter
from pathlib import Path
from hashlib import sha256
from struct import unpack_from
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

WORK=Path(__file__).resolve().parent
OUT=WORK.parent/"outputs/mrnet-checker3d"
SCRATCH=WORK/"mrnet-checker3d"
ARMS=("E0","E1","E2","E3","E4")
LABEL=("固定，逐切片","交替，逐切片","固定，整卷分阶段","交替，整卷分阶段","E3 加三维细节预测")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def unpack(data):
    offset=15
    while offset<len(data):
        size=unpack_from("<I",data,offset)[0]
        packet=data[offset+4:offset+4+size]
        if len(packet)!=size: raise ValueError("Truncated bitstream")
        yield packet
        offset+=4+size


def oracle(shape,arm):
    d,h,w=shape
    z,y,x=np.ogrid[:d,:h,:w]
    anchor=np.broadcast_to((y%2==0)&(x%2==0),shape)
    phase=((x+y+(z if arm in ("E1","E3","E4") else 0))%2)
    selector=np.broadcast_to(phase,shape)
    ready=anchor.copy()
    count=[Counter(),Counter()]
    schedule=[(k,p) for k in range(d) for p in range(2)]
    if arm in ("E2","E3","E4"): schedule.sort(key=lambda event:event[1])
    for k,p in schedule:
        target=(selector[k]==p)&~anchor[k]
        if np.any(ready[k]&target): raise ValueError("Repeated phase coverage")
        c=count[p]
        c["n"]+=int(target.sum())
        if k:
            c["zprev"]+=int(np.count_nonzero(ready[k-1]&target))
        if k<d-1:
            c["znext"]+=int(np.count_nonzero(ready[k+1]&target))
        if 0<k<d-1:
            inner=target[1:-1,1:-1]
            c["interior"]+=int(inner.sum())
            both=ready[k-1,1:-1,1:-1]&ready[k+1,1:-1,1:-1]&inner
            c["both_z"]+=int(both.sum())
            six=both&ready[k,2:,1:-1]&ready[k,:-2,1:-1]&ready[k,1:-1,2:]&ready[k,1:-1,:-2]
            c["six"]+=int(six.sum())
        ready[k]|=target
    assert ready.all() and sum(c["n"] for c in count)+int(anchor.sum())==d*h*w
    return count


def main():
    protocol=read(OUT/"protocol.json")
    assert sha256((WORK/"mrnet_checker3d.py").read_bytes()).hexdigest()==protocol["source_sha256"]
    rows=[read(OUT/(case+".json")) for case in protocol["cases"]]
    ref=read(OUT.parent/"mrnet-coronal-refinement/summary.json")
    ref_cases={r["case"]:r for r in ref["cases"]}
    n=sum(r["voxels"] for r in rows)
    sums={}
    for r in rows:
        previous=ref_cases[r["case"]]
        assert previous["selected"]==r["reference_bytes"]
        packets={}
        for arm in ARMS:
            entry=r["arms"][arm]
            data=(SCRATCH/r["case"]/(arm+".stream")).read_bytes()
            assert entry["exact"] and entry["stream_sha256"]==sha256(data).hexdigest()
            assert entry["voxel_sha256"]==previous["voxel_sha256"]
            assert entry["bytes"]==len(data)==entry["common_bytes"]+sum(v["bytes"] for v in entry["phase"])
            assert data[8]==ARMS.index(arm)
            packets[arm]=list(unpack(data))
            assert [sha256(v).hexdigest() for v in packets[arm][:2]]==r["common_sha256"]
            coverage=oracle(r["shape"],arm)
            for p,c in enumerate(coverage):
                for k in ("n","interior","zprev","znext","both_z","six"):
                    assert entry["phase"][p][k]==c[k],(r["case"],arm,p,k)
        # E4 changes B only. With phase-major scheduling the first events are all A.
        end=4+r["arms"]["E3"]["phase"][0]["events"]
        assert packets["E4"][:3]==packets["E3"][:3]
        assert packets["E4"][4:end]==packets["E3"][4:end]
    for arm in ARMS:
        vals=[r["arms"][arm] for r in rows]
        size=sum(v["bytes"] for v in vals)
        phase=[]
        for p in range(2):
            counts=Counter()
            for v in vals: counts.update(v["phase"][p])
            phase.append(dict(**counts,rate_per_stage_voxel=8*counts["bytes"]/counts["n"],
                         rate_per_volume_voxel=8*counts["bytes"]/n,mae_nonzero=counts["sum_abs"]/counts["nonzero"],
                         both_z_pct=100*counts["both_z"]/counts["interior"],six_pct=100*counts["six"]/counts["interior"]))
        sums[arm]=dict(bytes=size,bpv=8*size/n,common_bytes=sum(v["common_bytes"] for v in vals),phase=phase,
                       wins_ref=sum(r["arms"][arm]["bytes"]<r["reference_bytes"] for r in rows))
    pairs={}
    for test,base in (("E1","E0"),("E3","E2"),("E2","E0"),("E3","E1"),("E4","E3"),("E4","E2")):
        a,b=sums[test],sums[base]
        deltas=[r["arms"][test]["bytes"]-r["arms"][base]["bytes"] for r in rows]
        pairs[test+"-"+base]=dict(bytes=a["bytes"]-b["bytes"],bpv=a["bpv"]-b["bpv"],
              change_pct=100*(a["bytes"]/b["bytes"]-1),win=sum(v<0 for v in deltas),
              ties=sum(v==0 for v in deltas),A=a["phase"][0]["bytes"]-b["phase"][0]["bytes"],
              B=a["phase"][1]["bytes"]-b["phase"][1]["bytes"])
    # Correct the interaction for the placement main effect under slice-major decoding.
    interaction=pairs["E3-E2"]["bytes"]-pairs["E1-E0"]["bytes"]
    reference=sum(r["reference_bytes"] for r in rows)
    jpeg=sum(ref_cases[r["case"]]["jxl"] for r in rows)
    summary=dict(voxels=n,cases=protocol["cases"],statistics=sums,contrasts=pairs,interaction_bytes=interaction,
                 reference_bytes=reference,reference_bpv=8*reference/n,jpegxl_bpv=8*jpeg/n,
                 geometry_oracle=True,all_30_lossless=True)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    lines=["# MRNet Coronal 交替棋盘格的 E0–E4 整卷验证","",
        "按预设的六例训练域复核卷计算。每个实验臂均实际生成六个物理码流，在独立于编码的进程中重建原始 uint8 数组并逐体素比对。完整码率为 8 倍合计文件字节数除以总体素数。","",
        "| 实验 | 落位与调度 | 完整 bpv | A 字节 | B 字节 | B 内部体素六邻居齐备 |","|---|---|---:|---:|---:|---:|"]
    for arm,label in zip(ARMS,LABEL):
        a=sums[arm];pa,pb=a["phase"]
        lines.append(f"| {arm} | {label} | {a['bpv']:.6f} | {pa['bytes']:,} | {pb['bytes']:,} | {pb['six_pct']:.2f}% |")
    lines+=["",f"各臂共用字节总数为 {sums['E0']['common_bytes']:,}，包含卷头、A6 锚点、灰度先验及其包长。A/B 分别计入各自的预测系数、掩码、尺度、概率校准表、载荷与包长。共同字段中一个字节指定预设实验模式，编解码双方按坐标推导相位。",
            f"此前保留的方向先行版为 {8*reference/n:.6f} bpv，同卷 JPEG XL 为 {8*jpeg/n:.6f} bpv。所有实验臂均复用原生库和原 A6 权重。按既有共享资源口径，权重和原生库共 {ref['shared_bytes']:,} 字节，未摊入表中，Python 实现与运行环境另计。","",
            "## 配对效应","",
            "| 变更 | A 字节差 | B 字节差 | 总字节差 | Δbpv | 总变化 | 更小卷数 / 持平卷数 |","|---|---:|---:|---:|---:|---:|---:|"]
    for name,c in pairs.items():
        lines.append(f"| {name} | {c['A']:+,} | {c['B']:+,} | {c['bytes']:+,} | {c['bpv']:+.6f} | {c['change_pct']:+.3f}% | {c['win']} / {c['ties']} |")
    lines+=["",f"Δ 为前者减后者。调度与落位的差中之差 (E3−E2)−(E1−E0) 为 {interaction:+,} 字节。","",
            "| 实验 | A 体素数 | A 位/阶段体素 | B 体素数 | B 位/阶段体素 | A / B 非零体素预测 MAE |",
            "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        pa,pb=sums[arm]["phase"]
        lines.append(f"| {arm} | {pa['n']:,} | {pa['rate_per_stage_voxel']:.4f} | {pb['n']:,} | {pb['rate_per_stage_voxel']:.4f} | {pa['mae_nonzero']:.3f} / {pb['mae_nonzero']:.3f} |")
    lines+=["","## 实现与解释范围","",
            "零起始坐标下，A 取棋盘奇偶和为偶数的位置，B 取余下位置。每层偶行偶列锚点已预先恢复，两阶段都跳过这些体素。固定落位每层的 A 只需补奇行奇列；交替落位在奇数层将奇偶、偶奇两组归入 A。因而两种落位的阶段体素数不同。A/B 原始字节衡量其整卷贡献，阶段位/体素同时给出对应分母。",
            "E0/E1 按单切片 A 后 B 恢复，E2–E4 先完成所有切片的 A，再按层恢复 B。每个切片同阶段的子格在全部解码后统一标记为可用。既有方向先行版已有整卷按阶段恢复的调度，故本轮另建匹配的 E0 对照。E0–E3 的平面统计预测器、尺度模型、rANS、拟合协议和特征容量相同，参数按卷、按阶段拟合并计费。普通 Z 特征读取前后切片已恢复的同坐标体素，无法直接读取时使用共同锚点插值。E4 仅在 B 增加邻层细节、匹配候选和强度相近时的细节传递；每卷 A 的包和参数与 E3 逐字节相同。",
            "独立几何审计直接在全分辨率三维布尔数组上重放两种掩码与调度，核对无重复写入、完整覆盖、前后同坐标及六轴向邻居的实际可用数量。六邻居比例的分母排除了首尾切片与平面边界；统计包含强度为零的位置。所有粗层锚点、概率先验在同卷跨臂逐字节核对。实验仅涉及最细一个尺度，六卷来自既有权重的神经拟合训练池。跨尺度相位、全三维递归分解及正式 120 卷需要另行验证。","",
            "| 病例 | E0 字节 | E1 字节 | E2 字节 | E3 字节 | E4 字节 | 保留版字节 |","|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("| "+r["case"]+" | "+" | ".join(f"{r['arms'][m]['bytes']:,}" for m in ARMS)+f" | {r['reference_bytes']:,} |")
    lines+=["","复现包为既有 MRNet A6 实验环境的增量源码。解压到同一 work 目录，用 `python run_checker3d.py` 重跑六卷。普通文件入口为 `python mrnet_checker3d.py encode-file E3 input.npy out.stream` 和 `python mrnet_checker3d.py decode-file out.stream decoded.npy`。",""]
    (OUT/"results.md").write_text("\n".join(lines),encoding="utf8")
    with ZipFile(OUT/"checker3d-update.zip","w",ZIP_DEFLATED) as archive:
        for name in ("mrnet_checker3d.py","run_checker3d.py","report_checker3d.py"):
            archive.write(WORK/name,name)
    print("\n".join(lines[4:10]))
    print(json.dumps(pairs,indent=2))


if __name__=="__main__": main()
