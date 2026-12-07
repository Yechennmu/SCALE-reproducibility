"""Audit byte counts and decode proofs for the two fixed development cases."""
from hashlib import sha256
import json
from pathlib import Path
from struct import Struct

WORK = Path(__file__).resolve().parent
OUT = WORK.parent / "outputs/mrnet-fused"
HEADER = Struct("<8sB3H")
LENGTH = Struct("<I")
MODES = ("even-columns", "full-raster")


def read_stream(path):
    content = path.read_bytes()
    offset = HEADER.size
    packets = []
    while offset < len(content):
        n, = LENGTH.unpack_from(content,offset)
        offset += LENGTH.size
        packets.append(content[offset:offset+n])
        offset += n
    assert offset == len(content)
    return content, HEADER.unpack_from(content), packets


def verified(case,mode):
    row = json.loads((OUT/f"{case}-{mode}.json").read_text(encoding="utf8"))
    ref = json.loads((OUT.parent/"mrnet-anchor"/f"{case}-raster.json").read_text(encoding="utf8"))
    base,bhead,bparts = read_stream(WORK/"mrnet-anchor"/f"{case}-raster.stream")
    new,nhead,nparts = read_stream(WORK/"mrnet-fused"/f"{case}-{mode}.stream")
    assert row["exact"] and ref["exact"] and row["voxel_sha256"]==ref["source_sha256"]
    assert bhead[:2]==(b"MLMRAN01",0) and nhead[:2]==(b"MLMRFS01",MODES.index(mode)) and nhead[2:]==bhead[2:]
    assert sha256(base).hexdigest()==row["baseline_sha256"]==ref["stream_sha256"]
    assert len(new)==row["new_bytes"] and len(base)==row["old_bytes"] and sha256(new).hexdigest()==row["stream_sha256"]
    assert len(bparts)==4 and bparts[0]==nparts[0]
    if mode=="even-columns":
        assert len(nparts)==3 and bparts[3]==nparts[2]
    else:
        assert len(nparts)==2
    return row


cases = ("0017","0685")
rows = {mode:[verified(case,mode) for case in cases] for mode in MODES}
n = sum(r["voxels"] for r in rows[MODES[0]])
baseline = [r["old_bytes"] for r in rows[MODES[0]]]
methods = [("栅格锚点＋补行＋补列", baseline)]
methods.extend((label,[r["new_bytes"] for r in rows[mode]]) for mode,label in
               zip(MODES,("偶数列直接栅格编码＋补列","整卷直接栅格编码")))
lines = ["# MRNet Coronal 空间拆分的两卷开发对照", "",
         "在 0017 与 0685 两卷上复用现有栅格预测器及其逐卷拟合规则，改变参与栅格编码的体素集合。"
         "三种配置使用逐字节相同的切片灰度先验。偶数列方案同时复用基线的整个补列包。"
         "完整码率以实际文件总位数除以总体素数计算，含系数、掩码、概率表、载荷及包头。", "",
         "| 方案 | 0017 字节 | 0685 字节 | 合计字节 | 整卷 bpv | 相对基线 |",
         "|---|---:|---:|---:|---:|---:|"]
for label,sizes in methods:
    size = sum(sizes)
    delta = 100*(size/sum(baseline)-1)
    lines.append(f"| {label} | {sizes[0]:,} | {sizes[1]:,} | {size:,} | {8*size/n:.6f} | {delta:+.3f}% |")
lines.extend(["", "独立于编码的进程解码了四个新码流，重建的 uint8 数组均与原始归档逐体素相同。"
              "两种配置在两卷上均增加码率，依开发筛选规则结束本轮实验。", ""])
(OUT/"results.md").write_text("\n".join(lines),encoding="utf8")
print("\n".join(lines[6:9]))
