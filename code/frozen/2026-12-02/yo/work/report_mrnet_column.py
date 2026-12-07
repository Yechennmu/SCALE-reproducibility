"""Recount the physical packets and report the matched two-volume trial."""
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack_from

WORK = Path(__file__).resolve().parent
OUT = WORK.parent/"outputs/mrnet-column"


def packets(raw, start=0):
    while start < len(raw):
        size, = unpack_from("<I", raw, start)
        stop = start+4+size
        if stop > len(raw):
            raise ValueError("Truncated packet")
        yield raw[start+4:stop]
        start = stop


def check(case):
    info = json.loads((OUT/f"{case}.json").read_text(encoding="utf8"))
    ref = (WORK/"mrnet-anchor"/f"{case}-raster.stream").read_bytes()
    new = (WORK/"mrnet-column"/f"{case}.stream").read_bytes()
    assert info["exact"] and len(ref)==info["old_bytes"] and len(new)==info["new_bytes"]
    assert sha256(ref).hexdigest()==info["baseline_sha256"] and sha256(new).hexdigest()==info["stream_sha256"]
    a,b = list(packets(ref,15)),list(packets(new,15))
    assert len(a)==len(b)==4 and a[:3]==b[:3]
    old,trial = list(packets(a[3])),list(packets(b[3]))
    assert old[:5]==trial[:5] and len(old)+1==len(trial)
    overhead = len(trial[5])+4
    payload_saved = sum(map(len,old[5:]))-sum(map(len,trial[6:]))
    assert overhead==info["extra_coef_bytes"] and len(ref)-len(new)==payload_saved-overhead
    return dict(info,payload_saved=payload_saved)


rows = [check(c) for c in ("0017","0685")]
totals = {k:sum(r[k] for r in rows) for k in ("voxels","old_bytes","new_bytes","old_column","new_column",
                                              "extra_coef_bytes","old_abs","new_abs","nonzero","payload_saved")}
v,old,new = (totals[k] for k in ("voxels","old_bytes","new_bytes"))
gain = 100*(1-new/old)
old_mae = totals["old_abs"]/totals["nonzero"]
new_mae = totals["new_abs"]/totals["nonzero"]
lines = ["# MRNet Coronal 补列阶段因果误差校正", "",
         "在 0017、0685 两个开发卷上，对已冻结的栅格锚点版做配对试验。旧补列预测器使用面内六个因果位置"
         "以及前一切片同位置的插值误差。本次在其输出上拟合一次校正，利用邻近已解码位置的预测误差、"
         "较远的插值误差、前一切片的预测误差，以及按已知两侧灰度匹配的局部细节。"
         "每卷对 36 个已有分组拟合 26 项系数，量化后写入补列包。概率表、尺度、先验、锚点和补行包均沿用同卷原版。",
         "", "| 病例 | 原整卷字节 | 新整卷字节 | rANS 载荷节省 | 新增系数及包头 | 整卷净节省 |", "|---|---:|---:|---:|---:|---:|"]
for r in [*rows, dict(case="合计",**totals)]:
    lines.append(f"| {r['case']} | {r['old_bytes']:,} | {r['new_bytes']:,} | {r['payload_saved']:,} | "
                 f"{r['extra_coef_bytes']:,} | {r['old_bytes']-r['new_bytes']:,} |")
lines.extend(["",f"按 {v:,} 个体素加权，整卷从 {8*old/v:.6f} 降到 {8*new/v:.6f} bpv，降幅 {gain:.3f}%。"
              f"补列包本身缩小 {100*(1-totals['new_column']/totals['old_column']):.3f}%。在补列阶段编码的 "
              f"{totals['nonzero']:,} 个非零体素上，预测 MAE 从 {old_mae:.4f} 降到 {new_mae:.4f}。", "",
              f"即使这组系数可以免费传输，沿用本轮预测和概率表时，整卷降幅也只有 "
              f"{100*totals['payload_saved']/old:.3f}%。两个新码流均由独立进程解码，与原始 uint8 数组逐体素比对。"
              "原版的补列 rANS 载荷已逐切片回放并逐字节复现。每卷的系数及包长计入码流，"
              f"新增原生库 {(WORK/'mrnet-column/mrnet_column.dll').stat().st_size:,} 字节按共享资源另计。", "",
              "整卷改善低于约定的 1% 开发筛选线，本轮在开发集结束。120 卷正式结果沿用栅格锚点版的 3.730623 bpv。",""])
(OUT/"results.md").write_text("\n".join(lines),encoding="utf8")
print(8*old/v,8*new/v,gain,old_mae,new_mae)
