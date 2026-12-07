"""Recount development streams and fixed headers for the new CDF experiment."""
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack_from

WORK = Path(__file__).resolve().parent
OUT = WORK.parent / "outputs/mrnet-integer-cdf"


def packets(stream):
    offset = 0
    while offset < len(stream):
        length, = unpack_from("<I", stream, offset)
        start = offset + 4
        offset = start + length
        if offset > len(stream):
            raise ValueError("Truncated packet")
        yield stream[start:offset]


def costs(case, history=False):
    tag = f"{case}-history" if history else case
    proof = json.loads((OUT / f"{tag}.json").read_text(encoding="utf8"))
    old = (WORK / "mrnet-refinement" / case / "scale-mask.stream").read_bytes()
    new = (WORK / "mrnet-integer-cdf" / f"{tag}.stream").read_bytes()
    assert proof["exact"] and proof["old_sha256"] == sha256(old).hexdigest()
    assert proof["stream_sha256"] == sha256(new).hexdigest()
    assert new[:8] == b"MLMRIC01" and new[8] == int(history) and old[9:15] == new[9:15]
    orig, changed = list(packets(old[15:])), list(packets(new[15:]))
    assert len(orig) == len(changed) == 4 and orig[:2] == changed[:2]
    side = emitted = 0
    for a, b in zip(orig[2:], changed[2:]):
        ap, bp = list(packets(a)), list(packets(b))
        start = 5 if history else 6
        assert ap[:5] == bp[:5] and len(ap)-5 == len(bp)-start
        if not history:
            side += len(bp[5]) + 4
        emitted += sum(map(len, bp[start:])) - sum(map(len, ap[5:]))
    assert len(new)-len(old) == side+emitted and side == proof["added_side_bytes"]
    return dict(case=case, voxels=proof["voxels"], baseline=len(old), candidate=len(new),
                side=side, payload=emitted, exact=proof["exact"])


rows = [costs(case) for case in ("0017", "0685")]
total = {k: sum(row[k] for row in rows) for k in ("voxels", "baseline", "candidate", "side", "payload")}
old_bpv = 8*total["baseline"]/total["voxels"]
new_bpv = 8*total["candidate"]/total["voxels"]
lines = [
    "# MRNet Coronal 细层整数残差概率校准", "",
    "在两例此前锁定的开发卷上，对固定先行版的概率表增加整数残差分组校准，并重新分配低概率灰度的整数频数。"
    "每个细化阶段拟合一张表，量化后写入码流。粗层锚点、灰度先验、预测系数、掩码和纹理尺度均沿用同卷原始码流。"
    "对照 rANS 符号逐帧回放后可逐字节复现原载荷。", "",
    "| 病例 | 冻结版字节 | 候选字节 | rANS 载荷变化 | 新增校准表及包头 | 净变化 |",
    "|---|---:|---:|---:|---:|---:|",
]
for row in [*rows, dict(case="合计", **total)]:
    lines.append(f"| {row['case']} | {row['baseline']:,} | {row['candidate']:,} | "
                 f"{row['payload']:+,} | {row['side']:+,} | {row['candidate']-row['baseline']:+,} |")
lines.extend(["", f"按 {total['voxels']:,} 个体素汇总，冻结版为 {old_bpv:.6f} bpv，候选为 {new_bpv:.6f} bpv，"
              f"变化 {new_bpv-old_bpv:+.6f} bpv。两个新码流均经独立进程逐体素无损验收。",
              "逐卷发送校准表使两卷的完整码流均增大。", ""])
history = [costs(case, True) for case in ("0017", "0685")]
hist_bytes = sum(row["candidate"] for row in history)
lines.extend(["## 用已解码切片更新概率", "",
              "在每个细化阶段，编码和解码双方从相同的中性参数起步。每解完一张切片，以已知整数误差的观测频数与"
              "预测频数更新下一张切片的校准因子。这个版本与冻结版使用相同字节数的模式字段，额外校准表占 0 字节。", "",
              "| 病例 | 冻结版字节 | 用历史切片更新后的字节 | 净变化 |", "|---|---:|---:|---:|"])
for row in history:
    lines.append(f"| {row['case']} | {row['baseline']:,} | {row['candidate']:,} | {row['payload']:+,} |")
lines.extend(["", f"两卷合计 {hist_bytes:,} 字节，{8*hist_bytes/total['voxels']:.6f} bpv，较冻结版"
              f"节省 {total['baseline']-hist_bytes:,} 字节（{100*(1-hist_bytes/total['baseline']):.3f}%）。"
              "两卷均通过独立进程逐体素无损验收。收益低于此前约定的 1% 开发筛选线，正式 120 卷评测仍使用冻结版。", ""])
(OUT / "results.md").write_text("\n".join(lines), encoding="utf8")
print(total, old_bpv, new_bpv)
