"""Report byte-paired CT-3 comparisons for the independently verified raster volumes."""

import csv

from run_mosmed_anchor import WORK, a6, load_manifest, read_existing
from evaluate_external import codec_release
from run_diagnostics import profile

OUTPUT = WORK.parent / "outputs" / "mosmeddata-raster"
LABELS = {"raster": "有符号整数栅格锚点迁移版", "e1": "冻结 LazyCodec A6 C2＋E1",
          "e0": "LazyCodec A6 C2＋E0", "jpegxl": "逐切片无损 JPEG XL"}


def report():
    jobs, selection = load_manifest()
    records = []
    for job in jobs:
        proof = read_existing(job)
        if proof is None or not proof.get("exact"):
            continue
        record = {key: proof[key] for key in (
            "case", "dtype", "voxels", "exact", "source_sha256", "e1_sha256", "raster_sha256",
            "refinement_sha256", "e1_anchor_packet_bytes", "raster_anchor_packet_bytes",
        )}
        record["depth"], record["height"], record["width"] = proof["shape"]
        for name in LABELS:
            record[f"{name}_bytes"] = proof[f"{name}_bytes"]
            record[f"{name}_bpv"] = 8 * proof[f"{name}_bytes"] / proof["voxels"]
        records.append(record)
    if not records:
        raise ValueError("No independently verified raster volumes yet")
    count = len(records)
    voxels = sum(r["voxels"] for r in records)
    totals = {m: sum(r[f"{m}_bytes"] for r in records) for m in LABELS}
    bpv = {m: 8 * size / voxels for m, size in totals.items()}
    anchors = {m: sum(r[f"{m}_anchor_packet_bytes"] for r in records) for m in ("e1", "raster")}
    differences = {}
    for name in ("e1", "jpegxl"):
        diff = [r["raster_bytes"] - r[f"{name}_bytes"] for r in records]
        differences[name] = dict(delta_bytes=sum(diff), savings_percent=-100 * sum(diff) / totals[name],
                                 wins=sum(x < 0 for x in diff), ties=sum(x == 0 for x in diff),
                                 losses=sum(x > 0 for x in diff))
    preset = profile("C2")
    shared = sum(a["bytes"] for a in preset["assets"].values())
    shared += sum(row["bytes"] for row in codec_release()["libraries"].values())
    added_library = (WORK / "mosmed_anchor.dll").stat().st_size
    raster_archive_bpv = 8 * (totals["raster"] + shared + added_library) / voxels
    frozen_archive_bpv = 8 * (totals["e1"] + shared) / voxels
    summary = dict(
        cohort="MosMedData CT-3", complete=count == len(jobs), verified=count, target=len(jobs),
        voxels=voxels, storage_dtype="int16", max_abs_error=0,
        grid_stride=1 << preset["settings"]["levels"], same_refinement_packets=count,
        entropy_recipe=selection["recipe"], stream_bytes=totals, stream_bpv=bpv,
        anchor_packet_bytes_before_brotli=anchors, raster_comparisons=differences,
        baseline_shared_bytes=shared, raster_native_library_bytes=added_library,
        raster_archive_bpv=raster_archive_bpv, e1_archive_bpv=frozen_archive_bpv,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    a6.write(OUTPUT / "summary.json", summary)
    temporary = OUTPUT / "volumes.csv.part"
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(OUTPUT / "volumes.csv")
    lines = [
        "# MosMedData CT-3 栅格锚点迁移", "",
        f"**{count}/{len(jobs)}** 例通过独立整卷解码，共 **{voxels:,}** 个原始有符号 16 位体素。"
        "逐体素最大绝对误差为 0。",
        "", "| 完整体素码流 | 字节 | 位/体素 |", "|---|---:|---:|",
    ]
    lines.extend(f"| {label} | {totals[name]:,} | {bpv[name]:.5f} |" for name, label in LABELS.items())
    lines.extend(["", "| 迁移版对照 | 码流字节差 | 相对节省 | 胜 / 平 / 负 |", "|---|---:|---:|---:|"])
    for name, stats in differences.items():
        lines.append(f"| {LABELS[name]} | {stats['delta_bytes']:+,} | {stats['savings_percent']:+.3f}% | "
                     f"{stats['wins']} / {stats['ties']} / {stats['losses']} |")
    lines.extend([
        "",
        "以同卷冻结版为基线，在 CT 原有每轴步长 16 的最粗面内栅格上按行扫描。"
        "预测读取本切片已恢复邻域和上一切片，沿用 MRNet 的 28 项设计和逐卷 Q8 系数拟合。"
        "用于预测分组的三个强度阈值取 −950、−300、150，边界与掩码背景取 −2048。"
        "逐体素残差使用模 65,536 的可逆无符号表示，沿用每切片 Zstd 级别 3。"
        f"原细化包在 Brotli 外层解包后与冻结 E1 逐字节一致，共核对 {count} 卷。"
        "完整码流继续使用 Brotli 级别 11，计入栅格参数和头部。",
        "",
        f"联合 Brotli 封装前的锚点包从 **{anchors['e1']:,}** 字节变为 **{anchors['raster']:,}** 字节。"
        f"按同一口径摊入冻结版权重与库，以及迁移版新增的 {added_library:,} 字节本地解码库，"
        f"冻结 E1 为 **{frozen_archive_bpv:.5f} bpv**，迁移版为 **{raster_archive_bpv:.5f} bpv**。",
        "",
        "沿用 CT-3 原正式测试队列。原始 NIfTI 的整数体素以存储域读取。"
        "码率统计范围为体素码流，源文件头及几何元数据另计。",
        "",
    ])
    a6.atomic_data(OUTPUT / "results.md", "\n".join(lines).encode("utf-8"))
    print(f"{count}/{len(jobs)} | raster {bpv['raster']:.7f} | E1 {bpv['e1']:.7f} | JPEG XL {bpv['jpegxl']:.7f}")


if __name__ == "__main__":
    report()
