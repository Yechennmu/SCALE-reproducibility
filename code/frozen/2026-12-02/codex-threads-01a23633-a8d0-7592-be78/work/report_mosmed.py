"""Summarize only CT-3 streams with verified independent decodes."""

import csv
import json
from zipfile import ZipFile

from run_mosmed import ARCHIVES, FROZEN, LEGACY, STATE, WORK, a6
from run_mosmed import load_manifest, read_proof, verify_archive
from evaluate_external import codec_release
from run_diagnostics import profile

OUTPUT = WORK.parent / "outputs" / "mosmeddata-ct3"
MODES = {"baseline": "LazyCodec A6 C2＋E0", "candidate": "LazyCodec A6 C2＋E1",
         "jpegxl": "逐切片无损 JPEG XL"}


def report():
    jobs, selection = load_manifest()
    rows = []
    with ZipFile(ARCHIVES["ct"]) as archive:
        for job in jobs:
            verify_archive(archive, job)
            for directory in (STATE, LEGACY):
                path = directory / job["case"]
                if (path / "proof.json").is_file():
                    row = read_proof(job, path)
                    rows.append((row, "continued" if directory == STATE else "prior_verified"))
                    break
    if not rows:
        raise ValueError("No independently verified CT-3 volumes")

    records = []
    for row, origin in rows:
        record = {"case": row["job"]["case"], "source_group": row["job"]["source_group"],
                  "source_zip_member": row["job"]["member"], "source_crc32": row["job"]["crc32"],
                  "voxels": row["voxels"], "all_exact": row["exact"], "proof_origin": origin}
        for mode in MODES:
            record[f"{mode}_bytes"] = row[f"{mode}_bytes"]
            record[f"{mode}_bpv"] = 8 * row[f"{mode}_bytes"] / row["voxels"]
        record["e1_sha256"] = row["candidate_sha256"]
        record["voxel_sha256"] = row.get("voxel_sha256", "")
        records.append(record)

    voxels = sum(r["voxels"] for r in records)
    total = {mode: sum(r[f"{mode}_bytes"] for r in records) for mode in MODES}
    bpv = {mode: 8 * size / voxels for mode, size in total.items()}
    comparisons = {}
    for mode in ("baseline", "jpegxl"):
        differences = [r["candidate_bytes"] - r[f"{mode}_bytes"] for r in records]
        comparisons[mode] = {
            "byte_difference": sum(differences),
            "savings_pct": -100 * sum(differences) / total[mode],
            "wins": sum(d < 0 for d in differences),
            "ties": sum(d == 0 for d in differences),
            "losses": sum(d > 0 for d in differences),
        }
    preset = profile("C2")
    asset_bytes = sum(asset["bytes"] for asset in preset["assets"].values())
    library_bytes = sum(row["bytes"] for row in codec_release()["libraries"].values())
    shared = asset_bytes + library_bytes
    archive_bpv = 8 * (total["candidate"] + shared) / voxels
    prior = sum(origin == "prior_verified" for _, origin in rows)
    n = len(rows)
    summary = {
        "complete": n == len(jobs),
        "cohort": "MosMedData CT-3",
        "target_cases": len(jobs),
        "exact_cases": n,
        "prior_verified_cases": prior,
        "newly_verified_cases": n - prior,
        "frozen_manifest_sha256": a6.digest(FROZEN),
        "storage_dtype": "int16",
        "voxels": voxels,
        "preset": "C2",
        "constant_support": preset["config"]["constant_value"],
        "checkpoint_sha256": preset["assets"]["calibrator"]["sha256"],
        "entropy_recipe": selection["recipe"],
        "modes": MODES,
        "stream_bytes": total,
        "stream_bpv": bpv,
        "e1_comparisons": comparisons,
        "e1_shared_weight_bytes": asset_bytes,
        "e1_shared_library_bytes": library_bytes,
        "e1_including_shared_bpv": archive_bpv,
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    a6.write(OUTPUT / "summary.json", summary)
    temporary = OUTPUT / "volumes.csv.part"
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(OUTPUT / "volumes.csv")

    lines = ["# MosMedData CT-3 无损压缩评测", "",
             f"已验证 **{n}/{len(jobs)}** 卷，共 **{voxels:,}** 个原始有符号 16 位体素。",
             f"沿用原实验的 CT-3 测试队列，复核并复用 {prior} 份既有的独立解码证明与码流，"
             f"本轮新完成 {n - prior} 份。CT-2 用于既有训练及配置选择，CT-4 为留出组。", "",
             "| 方法 | 完整码流字节 | 位/体素 |",
             "|---|---:|---:|"]
    lines.extend(f"| {label} | {total[mode]:,} | {bpv[mode]:.5f} |" for mode, label in MODES.items())
    lines.extend(["", "| E1 对照 | 码流字节差（E1 − 对照） | 相对节省 | E1 胜 / 平 / 负 |",
                  "|---|---:|---:|---:|"])
    for mode, cmp in comparisons.items():
        lines.append(f"| {MODES[mode]} | {cmp['byte_difference']:+,} | {cmp['savings_pct']:+.2f}% | "
                     f"{cmp['wins']} / {cmp['ties']} / {cmp['losses']} |")
    lines.extend(["",
                  f"E1 的压缩比为 **{16 / bpv['candidate']:.2f}×**。按原口径一次性计入 "
                  f"{shared:,} 字节共享权重和原生解码库后，码率为 **{archive_bpv:.5f} bpv**。",
                  "",
                  "A6 采用冻结的 CT C2 预测器和 −2048 恒定值支撑，E1 使用冻结的按尺度 ZigZag–Rice 表。"
                  "三种方法对每个计入结果的病例均通过整卷解码及无损校验。"
                  "码率为完整体素码流的总位数除以总体素数，包含码流头和包长。"
                  " 计量范围为体素数组，NIfTI 文件头和几何元数据另计。", ""])
    a6.atomic_data(OUTPUT / "results.md", "\n".join(lines).encode("utf-8"))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    report()
