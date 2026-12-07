"""Verify and aggregate paired MRI rates from the frozen benchmark."""
import csv
import json

from mri_transfer import DATASETS, OUT, RELEASE, checksum, plan, save, slot


def main():
    rows = []
    for job in plan():
        directory = slot(job)
        row = json.loads((directory / "proof.json").read_bytes())
        if not row["exact"] or any(row[k] != v for k,v in job.items()):
            raise ValueError(f"Unverified or mismatched proof at {directory}")
        for key in ("codec","jpegxl"):
            stream = (directory / f"{key}.stream").read_bytes()
            if len(stream) != row[f"{key}_bytes"] or checksum(stream) != row[f"{key}_sha256"]:
                raise ValueError(f"Wrong stream or size at {directory}")
        row["shape"] = "×".join(map(str,row["shape"]))
        for key in ("codec","jpegxl","prior_a6"):
            row[f"{key}_bpv"] = 8*row[f"{key}_bytes"]/row["voxels"]
        row["saving_pct_vs_jpegxl"] = 100*(1-row["codec_bytes"]/row["jpegxl_bytes"])
        row["saving_pct_vs_a6"] = 100*(1-row["codec_bytes"]/row["prior_a6_bytes"])
        rows.append(row)
    if len(rows) != 33:
        raise ValueError("Expected 33 proof records")
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"volumes.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    lines = ["# 四个 MRI 数据集的逐卷无损压缩实测", "",
             "每套数据使用 3 个既有测试病例。两层因果预测和逐卷小网络来自 MosMedData 上达到 4.57147 bpv 的发布版。"
             "沿用两个细化层各 3,200 步的逐卷拟合，每卷的模型权重都计入码流。", "",
             "| 数据集 | 已验证病例 | 已验证卷 | 本次模型 bpv | 同卷 JPEG XL bpv | 同卷既有 A6 bpv | 比 JPEG XL 节省 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    cases = []
    for dataset,label in DATASETS.items():
        selected = [r for r in rows if r["dataset"] == dataset]
        case_ids = sorted({r["case"] for r in selected})
        voxels = sum(r["voxels"] for r in selected)
        size = {key:sum(r[f"{key}_bytes"] for r in selected) for key in ("codec","jpegxl","prior_a6")}
        rate = {key:8*n/voxels for key,n in size.items()}
        jpeg_saving = 100*(1-size["codec"]/size["jpegxl"])
        jpeg_wins = sum(r["codec_bytes"]<r["jpegxl_bytes"] for r in selected)
        a6_wins = sum(r["codec_bytes"]<r["prior_a6_bytes"] for r in selected)
        mismatch = sum(r["prior_jpegxl_bytes"] not in (None,r["jpegxl_bytes"]) for r in selected)
        lines.append(f"| {label} | {len(case_ids)}/{len(case_ids)} | {len(selected)}/{len(selected)} | "
                     f"{rate['codec']:.5f} | {rate['jpegxl']:.5f} | {rate['prior_a6']:.5f} | {jpeg_saving:+.2f}% |")
        summary[dataset] = {"cases":case_ids,"volumes":len(selected),"verified":len(selected),"voxels":voxels,
                            "bytes":size,"bpv":rate,"saving_pct_vs_jpegxl":jpeg_saving,
                            "saving_pct_vs_a6":100*(1-size["codec"]/size["prior_a6"]),
                            "wins_vs_jpegxl":jpeg_wins,"wins_vs_a6":a6_wins,
                            "historical_jpegxl_size_mismatches":mismatch}
        cases.append(f"- **{label}**：{', '.join(case_ids)}。本次模型逐卷胜出 "
                     f"{jpeg_wins}/{len(selected)}（JPEG XL）和 {a6_wins}/{len(selected)}（既有 A6）。")
    lines.extend(["", *cases, "",
                  "MSD 取官方 imagesTs 清单前三例，每例四模态。BraTS 保留原先导组两例原生 int16 病例，"
                  "另外从已验证完整测试清单按病例编号选取第一例四模态均为 int16 的病例补足三例。"
                  "原先导组的第三例具有非整数 float32 强度。IXI 保留原先导组的三个站点，各含 T2、PD。TRABIT 使用原先导组 T1。", "",
                  "MRI 背景零值通过可逆的 16 位模平移映到 CT 编解码器使用的背景值 −2048。"
                  "码流计入 9 字节的数据类型封装。MSD 的原始 float32 样本均经检查可精确表示为 uint16，"
                  "解码恢复原始 float32 样本字节。其余输入和解码输出为原始 int16。新模型与 JPEG XL 的 33 卷都通过独立解码和逐体素核对。", "",
                  "码率为完整体素码流的总位数除以总体素数。JPEG XL 本次逐轴向切片重新编码并计入封装。"
                  "既有 A6 使用通过历史无损验证、数据指纹匹配的同卷码流大小，卷外公共权重和解码库按原口径另计。"
                  "两种新测码流的统计范围为体素数组，NIfTI 文件头和空间元数据另计。", ""])
    mismatches = sum(x["historical_jpegxl_size_mismatches"] for x in summary.values())
    if mismatches:
        lines.append(f"有 {mismatches} 卷本次重新生成的 JPEG XL 码流字节数与历史记录不同，表内采用本次完成解码核验的实际字节数。")
    save(OUT/"results.md",chr(10).join(lines).encode("utf-8"))
    save(OUT/"summary.json",json.dumps({"release_sha256":checksum(RELEASE.read_bytes()),
        "verified_cases":12,"verified_volumes":33,"max_abs_error":0,"datasets":summary},indent=2).encode())
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
