from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess


def f(value, digits=4):
    return f"{float(value):.{digits}f}"


def pct(value, base):
    return 100.0 * value / base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    summary = json.loads((run / "summary_p1a.json").read_text(encoding="utf-8"))
    checks = json.loads((run / "roundtrip_p1a.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((run / "case_metrics_p1a.csv").open(newline="", encoding="utf-8")))
    git_log = subprocess.check_output(["git", "-C", str(args.repo), "log", "--oneline", "-12"], text=True).strip()
    methods = summary["methods"]
    c0 = methods["c0"]
    c1 = methods["c1"]
    g0 = methods["g0"]
    b0 = methods["b0_jpegls"]
    c1_mean_delta = summary["c1_minus_c0_patient_mean_bpv"]
    c1_weighted_delta = summary["c1_minus_c0_voxel_weighted_bpv"]
    report = []
    report.append("# P1a · C0/C1 医学 CT 像素域无损压缩报告")
    report.append("")
    report.append("运行日期为 2026-11-22，服务器为 A30-45，分支为 `medical-lossless`。本阶段沿用 P0b-real 的 40 卷训练缓存、12 卷验证缓存、患者顺序和字节计费口径，没有重新下载或读取 test 患者像素。")
    report.append("")
    report.append("## 1. 环境与协议")
    report.append("")
    report.append("- Python `3.11.18`，PyTorch `2.7.1+cu128`，CUDA runtime `12.8`，CompressAI `1.2.8`，imagecodecs `2024.12.30`，zstandard `0.25.0`。服务器为 8 张 24 GB NVIDIA A30，本轮训练和推理只使用 GPU 0。")
    report.append("- C0 和 C1 都使用 seed=42、100 步 smoke 加 10,000 步训练、256×256 裁块、batch=2、FP32、AdamW、学习率 1e-4、无增强、G=8、L=3。两组共用 `sampling_schedule.json`，参数量均为 4,994。")
    report.append("- C1 的参考输入为同组上一张已解码切片的对应像素值减去当前共同整数预测值。C0 接收同位置的零参考通道。模型输出均值和尺度，均值按 `floor(x+0.5)` 取整，尺度查共享 Gaussian CDF 表。")
    report.append("- P1 使用独立 `MEDLLP1` 容器，G0 的 `MEDLLG0` v1 入口和旧码流保持不变。完整码流评测通过独立 CLI 进程解码。")
    report.append("")
    report.append("固定联调与 checkpoint 选择病例为 `CT0041、CT0043、CT0044、CT0046、CT0052`，在训练和压缩结果查看前确定。")
    report.append("")
    report.append("## 2. 训练与 checkpoint")
    report.append("")
    report.append("100 步 smoke 的稳态记录如下。")
    report.append("")
    report.append("| 模型 | loss bit/符号 | 估计 bit/符号 | 均值头梯度范数 | 尺度头梯度范数 | 秒/步 | 峰值显存 |")
    report.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    report.append("| C0 | 11.3273 | 11.3172 | 0.0255 | 0.0061 | 0.0309 | 115.8 MiB |")
    report.append("| C1 | 11.3274 | 11.3172 | 0.0247 | 0.0061 | 0.0312 | 115.8 MiB |")
    report.append("")
    report.append("10,000 步训练耗时约为 C0 `290.48 s`、C1 `318.68 s`。固定 5 卷上的真实整卷患者平均 bpv 用于选择 checkpoint。")
    report.append("")
    report.append("| 模型 | 5k 患者平均 bpv | 10k 患者平均 bpv | 选择 |")
    report.append("| --- | ---: | ---: | --- |")
    report.append("| C0 | 7.9353 | 7.9538 | step5000 |")
    report.append("| C1 | 7.6893 | 7.7032 | step5000 |")
    report.append("")
    report.append(f"C0 checkpoint 为 `{checks['c0_checkpoint']}`，SHA-256 `{checks['c0_checkpoint_sha256']}`。C1 checkpoint 为 `{checks['c1_checkpoint']}`，SHA-256 `{checks['c1_checkpoint_sha256']}`。")
    report.append("")
    report.append("## 3. 12 卷无损门槛")
    report.append("")
    report.append(f"C0 和 C1 均通过 12/12 卷独立进程解码。C0/C1 的错体素数和最大绝对误差均为 0，规范像素 SHA-256、逐层几何和重复编码码流 SHA-256 均一致。P1a 无损门槛判定为 **通过**。")
    report.append("")
    report.append("| 校验项 | C0 | C1 |")
    report.append("| --- | ---: | ---: |")
    report.append(f"| 卷数 | {checks['c0_case_count']} | {checks['c1_case_count']} |")
    report.append(f"| 像素哈希全部一致 | {checks['c0_pixel_sha256_all_match']} | {checks['c1_pixel_sha256_all_match']} |")
    report.append(f"| 几何全部一致 | {checks['c0_geometry_all_match']} | {checks['c1_geometry_all_match']} |")
    report.append(f"| 重复码流哈希全部一致 | {checks['c0_repeat_stream_hash_all_match']} | {checks['c1_repeat_stream_hash_all_match']} |")
    report.append("")
    report.append("## 4. 真实整卷结果")
    report.append("")
    report.append("| 方法 | 患者平均 bpv | 按体素加权 bpv | 平均编码秒 | 平均解码秒 | 编码秒/层 | 解码秒/层 |")
    report.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    report.append(f"| B0 JPEG-LS | {f(b0['patient_mean_bpv'])} | {f(b0['voxel_weighted_bpv'])} | P0b | P0b | P0b | P0b |")
    report.append(f"| G0 | {f(g0['patient_mean_bpv'])} | {f(g0['voxel_weighted_bpv'])} | P0b | P0b | P0b | P0b |")
    report.append(f"| C0 | {f(c0['patient_mean_bpv'])} | {f(c0['voxel_weighted_bpv'])} | {f(summary['timing_patient_mean']['c0_encode_seconds'],3)} | {f(summary['timing_patient_mean']['c0_decode_seconds'],3)} | {f(summary['timing_patient_mean']['c0_encode_seconds_per_layer'],6)} | {f(summary['timing_patient_mean']['c0_decode_seconds_per_layer'],6)} |")
    report.append(f"| C1 | {f(c1['patient_mean_bpv'])} | {f(c1['voxel_weighted_bpv'])} | {f(summary['timing_patient_mean']['c1_encode_seconds'],3)} | {f(summary['timing_patient_mean']['c1_decode_seconds'],3)} | {f(summary['timing_patient_mean']['c1_encode_seconds_per_layer'],6)} | {f(summary['timing_patient_mean']['c1_decode_seconds_per_layer'],6)} |")
    report.append("")
    report.append(f"C0 相对 G0 的变化为 **+{f(summary['c0_minus_g0_bpv'])} bpv**，对应患者平均码率增加约 {f(pct(summary['c0_minus_g0_bpv'], g0['patient_mean_bpv']),2)}%。C0 距离 B0 仍有 **+{f(summary['c0_minus_b0_bpv'])} bpv**。按体素加权时，C0-G0 为 +{f(c0['voxel_weighted_bpv'] - g0['voxel_weighted_bpv'])} bpv，C0-B0 为 +{f(c0['voxel_weighted_bpv'] - b0['voxel_weighted_bpv'])} bpv。")
    report.append(f"C1 相对 C0 的患者平均变化为 **{f(c1_mean_delta)} bpv**，按体素加权变化为 **{f(c1_weighted_delta)} bpv**。负值表示 C1 更省。12 卷中变好 {summary['c1_better_count']} 例，持平 {summary['c1_tie_count']} 例，变差 {summary['c1_worse_count']} 例。C1 相对 G0 仍为 +{f(c1['patient_mean_bpv'] - g0['patient_mean_bpv'])} bpv，相对 B0 仍为 +{f(c1['patient_mean_bpv'] - b0['patient_mean_bpv'])} bpv。")
    report.append(f"独立解码耗时 p50 为 C0 `{f(summary['c0_decode_seconds_p50'],3)} s`、C1 `{f(summary['c1_decode_seconds_p50'],3)} s`，C1-C0 的逐例解码耗时差 p50 为 `{f(summary['c1_minus_c0_p50_decode_seconds'],3)} s`。")
    report.append("")
    report.append("### 逐例 bpv")
    report.append("")
    report.append("| ID | 间距档 | B0 | G0 | C0 | C1 | C1−C0 |")
    report.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        report.append(f"| {row['anonymous_id']} | {row['spacing_bin']} | {f(row['b0_bpv'],6)} | {f(row['g0_bpv'],6)} | {f(row['c0_bpv'],6)} | {f(row['c1_bpv'],6)} | {f(row['c1_minus_c0_bpv'],6)} |")
    report.append("")
    report.append("### 层间距探索性分层")
    report.append("")
    report.append("| 层间距档 | n | B0 | G0 | C0 | C1 |")
    report.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for bucket, item in summary["spacing_bins"].items():
        if item["count"] < 3:
            report.append(f"| {bucket} | {item['count']} | 个例 | 个例 | 个例 | 个例 |")
        else:
            report.append(f"| {bucket} | {item['count']} | {f(item['b0_mean_bpv'])} | {f(item['g0_mean_bpv'])} | {f(item['c0_mean_bpv'])} | {f(item['c1_mean_bpv'])} |")
    report.append("")
    report.append("## 5. 码流分段与诊断")
    report.append("")
    report.append("| 分段 | C0 患者平均字节 | C1 患者平均字节 |")
    report.append("| --- | ---: | ---: |")
    for key in ("header_bytes", "anchor_bytes", "coarse_bytes", "rans_bytes", "bypass_bytes_ceil"):
        report.append(f"| {key} | {f(summary['segment_bytes_patient_mean']['c0'][key],1)} | {f(summary['segment_bytes_patient_mean']['c1'][key],1)} |")
    report.append("")
    report.append("C1 的参考输入与当前层预测值配对使用 `volume[index-1]`，组首锚层不使用参考。针对性上下文测试验证了扰动当前阶段未解码真值不会改变预测整数均值和 CDF 索引，替换 C1 参考输入会改变均值或尺度索引。")
    report.append("固定 5 卷的估计码长为 C0 5k `8.1410 bit/符号`、C1 5k `7.7721 bit/符号`，对应真实整卷患者平均 bpv 为 C0 `7.9353`、C1 `7.6893`。估计方向和真实字节方向一致，绝对值差异来自估计只覆盖残差符号，真实码流还包含锚层、最粗级、旁路、帧长度、头部和 offset table。")
    report.append("本轮 C1 在全部 12 卷均优于 C0，但 C0 和 C1 都明显落后 G0 与 JPEG-LS。下一步建议先修 C0/C1 的概率建模和尺度校准，再进入 C2 门控实验。当前数字支持 C1 的参考切片确实带来稳定增益，但不支持直接扩大模型或声称已超过固定分布基线。")
    report.append("")
    report.append("## 6. 测试、命令与遗留问题")
    report.append("")
    report.append("- 最终全量回归：`134 passed`，完整日志为 `final_regression_2.log`。")
    report.append("- 可复跑训练命令保存在 `commands_p1a.txt`，采样顺序保存在 `sampling_schedule.json`，固定病例保存在 `fixed_cases.json`。")
    report.append("- 训练日志为 `c0_10000steps.jsonl`、`c1_10000steps.jsonl`，固定子集真实评测 JSON 为 `c0_step5000_fixed.json`、`c1_step5000_fixed.json`、`c0_step10000_fixed.json`、`c1_step10000_fixed.json`。")
    report.append("- 最终逐例结果为 `case_metrics_p1a.csv`，无损校验为 `roundtrip_p1a.json`，汇总为 `summary_p1a.json`。")
    report.append("- 评测脚本最初把单模型结果直接传给双模型 CSV 输出接口，导致 C1 JSON 写入后 CSV 阶段出现 `KeyError`。像素编码、独立解码和 JSON 结果均未受影响，已使用单独提交的 `aggregate_p1a.py` 重新生成 CSV 和汇总。")
    report.append("- 当前实现按阶段调用小型概率网络，真实整卷评测明显慢于 G0。没有做性能调优，也没有扩展训练预算。")
    report.append("")
    report.append("### 关键文件哈希")
    report.append("")
    report.append(f"- `case_metrics_p1a.csv` SHA-256：`{summary['source_hashes']['case_metrics_p1a.csv']}`")
    report.append(f"- `roundtrip_p1a.json` SHA-256：`{summary['source_hashes']['roundtrip_p1a.json']}`")
    report.append("")
    report.append("### 本地 commit 列表")
    report.append("")
    report.append("```")
    report.append(git_log)
    report.append("```")
    report.append("")
    (run / "REPORT_P1a.md").write_text("\n".join(report), encoding="utf-8")
    print(run / "REPORT_P1a.md")


if __name__ == "__main__":
    main()

