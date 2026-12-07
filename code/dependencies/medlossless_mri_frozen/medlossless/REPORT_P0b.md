                                  # P0b · CT DICOM 接入和保真验证

P0a 的 G0 现在可以直接读取 CT DICOM 序列。独立解码进程从 `.mll` 恢复有序 `int16` 或 `uint16` 像素，并可将码流中的几何和 rescale 字段导出为 JSON。

## 复跑

在仓库根目录使用 `medll` 环境。将 `case_dir` 指向一个病例的 DICOM 目录。

```bash
python -m medlossless.cli audit-ct --in case_dir > data_audit.json
python -m medlossless.cli encode-ct --in case_dir --out case.mll
python -m medlossless.cli decode --in case.mll --out case.npy --metadata-out case.json
python -m medlossless.benchmark ct --in case_dir > case_metrics.json
python -m pytest tests_medlossless -q --tb=long
```

`audit-ct` 和 `encode-ct` 可加 `--series-uid` 指定序列。审计报告包含各序列的状态、拒绝原因、形状、位深、像素值域、规范像素 SHA-256 和逐层间距。合格序列默认按实际轴向覆盖由长到短选择，平局按 SeriesInstanceUID 排序。无合格序列时，命令输出审计 JSON 并返回退出码 `1`。

`benchmark ct` 对选中序列运行 G0、逐层 JPEG-LS、逐层可逆 JPEG 2000 和整卷 zstd level 19。G0 的 `bpv` 按完整 `.mll` 计费，`payload_bpv` 按扣除容器头后计费。两种逐层对照计入长度与 CRC 帧头，zstd 按单个整卷压缩帧计费。三个传统对照的数字是像素码流口径。

## 输入和码流约定

- 输入支持经典单帧 `MONOCHROME2` CT，`BitsAllocated=16`，`HighBit=BitsStored−1`。pydicom 解码原始整数像素。合成用例验证了原生小端和无损 RLE，其他压缩传输语法依赖环境可用的 pydicom 解码器。
- 由 `ImageOrientationPatient` 计算法向，将 `ImagePositionPatient` 投影后排序，相邻投影之差为层间距。轴位筛选取法向与患者头脚轴夹角余弦的绝对值至少 `0.9`。方向和像素间距一致性采用绝对容差 `1e-4`，投影间隔不超过 `0.001 mm` 的序列按重复位置拒绝。非等距层保留实际位置。
- `ct_geometry.slices` 保存每层原始 decimal string 表示的方向、位置、像素间距、rescale slope 和 intercept，以及存在时的 rescale type。体素按已存储值编码。对逐层缩放的输入，以 `ct_geometry.slices` 为准，顶层 rescale 字段对应排序后的首层。P0a `.npy` 码流沿用原头部结构。

## 实测验收

2026-11-19 在 `A30-45` 的 `tmux` 会话 `medll_p0a_1118` 完成验证。DICOM 接入、全量回归和整卷基准分别在 `p0b_ct`、`p0b_baselines` 和 `p0b_volume` 窗口运行。沿用 pydicom `3.0.2` 和 P0a 环境，使用 CPU。

| 测试 | 结果 |
| --- | --- |
| DICOM 接入 | 11 通过，0 失败，37.56 秒 |
| JPEG 2000 极值和四路基准入口 | 4 通过，0 失败，18.60 秒 |
| P0a 与 P0b 最终回归 | 115 通过，0 失败，95.83 秒 |

合成 DICOM 覆盖斜轴投影次序、非等距层、12 位有符号和 16 位有符号/无符号极值、尾组、定位像、重复位置和损坏像素。独立 CLI 解码保留原像素类型、形状及逐层几何字符串，像素不匹配数和最大绝对误差均为 `0`，规范像素 SHA-256 一致。重复编码的码流 SHA-256 一致。

## 整卷合成 DICOM 基准

将 P0a 的 `256×512×512`、`int16`、`BitsStored=12` 体模写为 256 张合成 DICOM，层间距为 1.25 mm。随后只从 DICOM 目录读取输入并进行四路评测。

| 方法 | 码流字节 | bpv | 编码秒 | 解码秒 |
| --- | ---: | ---: | ---: | ---: |
| G0 完整 `.mll` | 42,191,731 | 5.02965 | 50.083 | 65.228 |
| 逐层 JPEG-LS | 40,928,841 | 4.87910 | 2.076 | 4.576 |
| 逐层可逆 JPEG 2000 | 38,962,697 | 4.64472 | 7.583 | 10.041 |
| 整卷 zstd level 19 | 63,745,394 | 7.59904 | 57.192 | 0.256 |

G0 容器头为 57,179 B，去掉容器头后为 5.02283 bpv。四种结果的错体素数和最大绝对误差均为 0，像素 SHA-256 均为 `8edc144aa569c28a4666dad9a539bb25bf7bfa7cbd8f4208ad60eb1dc97c4c91`。G0 解码端另验证了位深和逐层几何。耗时不含 DICOM 审计、磁盘 I/O、进程启动和结果校验。

服务器日志位于 `/NEW_EDS/JJ_Group/zhanght2504/chenye/medlossless_p0a_20261118_01/p0b`，包括 `dicom_ct.log`、`baselines.log`、`pytest_final.log` 和 `synthetic_ct.json`。生成与复跑脚本为同目录的 `synthetic_benchmark.py`。真实病例审计和评测需要可用的 CT 病例目录。
