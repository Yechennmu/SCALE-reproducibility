# BraTS and IXI complete-volume evaluation

| Cohort | Volumes | Full-stream bpv per stored voxel | JPEG XL | Full-stream joint bpv | Including shared resources per stored voxel |
|---|---:|---:|---:|---:|---:|
| BraTS four sequences | 500 | 1.420965 | 1.668039 | 5.683861 | 1.423153 |
| IXI T2 + PD | 232 | 3.638481 | 3.771888 | 7.276963 | 3.642532 |
| IXI additional single sequences | 2 | 4.862682 | 4.657261 | — | 7.018587 |

Rates include physical headers, support masks, correction tables, rounding information, and any dtype-restoration payloads. Shared resources include each distinct neural checkpoint and the two native decoder libraries once per stated cohort. NIfTI metadata and the general runtime are excluded.

BRATS uses 369,800 distinct shared neural parameters and 1,086,636 checkpoint bytes across its evaluated configurations.
IXI uses 421,866 distinct shared neural parameters and 1,309,537 checkpoint bytes across its evaluated configurations.

## 开发集整卷对照

各数据集用 3 例选检查点，再用另 3 例确认。source 使用 TRABIT 主干和校正权重，zero 使用数据集原 M2 和冻结的 TRABIT 校正权重，cal 后的数字为冻结 M2 时训练校正网络的步数。表中 bpv 的分母为所有已存储体素数。

| 数据集 | 用途 | 检查点 | 病例数 | 卷数 | 完整码流 bpv | 配对 JPEG XL bpv |
|---|---|---|---:|---:|---:|---:|
| BRATS | 检查点选择 | source | 3 | 12 | 1.069631 | 1.318259 |
| BRATS | 检查点选择 | zero | 3 | 12 | 1.069040 | 1.318259 |
| BRATS | 检查点选择 | cal3600 | 3 | 12 | 1.059792 | 1.318259 |
| BRATS | 检查点选择 | cal10800 | 3 | 12 | 1.053286 | 1.318259 |
| BRATS | 独立开发病例复验 | cal10800 | 3 | 12 | 0.841054 | 1.075778 |
| IXI | 检查点选择 | source | 3 | 6 | 4.187217 | 4.052326 |
| IXI | 检查点选择 | zero | 3 | 6 | 3.970323 | 4.052326 |
| IXI | 检查点选择 | cal3600 | 3 | 6 | 3.919615 | 4.052326 |
| IXI | 检查点选择 | cal10800 | 3 | 6 | 3.904237 | 4.052326 |
| IXI | 检查点选择 | joint-cal10800 | 3 | 6 | 3.886382 | 4.052326 |
| IXI | 独立开发病例复验 | cal10800 | 3 | 6 | 3.643924 | 3.788499 |
| IXI | 独立开发病例复验 | joint-cal10800 | 3 | 6 | 3.625160 | 3.788499 |

## 正式测试的 GPU 耗时和模型大小

时间为 GPU 模式下每卷编解码的实测经过时间，包含 CPU 端的逐卷拟合、算术编码或解码等步骤。合计时间逐卷相加，并行运行的卷分别计时。检查点和解码库按文件内容去重。

| 数据集 | 检查点 | 无损校验卷数 | 编码合计（秒） | 解码合计（秒） | 编码秒/卷 | 解码秒/卷 | 参数量 | 检查点字节 | 解码库字节 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BRATS | cal10800 | 500/500 | 17481.8 | 14443.0 | 34.96 | 28.89 | 369,800 | 1,086,636 | 134,144 |
| IXI | joint-cal10800 | 234/234 | 16659.1 | 10585.8 | 71.19 | 45.24 | 421,866 | 1,309,537 | 134,144 |

[Subject partitions, checkpoints and CPU/GPU validations](frozen-test-protocol.json) · [Per-volume measurements](test-volumes.json) · [Per-modality measurements](test-summary.json)
