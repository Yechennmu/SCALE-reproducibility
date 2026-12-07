# P0a · CT 像素域无损 G0 工程基线

## 运行环境

2026-11-19（UTC+8）在 `A30-45` 的 Ubuntu 20.04.3 LTS 上运行。服务器会话为 `medll_p0a_1118`，工作目录为 `/NEW_EDS/JJ_Group/zhanght2504/chenye/medlossless_p0a_20261118_01`。编解码与基准使用 Intel Xeon Platinum 8352V CPU，设置 `OMP_NUM_THREADS=2`、`MKL_NUM_THREADS=2` 和 `OPENBLAS_NUM_THREADS=2`，并隐藏 CUDA 设备。

| 项目 | 实测结果 |
| --- | --- |
| GPU 1 | NVIDIA A30，24,576 MiB，算力 `(8, 0)`。检查开始时 16 MiB 已用，利用率 0%，无计算进程 |
| NVIDIA 驱动和 CUDA | 驱动 `550.54.14`，`nvidia-smi` 显示 CUDA `12.4`，PyTorch 运行时为 CUDA `12.8` |
| GPU 检查 | `torch.cuda.is_available()`、算力检查、1024×1024 矩阵乘法和 `conv2d` 均通过 |
| `medll` | Python `3.11.18`，torch `2.7.1+cu128`，NumPy `1.26.4` |
| CompressAI | `1.2.8` 源码构建。`BufferedRansEncoder`、`RansDecoder`、`GaussianConditional` 均可导入 |
| JPEG-LS | imagecodecs `2024.12.30`。512×512 全范围 `uint16` 往返完全一致，码流 36,178 B |
| 依赖 | `pip check` 通过。`requirements-medical.txt` 为服务器 `pip freeze`，含 Python 和 CUDA 注记 |

环境日志见服务器的 `setup_offline.log` 和 `setup_deps.log`。

## Scale 表和 rANS 逃逸

通过 CompressAI `GaussianConditional.update_scale_table` 从 `0.11` 到 `1024` 对数等距生成 96 档。量化 CDF 最大行长为 12,517 项，所有档位通过验证，上界保留 `1024`。

首轮整卷基准的独立解码进程报 `BitstreamError: scale table fingerprint mismatch`，解码 CLI 返回 1，基准进程以 `subprocess.CalledProcessError` 退出。完整输出见服务器 `p0a_run.log`。随后独立生成 CDF 时也观测到两种指纹。最终的编码和解码统一读取 `g0_cdf.npz`。该文件保存 CompressAI 生成并验证通过的 CDF、有效行长、偏移量和 scale 表。码流保存固定 G0 模型标识和这份表的实际指纹，解码核对后再读取像素。

表指纹为 `c217b12ff0903fe50de37a4f330ae9c40caa39fa191656bd2d804f87774d9163`。探针覆盖 96 档、所有给定幅度及适用的正负号，共 1,056 组，全部精确还原。

| 符号幅度 | 发生逃逸的组合数 | bypass 位数（等效字节） | 单组 rANS 码流实测字节 |
| ---: | ---: | --- | --- |
| 0 | 0 / 96 | 0（0 B） | 8 |
| 1 | 0 / 192 | 0（0 B） | 8 |
| 100 | 104 / 192 | 0 或 12（0 或 1.5 B） | 8 或 12 |
| 10,000 | 192 / 192 | 20（2.5 B） | 8 或 12 |
| 65,535 | 192 / 192 | 24（3 B） | 12 |
| 131,071 | 192 / 192 | 24（3 B） | 12 |

单组字节数含 rANS 终态及短流填充。bypass 位在 rANS 流内，按 CompressAI 的 4 位逃逸长度字段和 4 位数据块计数。等效字节已包含在 `rans_bytes_including_bypass`，汇总总字节时只计一次。全部 1,056 行数据见服务器 `escape_final.json`。

## 验证与复跑

最终回归结果为 **100 通过、0 失败**，用时 52.46 秒。完整测试输出见服务器 `pytest_final.log`。`p0a_final.exit` 为 `0`。

回归套件覆盖约定的形状、级数、位深和组尾组合，以及 JPEG-LS 到 zstd 回退、单层随机访问、容器截断、损坏长度和帧校验、重复编码 SHA-256、独立进程只读码流解码。对像素往返同时比较 dtype、形状、错体素数、最大绝对误差和规范小端像素 SHA-256。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -m medlossless.benchmark escape
python -m pytest tests_medlossless -q --tb=long
python -m medlossless.benchmark volume
```

## 整卷基准

体模为固定整数二次曲面加均匀整数噪声，种子 `20261118`，形状 `256×512×512`，`int16`，`BitsStored=12`，共 67,108,864 体素。G0 使用 `G=8`、`L=3`、`c=1.0`。G0 的 bpv 含完整容器。逐层 JPEG-LS 加 `2048` 后编码，计入每层 12 B 长度及 CRC 帧头。zstd level 19 编码整卷规范小端像素字节。用时为单轮编解码墙钟时间，计入容器处理和所需的数据转换，文件 I/O、进程启动和结果校验均独立于计时。数据用于 P0a 工程合理性检查。

| 编解码器 | 码流字节 | bpv | 编码秒 | 解码秒 |
| --- | ---: | ---: | ---: | ---: |
| G0 | 42,137,466 | 5.02318 | 37.478 | 50.736 |
| 逐层 JPEG-LS | 40,928,841 | 4.87910 | 2.424 | 2.886 |
| 整卷 zstd level 19 | 63,745,394 | 7.59904 | 51.097 | 0.246 |

三种方法均保留原 dtype 和形状，`mismatch_voxels=0` 且 `max_abs_error=0`。规范像素 SHA-256 均为 `8edc144aa569c28a4666dad9a539bb25bf7bfa7cbd8f4208ad60eb1dc97c4c91`。G0 在这次合成体模上比逐层 JPEG-LS 多 1,208,625 B，约 2.95%。

G0 分段为头部 2,914 B、锚层 5,116,882 B、最粗级 746,498 B、rANS 36,271,172 B。rANS 分段内的 bypass 为 792,516 位，等效 99,064.5 B。原始结果见服务器 `benchmark_final.json`。

## 实现约定与遗留项

- 按更新的硬件要求使用服务器 CUDA 算力 `(8, 0)`。网络下载中断后复用了已下载的 CUDA 安装包，由本机补齐 Linux 依赖安装包。CompressAI 的发布 wheel 需要更新的 glibc，因此在服务器源码构建。
- `sigma` 的平均绝对差定义为所有有效邻居无序对的平均 `|a-b|`。有效邻居少于两个时取差值 0，随后应用 `sigma` 下限 0.5。像素、预测、差值和残差使用整数运算。
- 每个锚层和最粗级帧分别记录 JPEG-LS 或 zstd ID，允许一卷混用两种。空阶段写入长度 0，非空且少于四个符号的 rANS 帧补零，解码验证再丢弃。
- 像素容器支持单层随机访问，重建原数组 dtype 和端序。当前入口为 `.npy`，DICOM/NIfTI 文件读写与其他临床元数据留到后续阶段。像素重点验证范围为 16 位 CT 样式数据。
- 本地分支 `medical-lossless` 基于 `5ab719a`，P0a 文件保存在工作树。本地新增 commit 列表为空。
