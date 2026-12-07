# TRABIT2019 单模态 M2 Flat-Final 训练

模型沿用附件中的 M2 Flat-Final，使用 MED 预测、网络均值修正、多分辨率细化和混合因果邻域 Rice 编码。TRABIT 每个样本只有一卷 MRI，两个跨序列强度参考通道置零，单卷非零支持掩码写入码流。模型从随机初始化在 TRABIT 上训练。

| 数据划分 | 扫描数 | 用途 |
|---|---:|---|
| Kaggle 训练集子集 | 60 | 更新网络权重 |
| Kaggle 训练集子集 | 10 | 选网络宽度、学习率、检查点、Rice 参数和金字塔级数 |
| Kaggle 官方测试集 | 30 | 选参冻结后计算码率、耗时与无损校验 |

以扫描 ID 哈希固定拆分。训练读取 NIfTI 原始 `int16` 体素，去掉末尾单例维度并将 `XYZ` 转为 `ZYX`。原始体素值保持不变。`training.json` 记录扫描 ID、分组和各次训练指标。`profile.json` 保存最终码流参数和权重校验值。

## 训练与选参

| 隐藏通道 | 初始学习率 | 训练步数 | 固定验证切片的最低 Rice 残差字节数 |
|---:|---:|---:|---:|
| 16 | 0.0003 | 800 | 484,220 |
| 32 | 0.0003 | 800 | 481,752 |
| 32 | 0.0001 | 800 | 485,672 |
| 32 | 0.001 | 800 | 454,391 |
| **32** | **0.001** | **3,200** | **453,784** |

最佳检查点对应 3,197 次有效优化器更新，覆盖全部 60 例。固定验证切片的 Rice 残差载荷由初始化时的 496,887 字节降至 453,784 字节，减少 8.67%。Rice 参数按金字塔级数和 A/B 阶段分别选择。另在相同验证切片上比较 3、4、5 级的粗层与细化帧总长，最终选定 4 级。

## 官方测试集

全部 30 例 MRI、5,280 层切片和 193,290,240 个体素均通过逐体素、数据类型一致性验证。

| 方法 | 完整体素码流（bpv） | 压缩比 | 编码（ms/层） | 解码（ms/层） |
|---|---:|---:|---:|---:|
| M2 Flat-Final | **2.211522** | **7.235×** | 401.54 | 360.22 |
| JPEG-LS | 2.264515 | 7.066× | 0.352 | 0.341 |

M2 的码率比 JPEG-LS 低 2.34%，30 例均有压缩率收益。217,965 字节的检查点在 30 例中一次性计入后，M2 为 2.220543 bpv。耗时来自本机 CPU 的 8 个并行进程，每进程使用 1 个 PyTorch 线程。逐例数据见 `test-results.json`。相邻编解码路径的 31 项回归测试全部通过。

## 复现实验

从包含 `outputs` 和 `work` 的项目根目录运行以下 PowerShell 命令。使用 Python 3.10、CUDA 12.8 PyTorch 和 `requirements.txt` 中的包。`codec-source.zip` 是本次运行所用编解码模块的源码快照。

```powershell
$experiment = 'outputs/trabit-m2'
$scratch = 'work/trabit-m2-repro'
Expand-Archive -LiteralPath "$experiment/codec-source.zip" -DestinationPath "$scratch/codec"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -B "$experiment/prepare_trabit.py" --data outputs --cache "$scratch/cache" --partition train
python -B "$experiment/train_trabit.py" --codec-root "$scratch/codec" --cache "$scratch/cache" --run "$scratch/training"
python -B "$experiment/tune_trabit.py" --codec-root "$scratch/codec" --cache "$scratch/cache" --run "$scratch/training" --output "$scratch/selected"
python -B "$experiment/prepare_trabit.py" --data outputs --cache "$scratch/cache" --partition test
python -B "$experiment/evaluate_trabit.py" --codec-root "$scratch/codec" --cache "$scratch/cache" --profile "$scratch/selected/profile.json" --parts "$scratch/test-parts" --output "$scratch/test-results.json"
```

可将评测命令的 `--profile` 指向本目录现成的 `profile.json` 复用已训练的权重。码率是完整体素码流位数除以原始体素数，包含单卷掩码和容器开销。评测同时记录一次性计入网络权重的码率。JPEG-LS 基线逐切片无损编码。两种方法都测量原始体素，文件级 NIfTI 头部和 `.h5` 容器不在比较范围内。每层耗时按整卷计时除以切片数，包含模型载入和容器读写的内存开销。
