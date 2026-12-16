# SCALE 按病例处理缺失序列

在 SCALE-reproducibility 根目录运行，使用现有 Windows CUDA 环境。每位患者提供一个 NPZ，其中只放实际采集到的三维 ZYX 数组，支持 int16、uint16 和 float32。不同患者可有不同的键，输入顺序任意。输出仅保留已提供的序列名、形状、数据类型和体素值。NIfTI 的空间头信息需由上游保存。

| 配置 | 可用键，按固定编码次序排列 |
|---|---|
| brats | t1, t1ce, t2, flair |
| msd-task01 | t1, t1ce, t2, flair |
| ixi | T2, PD |

例如，只有 T1 和 FLAIR 时用 Python 生成输入 `np.savez("case.npz", t1=t1, flair=flair)`。缺失项直接省略。MSD 原始四维文件的通道顺序为 flair、t1、t1ce、t2，按名称取出后分别转为 ZYX。

```powershell
python scripts/scale_case.py encode brats case.npz case.stream
python scripts/scale_case.py decode brats case.stream restored.npz
```

同一空间网格上已配准的多卷共享实际输入的非零区域并集。两端按原顺序定位残差权重，缺失参考的残差贡献为零。每卷沿用原有的校正开关选择规则。单卷或形状不同的多卷独立编码。形状相同但未配准时在 encode 命令末尾加 `--independent`。空病例报错。

缺序列或含 uint16 输入的容器在原格式前增加 10 字节，含 SCLSUB01、存在位图和无符号类型位图，最低位对应第一种序列。用新版入口解码并指定相同的数据集配置。原完整病例采用原评测的数据类型时仍使用旧格式。

## 验证

编码和解码都可加 `--checksum`，分别写入和强制检查 SHA-256 校验信息，每例增加 40 字节。默认格式沿用论文计量口径。请将示例目录替换成实际数据目录。直接运行 brats_missing.py 可核算归档结果，提供数据目录和新输出路径可重新编解码。

```powershell
python scripts/check_scale_case.py synthetic subsets.json
python scripts/check_scale_case.py real cases.json --msd-root "D:/datasets/MSD-Task01"
python scripts/brats_missing.py
python scripts/brats_missing.py --data "D:/datasets/BraTS2021/prepared" --output rerun.json
```

合成验证覆盖全部 33 种非空组合及若干边界情况。真实数据验证使用本机 MSD 测试集，从三个不同病例分别保留三卷、一卷和两卷，模拟缺失。结果中的 bytes 包含病例封装，independent_payload_bytes 为同一输入的历史独立码流之和，不含病例封装。corrected 仅记录最终选择残差校正的序列。此次检查用于验证按病例处理缺失序列的能力，原论文 508 例联合编码统计沿用原有口径。
