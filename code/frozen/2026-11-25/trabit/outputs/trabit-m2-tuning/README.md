# TRABIT 固定流程超参数搜索

目标是官方测试集严格低于 2.000 bpv。基线是上一轮在 30 例官方测试集得到的 2.073509 bpv。码率以完整编码容器的位数除以原始体素数，权重及其掩码模板一次性计入的码率另列。

本轮使用已冻结的 64 通道 M2 Flat-Final、四级金字塔、训练掩码模板、因果邻域几何、粗层编码策略、各阶段原有 Rice 或 Laplace rANS 编码器及原 CDF。保留无定期重置的最低码率配置。编码、解码与码流结构沿用前一轮的代码。

## 搜索与确认

- 使用 60 例扫描续训，10 例验证选型，官方 30 例只用于最终复测。
- 编码参数搜索固定原权重，从 10 卷原始验证容器中读取各阶段的残差，搜索邻域混合数值、尺度乘数、k 上下限和现有码表允许的 Laplace rANS 尺度乘数。每阶段先筛选网格，再在所有原始阶段帧上计量入围参数的实际载荷，包含字节补齐。重新封装全部 10 卷计算真实字节数。
- 续训使用相同 AdamW、平滑 Rice 损失和余弦退火。短跑比较学习率、权重衰减、裁剪阈值、平滑系数和尺度采样比例，选出两组做进一步续训。由固定验证切片的载荷估计提名权重，再通过完整验证容器字节数选最终组合。
- 初选之后，以选中权重的完整验证码流局部再搜一次编码数值，然后冻结配置。

## 10 卷完整验证

| 配置 | 码率（bpv） |
|---|---:|
| 上一轮基线 | 2.093683 |
| 原权重加编码参数搜索 | 2.089272 |
| 续训候选 1 加编码参数搜索 | 2.083195 |
| 续训候选 2 加编码参数搜索 | 2.082781 |
| **续训候选 2 加最终局部微调** | **2.082532** |

两轮编码搜索分别筛选 30,195 和 28,908 组分阶段参数，在完整阶段帧上实测 72 和 68 个候选。最终权重从上一轮模型以 0.0003 初始学习率续训 1,200 步，再以 0.0001 初始学习率续训 7,200 步。两段沿用权重衰减 0.01、梯度裁剪 0.3、损失平滑系数 0.5 和金字塔采样比例 0.60/0.23/0.11/0.06。

## 30 例官方测试

| 配置 | 码流总字节 | 码率（bpv） | 计入一次权重和模板（bpv） | 整卷无损 |
|---|---:|---:|---:|---:|
| 上一轮基线 | 50,098,628 | 2.073509 | 2.107563 | 30/30 |
| **固定流程调参后** | **49,810,675** | **2.061591** | **2.095639** | **30/30** |

相对基线减少 287,953 字节（0.575%），30/30 卷缩小。距严格低于 2.000 bpv 还需减少 1,488,116 字节。另抽查的 6 个部分解码请求都逐体素匹配。

## 复现

从项目根目录运行，模型和缓存沿用前一轮。Python 依赖沿用原 TRABIT 实验的 requirements.txt，训练使用 CUDA，容器编解码使用 CPU。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$tuning = 'outputs/trabit-m2-tuning'
$run = 'work/trabit-m2-tuning-repro'
$codec = 'work/trabit-m2-search/codec'
$cache = 'work/trabit-m2/cache'
$originalValidation = 'work/trabit-m2-search/rate-validation/expanded-rans'
python -B "$tuning/tune_weights.py" --codec-root $codec --cache $cache --run "$run/weights"
python -B "$tuning/tune_entropy.py" --codec-root $codec --cache $cache --streams $originalValidation --run "$run/entropy"
python -B "$tuning/evaluate_tuning.py" --codec-root $codec --cache $cache --run $run --output "$run/results" --phase validation
$winner = (Get-Content -Raw "$run/results/validation-results.json" | ConvertFrom-Json).selected
$winnerValidation = switch ($winner) {
    'baseline' { $originalValidation }
    'entropy-only' { "$run/entropy" }
    default { "$run/validation/$winner" }
}
python -B "$tuning/tune_entropy.py" --codec-root $codec --cache $cache --streams $winnerValidation --run "$run/joint-entropy" --profile "$run/results/selected-profile.json"
python -B "$tuning/evaluate_tuning.py" --codec-root $codec --cache $cache --run $run --output "$run/results" --phase refine
python -B "$tuning/evaluate_tuning.py" --codec-root $codec --cache $cache --run $run --output "$run/results" --phase test
```
