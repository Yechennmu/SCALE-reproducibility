# TRABIT 超参数搜索与随机单层解码

沿用原实验的 60/10/30 例划分。网络和码流参数只在训练集、验证集上筛选。编码使用单模态 M2 Flat-Final 和原始 16 位体素。索引码流绑定权重的 SHA-256，按层保存偏移量，保留码流头和分帧校验。

## 搜索范围

- 在 GPU 上比较 16、24、32、48、64 隐藏通道，原 32 通道权重的三档续训学习率、两种损失平滑程度，以及入选网络的 8,000 步续训。主要指标由完整验证帧的混合和独立 Rice 载荷加权得到，选取比例为 3∶1。
- 比较 2–6 级金字塔和五种粗层策略。按层级和 A/B 阶段分别搜索 Rice 的邻域混合权重、尺度系数、k 上下限和 16 组因果邻域几何。候选尺度统计包括邻居成对绝对差、极差和对均值的平均绝对偏差。混合帧与重置帧使用各自的参数表。
- 对细化残差比较 Rice、Laplace rANS 和广义高斯 rANS。rANS 先按估算位数筛选尺度乘数，再比较真实载荷字节数。编码器支持在逐层 JPEG-LS 帧更小时直接采用该帧。
- 比较 51 组掩码设置。整卷掩码使用位打包压缩的训练模板时，模板与权重一起计入一次，编码器对每卷做逐体素相等检查。掩码不同的卷使用流内掩码回退。
- 比较每 1、2、4、8、16、32、64、128 层重置一次，以及整卷不做定期重置。按 10 例完整验证码流字节数选配置，另保留每层独立的最低码率配置。延迟和线程不参与选参。

## 验证集选型

| 细化配置 | 不定期重置（bpv） | 每层独立（bpv） |
|---|---:|---:|
| 原邻域，Rice | 2.095904 | 2.103851 |
| 分阶段扩展邻域，Rice | 2.096177 | 2.101500 |
| 分阶段扩展邻域，Rice + Laplace rANS | **2.093683** | **2.098844** |

三组均使用同一套 64 通道权重、4 级金字塔、共享掩码模板和粗层压缩候选。按配置比较的码率包含容器、索引和分帧，权重及掩码模板的单次摊销另列在 JSON。实际验证码流的排序与抽样阶段字节数可能不同。

| 因素 | 验证证据 |
|---|---|
| 掩码 | 原逐卷 RLE 在 10 例合计 786,110 字节。最佳流内回退为每卷位打包 + Zstandard 19，共 132,660 字节，含帧和索引增量。训练掩码模板仅需 13,214 字节，每例编码前核对其适用性。 |
| 粗层 | 70 张验证切片的四级粗层帧由 JPEG-LS 的 14,164 字节降至逐层取最小的 9,107 字节，粗层部分减少 35.70%。 |
| 网络 | 64 通道比上一轮 32 通道权重在同一固定验证帧上的加权 Rice 载荷低约 0.22%。权重体积随宽度增加。 |
| 细化熵编码 | 扩展邻域 + 混合 rANS 比原邻域 Rice 的最低完整验证码率少 0.002221 bpv。扩展邻域单独使用 Rice 时最低完整验证码率略高。 |
| 前层依赖 | 同一入选编解码器从不定期重置切到每层独立，验证码率增加 0.005161 bpv。九档逐卷结果见 rate-validation.json。 |

## 30 例官方测试

| 配置 | 码流字节 | 码率（bpv） | 计入一次权重和模板（bpv） | 整卷无损 |
|---|---:|---:|---:|---:|
| 最低码率，无定期重置 | 50,098,628 | **2.073509** | **2.107563** | 30/30 |
| 每层独立 | 50,223,577 | **2.078680** | **2.112734** | 30/30 |
| 上一轮 TRABIT M2 Flat-Final | 53,433,203 | 2.211522 | 2.220543 | 30/30 |
| JPEG-LS | 54,713,579 | 2.264515 | 2.264515 | 30/30 |

最低码率版较上一轮少 6.24%，较 JPEG-LS 少 8.43%。每层独立增加 0.005171 bpv。30 例都通过模板逐体素匹配，均未采用独立 JPEG-LS 切片回退。权重和训练模板的单次打包大小为 822,789 字节。

随机取层抽查中，每层独立配置的 90 个查询都与原始切片逐体素一致，每次只解码目标层。最低码率配置的 6 个抽查查询也都一致，查询时按需恢复前置层。

## 计时口径

单层检查以模型和文件句柄已打开为起点，每次重新解码该目标层需要的图像。读取字节数是无缓冲文件 API 返回的载荷字节数，公共头部、索引和已载入的模型模板单独计费。独立层在每例官方测试扫描中分层抽样三次。无定期重置配置抽查 6 例，每例取一张前景切片。官方测试同时逐卷逐体素对比。

## 复现

在项目根目录中运行。依赖见原实验目录中的 requirements.txt。将本目录的 codec-source.zip 解压到命令中的 codec 目录。数据缓存由原实验的 prepare_trabit.py 创建。先准备 train 分区，选参结束后再准备 test 分区。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$codec = 'work/trabit-m2-search/codec'
$cache = 'work/trabit-m2/cache'
$scripts = 'outputs/trabit-m2-search'
$run = 'work/trabit-m2-search-repro'
$result = "$run/results"
python -B "$scripts/search_weights.py" --codec-root $codec --cache $cache --run "$run/weights"
python -B "$scripts/search_masks.py" --codec-root $codec --cache $cache --output $result
python -B "$scripts/benchmark_slices.py" --codec-root $codec --cache $cache --run $run --output "$run/mask-search.json" --phase mask
python -B "$scripts/search_profiles.py" --codec-root $codec --cache $cache --weights "$run/weights" --mask-search "$run/mask-search.json" --output "$run/profile-screen"
python -B "$scripts/search_rate_geometry.py" --codec-root $codec --cache $cache --weights "$run/weights" --output "$result/geometry-search.json"
python -B "$scripts/search_residual.py" --codec-root $codec --cache $cache --weights "$run/weights" --geometry "$result/geometry-search.json" --output "$result/residual-search.json"
python -B "$scripts/run_rate_study.py" --codec-root $codec --cache $cache --weights "$run/weights" --run $run --output $result --phase validation
python -B "$scripts/run_rate_study.py" --codec-root $codec --cache $cache --weights "$run/weights" --run $run --output $result --phase test
```

slice_codec.py 提供 encode、IndexedReader.read_slice 和 IndexedReader.read_volume。read_slice 的层索引从 0 开始，会返回重建的 int16 切片、实际读取字节数和已解码层数。间隔 0 表示从卷首建立依赖，其余值表示固定重置间隔。

可直接从 `selected-profiles.json` 读取 `lowest_rate` 或 `independent`。把对应配置传给 `slice_codec.encode`，并以 `(profile["interval"],)` 指定要生成的一个码流。文件解码时使用 `IndexedReader(open_file, checkpoint_path)`。权重文件内含从训练扫描生成的掩码模板。
