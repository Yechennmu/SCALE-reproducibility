# MaskLink A6 基线对比

三套冻结测试集共 764 卷。按同一原始体素配对，完整码流的位数除以所有存储体素数。码流包括逐卷封装和必要的恢复信息。共享解码资源另计。

| 方法 | TRABIT 30 卷 | BraTS 500 卷 | IXI 配对 232 卷 | IXI 单序列补充 2 卷 | IXI 全部 234 卷 |
|---|---:|---:|---:|---:|---:|
| MaskLink A6 | 1.828173 | 1.418637 | 3.655796 | 4.828348 | 3.657996 |
| 无损 JPEG XL | 2.107625 | 1.668039 | 3.771888 | 4.657261 | 3.773550 |
| JPEG-LS | 2.265404 | 1.771373 | 4.207607 | 5.211357 | 4.209490 |
| 可逆 JPEG 2000 | 2.564564 | 1.945799 | 4.077386 | 5.019017 | 4.079152 |
| BCM-Net | 1.909621 | — | — | — | — |

IXI 的 JPEG-LS 和 JPEG 2000 全部复用已验收的码流。TRABIT 复用 JPEG 2000，JPEG-LS 重现历史切片负载后补齐卷级封装。BraTS 各复用 150 卷 JPEG-LS 切片负载和 JPEG 2000 完整文件，两种方法各补测 350 卷。JPEG-LS 复用负载重新封装后通过无损校验。BraTS 的 float32 卷沿用整数代理加可逆 XOR 恢复信息的口径，恢复信息计入字节数。

BCM-Net 的 TRABIT 30 卷均有本地无损记录，码流含 VTM 基础层和学习式残差。A6 在 30 卷上均较小，合计节省 1,967,895 字节（4.27%）。[BCM-Net 论文](https://doi.org/10.1109/TIP.2024.3378910)

BD-LVIC 和 TCT Level 4 在论文的 TRABIT 30 卷上分别报告 1.856 和 1.91 bpv。公开检索尚未找到可用于本测试集的完整复跑实现。[BD-LVIC 表 III](https://arxiv.org/pdf/2410.17814) · [TCT 表 V](https://arxiv.org/pdf/2608.13897)

MM-CLICK 公开源码，完整编解码依赖 3 个单独提供的资产，当前工作区缺少这些资产。其 1.0877 bits/标量来自 MSD Task01 的 266 例，与本地 BraTS 冻结集采用不同病例和数据表示。[论文](https://doi.org/10.3390/e28111232) · [资产清单](https://github.com/karedlasaddy743-blip/MM-CLICK/blob/main/ASSETS.md)

[逐卷对比](volumes.csv) · [汇总与复用来源](summary.json) · [外部方法核对](../matched-baseline-inventory.json)
