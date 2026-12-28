# 正常参考图的 16 个视觉token 应该展示什么

[E001](../experiments/E001-routing-adaptation/PLAN.md) · [双图注意力](query-reference-mass.md) · [训练与路由](training-and-routing.md)

2026-12-28，literature partial。下列记录是 primary-paper，实际核读范围仅含列明部分。代码与官方权重未复现。没有据此主张方法首次提出。

## 从异常分数到选择内容

- [WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation](https://ar5iv.labs.arxiv.org/html/2303.14814#S4.SS3)，CVPR 2023。[arXiv v1](https://arxiv.org/abs/2303.14814v1) 的 HTML 转写，§4.3 式 (4) 和随后多尺度记忆段。WinCLIP+ 从正常参考特征中检索余弦最近邻，把多个尺度的距离结合为异常分数。它提供如何比较的依据。本文使用 HTML 核验该公式，不标 PDF 页号。
- [AnoPrune: Training-Free Normality-Guided Token Pruning for Industrial Anomaly QA](https://arxiv.org/html/2612.05432v1#S3.SS4)，arXiv v1 预印本，2026，HTML §§3.1–3.2、§3.4 式 (3)–(6) 及 Uniform normal-reference pruning、Spatial cue。论文使用产品正常图离线特征库，按偏离图的空间相关性确定两图保留比例，正常图按均匀网格保留中心。另把疑点聚集位置以文字加入提示。E001 为一张固定参考，没有另建正常特征库，也不改变题干，均匀网格的直接选点只作迁移控制。
- [AnomalyPruning: Crop-Adaptive and Attention-Distilled Token Pruning for Industrial Anomaly Detection with Large Multimodal Models](https://arxiv.org/pdf/2612.40326v1#page=5)，arXiv v1 预印本，2026，PDF 第 5 页 §4.2、[第 6 页教师与学生输入段](https://arxiv.org/pdf/2612.40326v1#page=6)。以局部裁剪和原图相应区域的内部一致性判断冗余，分配局部预算。蒸馏时教师和学生均读未裁减的多模态输入。相同产品的不同工件可能有姿态和正常纹理差异，直接把正常参考当成同图另一裁剪仍有风险。

## 多图压缩的两种配额选择

- [Multi-Image Visual Token Pruning in Large Visual Language Models](https://arxiv.org/pdf/2608.26806v1#page=5)，arXiv v1，2026，版本性质按预印本记录，PDF 第 5 页 §3.3.3。用各图视觉token 的平均重要性调整不同图的保留比例。适合查某些输入图的作用本来就很不均衡的情况。
- [SIEVE: Preserving Cross-Image Evidence via Depth-Aware Token Compression](https://arxiv.org/pdf/2611.00351v1#page=4)，arXiv v1 预印本，2026，PDF 第 3–4 页 §3 的逐图配额和 Similarity merging，第 5 页 §§4.1–4.2。给各图保留份额，在解码层内选点，未保留向量合入同一张图中近似的代表。其主要预算按深度平均，不能和语言入口的固定总量直接等价。

## 对 E001 的可证伪推断

workspace-inference。开发区的主要疑点多数已经被待检图选中。E001 现有正常粗网格均值能给出产品上下文，却可能把本应出现的小结构平均掉。让正常图单独保留与待检疑点相对应的原始视觉token，有机会显露缺失或错位。还有两种相反预期。只放相似内容可能消除异常证据，按待检图决定正常图布局也可能泄露位置。

先以 16 个参考视觉token 为定额，同一张原图、同一待检视觉token 序列和投影、同一提示。比较均值、均匀中心、同坐标、相隔半幅、直接外观对应和排除中心的上下文对应。对同坐标分支，固定位置打乱内容，另固定位置换成覆盖相应区域的均值。若正确位置与错配值的读数接近，需收窄到位置分布或整体上下文的解释。若仅改是否报警，继续保留具体类型与象限首选的反证。真实耗时要计入双图编码和匹配。
