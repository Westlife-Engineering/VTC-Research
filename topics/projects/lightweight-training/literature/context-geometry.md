# 邻域预测与正常参考的一致取景

2026-12-28 · 为 [E001](../experiments/E001-routing-adaptation/PLAN.md) 的 B6、Z1、Z2 记录相关机制和反例。两篇均为 partial，核对下列原文段落和表格。论文方法未在本工作区复现，相关代码 unchecked、资源 unchecked、执行 not-run、最近尝试 n/a。本文不能用于声称首创。

## 中心的正常外观能否从周围预测

**primary-paper**　Bae、Lee、Kim，[PNI: Industrial Anomaly Detection using Position and Neighborhood Information](https://openaccess.thecvf.com/content/ICCV2023/papers/Bae_PNI__Industrial_Anomaly_Detection_using_Position_and_Neighborhood_Information_ICCV_2023_paper.pdf)，ICCV 2023。细节按 [arXiv:2211.12634v3](https://arxiv.org/pdf/2211.12634v3#page=4)，2023-03-30，PDF 页 4 §3.2 式 (7) 及随后两段核对。该文把中心以外的邻域特征拼起来，训练 MLP 预测离中心特征最近的正常分布代表的索引，使用单一类别交叉熵。位置条件另行建模。PDF SHA-256 为 `8101a984d484e270da9585e4663a2e7c85a608d22e7710b698631ed2e7fc2ad5`。

**workspace-inference**　这为[邻域估计正常外观](../experiments/E001-routing-adaptation/records/CONTEXT-TYPE.md)提供了明确前例。B6 按当题唯一参考的邻域匹配预测中心，向冻结宿主写入残差，效果用工件的实际回答和同题换图衡量。若邻域顺序颠倒、中心相似度或本图邻域均值也可产生类似收益，只能保留“中心与常见外观的差异有信息”的弱解释。视觉塔在匹配前已混合上下文，单从匹配输入剔除中心并不能排除中心泄漏。

## 正常与待检的取景能否单独改变匹配

**primary-paper**　Liang、Zhang，[LoupeAD: Training-Free Matched-Window Retrieval for Few-Shot Industrial Anomaly Detection](https://arxiv.org/pdf/2612.35470v1#page=3)，arXiv:2612.35470v1，预印本，2026-12-21。PDF 页 3–4 §§3.2、4.1–4.2 及图 3。对待检图和正常图取四个角窗，每边为原图的 4/7，相邻窗重合 1/7。调整每窗的输入分辨率，分别编码后做最近邻检索。步长 16 的编码器每窗 512²，步长 14 的 DINOv2 每窗 448²。正常图另有旋转增强。PDF SHA-256 为 `86a46ac2df3ac36310277b4e49cd65dd5efbb40c99c48a0c851c1e3bfa963a04`。

[PDF 页 18 表 S11](https://arxiv.org/pdf/2612.35470v1#page=18) 报告冻结 DINOv2-S/14、四张参考、单分支、同等库容量的像素 AP（%）。原文容量写作 `8,192K tokens`，本记录不自行解释其倍数。取景交互等于“两种一致取景的和”减“两种混合取景的和”。

| 数据 | 待检整图、参考整图 | 整图、裁窗 | 裁窗、整图 | 裁窗、裁窗 | 交互与原表区间 |
|---|---:|---:|---:|---:|---:|
| VisA | 41.78 | 36.28 | 39.84 | 47.10 | +12.76 [8.24,18.11] |
| MVTec AD | 49.21 | 47.52 | 50.41 | 53.27 | +4.56 [2.41,7.31] |

[PDF 页 5 表 2、§5.3](https://arxiv.org/pdf/2612.35470v1#page=5) 单独比较 DINOv3-B/16 四张参考的开销。整图 896² 与四窗的待检编码量为 901.0、860.1 GFLOP，VisA 像素 AP 为 59.77、62.55，MVTec AD 为 72.32、72.40。共享 A6000 的 120 个 Core-6 查询上，评分与生成像素图平均 159.9、200.2 ms。计算量接近仍可能因窗口调度、匹配等环节改变时间。两表的编码器、分支与输入不同，不能互作分母。此处没有 Qwen 回答质量和首词时间。

## 转成可证伪的实验

**workspace-inference**　把增强细节和限制上下文分开。[Z1](../experiments/E001-routing-adaptation/records/RESOLUTION.md) 固定 672 的输入网格，独立改变两侧是否经过 448 的瓶颈。[Z2](../experiments/E001-routing-adaptation/records/TILE-VIEWS.md) 固定一次缩放后的 448 全部像素，独立切为 4 个 224 块，不放大、不重叠、不增补像素，拼回统一语言端坐标。后者同塔内部全注意力范围和视觉位置同时改变，切界恰好与答案象限相同。比较两侧一致或混合时各自的改变，不能把裁窗的好处直接视为提高图像分辨率的证据。两种实验均测固定均值池化与可改选点的 wide，另报缓存开销。若两图同时切开会增加视觉塔调用次数，候选方案需要重新测时。
