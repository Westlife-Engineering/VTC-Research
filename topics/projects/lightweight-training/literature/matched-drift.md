# 一张正常参考下，怎样估计这一对图共有的匹配偏差

2026-12-28 · [E001](../experiments/E001-routing-adaptation/PLAN.md) · 阅读 partial，仅核对下列片段。先查[跨课题索引](../../../../knowledge/research-reuse.md)与归档中的子空间、低秩工作。已有的硬件稀疏、低秩训练和注意力投影不能回答这个图像内估计问题。未做排他性查新。

## 从单点距离到估计共同方向

- **primary-paper**　[Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/pdf/2106.08265v2)，CVPR 2022，所读为 arXiv v2，第 4–5 页 §3.2–3.3，式 (6)–(7)。PatchCore 的检索对象是正常图像特征库，先用最近点的距离找高偏离位置，再参考匹配点附近的稀有程度调整图像分数。E001 的 wide 固定一张正常图，并使用两格峰值，不复现该论文的完整检测器。PDF SHA-256 `371ef2388859aa2a102442c37f55cc6f4a87350ae83036b3174ea0726c3ccddd`。
- **primary-paper**　[SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling](https://arxiv.org/pdf/2602.23013v3)，[作者注明 CVPR 2026 接收](https://arxiv.org/abs/2602.23013v3)，取 arXiv v3，第 4–5 页 §3.4 和式 (4)–(7)。以正常特征的主成分描述常见变化，考察测试特征的投影残差，再聚合高分区域。方差阈值会决定保留的秩。此处没有迁用检测分数或精度。
- **primary-paper**　[One Subspace Is Not Enough: LocalSubspaceAD for Training-Free Few-Shot Anomaly Detection](https://arxiv.org/pdf/2611.32424v1)，2026 预印本 v1，第 4–5 页 §3.4–3.5，式 (4)–(7)。先按训练特征聚类，为各簇分别拟合子空间，再检查测试特征受哪个成分解释。空间相邻与外观相近给出不同的分组依据。
- **primary-paper**　[SPARC: Subspace Position-Aware Robust Few-Shot Calibration for Distribution-Shifted Industrial Anomaly Detection](https://arxiv.org/pdf/2608.18585v1)，2026 预印本 v1，第 4–5 页 §3、§3.1–3.2。部署批次提供 2 至 8 张已核实正常的校准图像，用于估计每个空间位置的干扰子空间，抑制相应分量。PDF SHA-256 `fb4d25abdd86c107bcc194235ac8e3863c336808e22f5b592f5774d503bd6477`。

## 对 E001 的限制和可检验改动

**workspace-inference**　当前题只有一张可读的正常参考。检索后已有 1,024 个有方向的差向量。某个成像偏差若在多处反复出现，可以用另外三个象限的匹配差向量估计它，在当前象限检查有多少分量能够由此解释。先划开象限再拟合，防止目标直接拟合自身。正常参考无法独自刻画这两幅图之间的变化。把只有参考的信息、全图同一方向、邻域平均方向、通道错位作为反证。

[同主题的 G1](../experiments/E001-routing-adaptation/records/GEOMETRY.md) 已做局部和全图均值方向，N4 增加分散到多方向的变化与空间留出。风险包括同一大缺陷跨象限、全局视觉块在分割前已混合空间、纹理特有的错配，以及某些产品没有该方向的干扰。先看固定训练工件上的排序、定位、覆盖。若只产生全图相似的降幅，优先保留原方法。
