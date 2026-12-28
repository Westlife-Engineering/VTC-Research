# 变化要能区分，另一属性要能保留

2026-12-28 · E001 J4。两篇为 partial，定位按 PDF 页序。相关前例另见[互补图与题面](question-controls.md)和[交换干预](swap-identification.md)。本页只说明设计关系，未核实两文的实现或重复其数值。

**primary-paper**　[Not Every Change Matters: Selective Visual Alignment in Multimodal Large Language Models](https://arxiv.org/pdf/2612.31919v1#page=2)，[arXiv v1](https://arxiv.org/abs/2612.31919v1) 2026-12-19 预印本。PDF 第 2 页 §2.1–2.3 式 (1)–(2)、第 3 页 §2.4 式 (3)。SVA 在一个原图、两张独立编辑图和两个问题之间要求回答有选择地变化。比较完整答案概率，保留菜单外概率，除参考模型调整的偏好及正确答案监督外，对该变项要求分差，对保持项约束 Jensen–Shannon 散度，使用平滑最大值聚合。J4 的两件真实可见图来自同一产品机位，但没有共同的编辑源，不能声称属性是唯一像素变化。以三问独立首符号的菜单目标为主，不复现完整 SVA。变化和保持的联合约束已有明确先例。

**primary-paper**　[Logit Standardization in Knowledge Distillation](https://arxiv.org/pdf/2403.01427v1#page=5)，[arXiv v1](https://arxiv.org/abs/2403.01427v1) 2024-03-03，作者注记 CVPR 2024 接收。PDF 第 5 页 §4.3、算法 1–2，分别对教师和学生的类别分数减均值、除以标准差和基础温度，再计算蒸馏分布。目标是移除师生之间的分数尺度约束。J4 不用教师，按同一真实图对的具体候选集合进行尺度控制，保留两张图之间的相对幅度。

**workspace-inference**　[J2b 的八个比较](../experiments/E001-routing-adaptation/records/MARGIN-SCALE.md)显示，换图双差均值变大可以与顺序和正确率分离。用同一题面、两件可见图的真实候选衡量变化，必须同时考察每个原始请求的首选，以及未变属性是否保留。若仅有分差增加，避免直接归因于模型理解了图像。
