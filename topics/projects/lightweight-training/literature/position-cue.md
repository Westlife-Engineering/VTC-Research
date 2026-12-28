# 在模型用到的空间方向上写入提示

2026-12-28，Tier 1，文献 partial。以下均为 primary-paper，只读所列部分，2026-12-28 访问。承接[位置干预](coordinate-intervention.md)、[视觉token 读取范围](token-access.md)及[跨专题索引](../../../../knowledge/research-reuse.md)，用于解释 [K4](../experiments/E001-routing-adaptation/configs/k4-smoke.json) 与 [Z8](../experiments/E001-routing-adaptation/configs/z8.json) 的对照。仅评价协议的差异，不判断首创性。

- [Sivakumar 等，SteerVLM: Robust Model Control through Lightweight Activation Steering for Vision Language Models](https://aclanthology.org/2025.findings-emnlp.1285.pdf#page=3)，Findings of EMNLP 2025 论文集，PDF pp.3–4，印刷 23642–23643，§§3.1–3.3。用目标提示和对照提示的激活形成逐层增量，通过共享模块和门控施加。对当前实验，提示方向、实际施加强度与训练是否学会利用方向是三个不同问题。W2 的原图、错配与不启用对照承接这种区分。Z8 只动语言模型前的待检输入。
- [Gavrikov 等，Steering What VLMs Should See Beyond the Limits of Prompting](https://arxiv.org/pdf/2611.39630v1#page=7)，2026-11-29 预印本 v1，PDF pp.7–8 §5。学习额外的向量，加入视觉塔双向交互后，经投影再放到语言模型所见图像序列两侧。其操作兼有视觉塔信息重写和语言模型软提示。Z8 的原图位置、文字、前后缀长度及视觉塔过程均固定，在已选视觉token 内改变方向。两类方案没有直接可比的预算或任务读数。
- [Liu 等，Grounding Isn’t Knowing: Do VLMs Need Object Localization for Spatial Reasoning?](https://arxiv.org/pdf/2608.23074v1#page=5)，2026-08-24 预印本 v1，PDF pp.4–5 图 3、图 4、Attention Knockout。作者基于物体区域，每四层一组屏蔽图像后续位置对有关视觉token 的直接读取，报告 Qwen2.5-VL-7B 的定位在第 16–23 层较敏感。其任务是筛过的 What’s UP 对象空间关系。K4 的后缀可见范围全程不变，只改变图内传播可读集合。某处能线性解码出坐标不足以确定层间信息传递路径。

**workspace-inference。** Z8 不把外部头的四类分数直接加到输出字母上。将去均值、定长的四维提示拆为横纵两轴，丢掉对角对比，检查模型会否利用已有的空间方向。独立头已用训练区方位监督，须同时报告独立头、写入两轴的预测和语言模型的严格回答。若增益仅来自追随错误提示也同样增强的固定倾向，下一步应量化对图像证据的依赖与代价。
