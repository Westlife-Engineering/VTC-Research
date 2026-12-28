# 同位置的上下文监督

2026-12-28 · [E001 K8](../experiments/E001-routing-adaptation/records/HIDDEN-DELTA.md) 的方法边界。两篇均为 partial，定位按下列 arXiv 版本 PDF 页序。另见[锚点聚合及早层读取](core-context.md)与[查询、键和视觉权重](query-reference-mass.md)。本页不比较论文分数。

- **primary-paper**　[EM-KD: Distilling Efficient Multimodal Large Language Model with Unbalanced Vision Tokens](https://arxiv.org/pdf/2511.21106v1#page=4)。[arXiv v1](https://arxiv.org/abs/2511.21106v1) 提交于 2025-11-26，作者注记 AAAI 2026 接收。PDF 第 3–4 页，Vision Token Matching、图 4。面对师生数量和空间对应的不确定性，先以各自语言头产生的视觉词表分数构建曼哈顿代价，用匈牙利算法获得对应，之后才做视觉语义和跨模态亲和监督。K8 共享同一套原始网格和冻结宿主，16 个有序坐标都在 64 个中，无须根据分数猜配对。
- **primary-paper**　[VCompactor: Learning Compact Vision Tokens for Frozen VLMs](https://arxiv.org/pdf/2612.09375v1#page=4)，[arXiv v1](https://arxiv.org/abs/2612.09375v1)，2026-12-06 预印本。PDF 第 4 页 §3.3 式 (4)–(5) 对同查询下的注意力内容和对数权重和进行层间监督。第 5 页 §3.3 另有在参考答案前缀下的全词表 KL。§3.4 区分 LLaVA 的训练专用 KV 头和文中 Qwen 混合架构的模块投影后输出。这里只取冻结宿主能提供中间监督这一动机。当前 Qwen2.5-VL-7B 运行图已按实装检查，不能直接套用论文中 Qwen 的混合层设定。
- **workspace-inference**　若只要求短序列接近长序列，长度、分块浮点差和额外内容的作用会混在一起。K8 用两个等长前向相减构造额外视觉token 参与上下文读取造成的变化，再要求短序列复现这部分变化。另测长序列屏蔽后与真实短序列的残差、空间均值和逐位置分量。模型可以成功拟合无用甚至有害的变化，仍以未改动开发图的真实回答及误报为判断依据。
