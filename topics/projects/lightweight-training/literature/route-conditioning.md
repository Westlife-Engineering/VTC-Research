# 不同选点方式能否共享同一组适配权重

2026-12-28 · partial。[A3 训练与部署](../experiments/E001-routing-adaptation/records/MATCHED-SPECIALIZATION.md)给出固定路由专训和三路轮换两端。A4 在两端之间加入很小的条件分支。查过[跨课题索引](../../../../knowledge/research-reuse.md)和归档，以下是实验依据，不主张首次使用条件调制。

- **primary-paper**　[FiLM: Visual Reasoning with a General Conditioning Layer](https://cdn.aaai.org/ojs/11671/11671-13-15199-1-2-20201228.pdf#page=2)，AAAI 2018 会议版，PDF 第 2 页，印刷第 3943 页，§2.1 式 (1)–(2)。条件信息产生各通道缩放与平移参数，进而调制网络的中间特征。该算子可在没有归一化的地方定义。A4 用已知路由类别产生参数，待检图问题不参与。
- **primary-paper**　[Slimmable Neural Networks](https://arxiv.org/pdf/1812.08928v1#page=5)，ICLR 2019，arXiv v1，第 4–5 页 §3.3 与算法 1。多种网络宽度共享主体参数，分别提供归一化参数。训练时对同批输入累积各宽度的梯度再更新。A4 固定 MLP 宽度，保留 A3 的每件只走一路，额外曝光不同。不能迁用文中的准确率。
- **primary-paper**　[Reading More from the Kept Tokens: Receiver-Side Adaptation for Visual Token Compression](https://arxiv.org/pdf/2612.38367v1#page=4)，2026 预印本 v1，第 4–5 页 §4、式 (2)–(4)。对多种压缩视图共享语言模型增量，训练目标来自完整输入下的预测分布。更详细的迁移边界见 [I1 核查](../experiments/E001-routing-adaptation/records/CAIT-PROTOCOL-REVIEW.md)。I1 检查未参加训练的压缩方法，A4 优先检查同一步数内已见的三路能否共用一个视觉适配器。

**workspace-inference**　同一预算下，按异常程度选点、按内容多样性选点和局部均值生成的视觉token 分布不同。若共享适配时存在易校正的系统偏差，每条路由只需很少的通道参数。首先排除多加参数、仅全局偏移与标签随机分组。若只在正确路由名出现时提高，并且仅推理换名会损失，此证据才支持共享主体使用了选点信息。即便如此，机制可能来自报警基线变化，需和具体属性排序分开。
