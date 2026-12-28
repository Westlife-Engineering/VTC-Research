# 不同网络在等步数下学到了同样多吗

2026-12-28 · Tier 1 · literature partial。用于 [A6](../experiments/E001-routing-adaptation/records/FIT-CURVES.md) 的训练诊断，接续[压缩与适配](training-and-routing.md)和[研究复用索引](../../../../knowledge/research-reuse.md)。仅核对所列页和元数据。以下方法没有在本工作区复现。检索目的是确定宽度迁移的解释边界。

## 能支持哪些问题

- **primary-paper**　Yang 等，[Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://papers.neurips.cc/paper_files/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Paper.pdf#page=5)。[NeurIPS 2021 正式版](https://proceedings.neurips.cc/paper/2021/hash/8df7c2e3c3c3be098ef7b382bd2c37ba-Abstract.html)。依据 PDF 第 5 页表 3 与 §4 开头。表中的基础 µP 按输入、输出、隐层区分学习率与初始化。其 Adam 输出权重与隐层权重都出现按输入宽度缩放的因子，偏置和输入权重另列。Transformer 的注意力归一化还有附加条件。只改变瓶颈宽度而维持相同实现，不能援引 µP 的迁移结论。目录页标题省略了 PDF 的 Tensor Programs V 前缀。
- **primary-paper**　Hayou、Ghosh、Yu，[LoRA+: Efficient Low Rank Adaptation of Large Models](https://proceedings.mlr.press/v235/hayou24a.html)，ICML 2024。正文核对的是 [arXiv v2 PDF 第 4 页命题 1](https://arxiv.org/pdf/2402.12354v2#page=4) 和[第 9 页 §5.3](https://arxiv.org/pdf/2402.12354v2#page=9)。命题依赖其线性低秩设置与梯度下降假设。作者在不同任务与模型间讨论了不同的矩阵学习率比。统一更新步数仍可能让两层投影的实际变化量不平衡。这里没有证据支持直接复用其建议倍率。
- **primary-paper**　Chen、Villar、Hayou，[Learning Rate Scaling across LoRA Ranks and Transfer to Full Finetuning](https://proceedings.mlr.press/v306/chen26ei.html)，ICML 2026，PMLR 306。正文按 [arXiv v1 PDF 第 3 页定义 3.2](https://arxiv.org/pdf/2602.06204v1#page=3)、[第 4 页 §4.1、推论 4.4 与第 5 页表 1](https://arxiv.org/pdf/2602.06204v1#page=4)核对。固定宿主宽度且随机初始化 A、B 为零时，文中乘子 α 为 1 和 1/r 两种设定分别得到随秩的负二分之一次方缩放和对秩不变的规则。理论条件与本地残差网络有差别。出版信息和正文版本分别记录，未逐页比对正式稿。

## 对实验的约束

**workspace-inference**　E001 [Adapter](../experiments/E001-routing-adaptation/lt/host.py) 的 down 接 3,584 维视觉特征，输出经 GELU 或单层 Transformer 后由零初始的 up 写回。第一步时来自任务的梯度可到达 up，却被零矩阵挡在 down 和中间网络之外。随后更新量受宽度、激活、归一化以及输入相关性共同影响。它和 LoRA 有相似的起始梯度路径，激活、偏置、token 间注意力和极限都不同。

1. 各网络比较固定训练件数和更新步数，同时用互斥工件选步、复查。不能用各自最低训练 CE 选模型。
2. 在同一批 192 件、相同视觉token 上，复现各段权重对输入的实际改写。区分共同偏移、图间和图内成分。若大网络改写很大但独立 CE 不改善，优先检验学习率与步数的替代关系。
3. 若确需改变学习率，给各网络同等搜索机会。单独记录全部训练与选步成本。比较是否仍保持同一部署路由的胜负，避免将训练超参数的效应直接归为压缩机制。
