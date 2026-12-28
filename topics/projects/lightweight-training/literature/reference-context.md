# 正常参考能否补充分块后丢掉的整图信息

2026-12-28 · [Z6 实验](../experiments/E001-routing-adaptation/records/CONTEXT-TRANSFER.md)的设计参照。文献状态 partial，核阅范围如下，访问日期均为 2026-12-28。[跨专题索引](../../../../knowledge/research-reuse.md)中的分块和稀疏执行工作提示需核算实际编码与选点成本。核查归档相关方向和下面的原文，不作优先权判断。

## 全局信息来自哪一张图

- primary-paper。[Jacquin de Margerie 等，Image Tiling for High-Resolution Reasoning: Balancing Local Detail with Global Context](https://arxiv.org/pdf/2512.11167v1#page=2)，2025 预印本 v1，PDF p.2 Methodology、p.3 Table 2。该复现比较独立编码各块和附加缩小整图，把不同视图的视觉token 拼接后投影。整图来自待检内容自身。Z6 保留分块后的待检输入，不向语言模型增加整图序列。正常支持的整图和四块是额外的视觉塔输入，需要记入成本。
- primary-paper。[Rolih 等，Divide and Conquer: High-Resolution Industrial Anomaly Detection via Memory Efficient Tiled Ensemble](https://arxiv.org/pdf/2403.04932v1#page=4)，CVPRW 2024 VAND，核阅 arXiv v1，PDF pp.3–4 §§3.1–3.3、图 2 和 3。按块位置独立训练异常模型，把各块的预测图与异常分数合成。这样在训练时已知每个块在图中所处的位置。Z6 共享视觉塔，块间关系只能靠拼接后的原网格和内容恢复。这些设计无法由同一压缩率直接比较。

## 与位置分解及去偏的区别

- primary-paper。[Yang 等，Denoising Vision Transformers](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11504.pdf#page=6)，ECCV 2024 论文集，PDF pp.6–7 图 4、§§4.1–4.2、式 5。作者显式将编码写为图像语义、与输入无关的位置项及两者交互的残差，在同图多视图间拟合。对同一参考做整图减分块时，残差一般不消失。把位置差直接转给另一张图可能带入正常纹理，真实缺陷就可能被部分抵消。
- primary-paper。[Pujol Vidal 等，Does Where Matter? Understanding Positional Debias in Vision Foundation Models](https://arxiv.org/pdf/2612.31437v1#page=5)，2026-12-18 预印本 v1，PDF p.5 §5、p.6 §6.1、p.8 §6.4。其 BFD 变体以 5,000 张 COCO 图估计各格平均值并相减。作者还用非线性读出检查残余位置，观察到去偏对分割与几何的影响依赖骨干和操作强度。这里没有直接检验 Qwen2.5-VL 的回答路径。参考差、块间错位、去均值和全图共用方向需要等角度比较，以免把方向作用和变动量混在一起。

## 预期反证

workspace-inference。若逐格转移改善图像相似度却未改变方位答题，空间表征靠近不足以恢复使用能力。若平均方向已能解释大半提升，优先检查整图可见性或特征分布变化。若逐格转移只把待检图拉向正常图，报警或类型读出可能受损，需要分别检查实际回答与去空选择。即使全通过，也应在独立产品或明显失配的参考上再测。已有[干预研究](coordinate-intervention.md)说明多个位置通道并存，不把整图减分块差当成纯坐标。
