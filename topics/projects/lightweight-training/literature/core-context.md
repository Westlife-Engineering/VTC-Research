# K6　哪些上下文值得写回已选的视觉token

2026-12-28 · Tier 1 · partial。接续[文字对视觉信息的读取](token-access.md)。实验范围仍为冻结 Qwen2.5-VL-7B 与 Real-IAD 自定义开发题。直接先例覆盖了锚点查询与邻域合并，不能声称首次让保留的视觉token 看见其他内容。当前问题缩小为**核心位置、参数量和语言模型长度均固定时，训练一个只看光栅前驱的写入模块，能否保住定位，并胜过同量双向或反向写入**。

## 对照来源

下列均为 primary-paper，访问 2026-12-28。版本和页码按各自 PDF。未核验实现或迁移权重。

1. [Visual Anchors Are Strong Information Aggregators For Multimodal Large Language Model](https://arxiv.org/pdf/2405.17815v2#page=6)，arXiv v2，2024-11-04。PDF p.6 的 Information Aggregation Module 与式 (4)–(6)，另读 p.9 的 Anchor Direct-in 消融段。选出的锚点作查询，原始视觉序列提供键值。双向聚合包含残差、前馈和后续多模态投影。仅比较写入与关闭，无法区分增加可训练容量和聚合额外信息的贡献。因此保留双向读取、核心自读及逐点投影三种同参数反证。此处双向臂只读额外 48 个位置，不能当作论文复现。
2. [LLaVA-PruMerge: Adaptive Token Reduction for Efficient Large Multimodal Models](https://arxiv.org/pdf/2403.15388v6#page=5)，[作者版本记录](https://arxiv.org/abs/2403.15388v6)标示 ICCV 2025 接收，所读为 2026-01-31 的 arXiv v6。PDF pp.4–5 §3.3，式 (4) 及其后文。以保留位置为中心按视觉键相似性找近邻，并利用类别注意力加权。该聚合也从未保留位置恢复信息。K6 固定核心和锚点次序，额外特征可以供多个核心使用，关注方向约束的贡献。匹配位移后仍须检查只使用核心的反例。
3. [ResGraft: Two-Regime Residual-Write Attribution and Selective Grafting for Long-Video MLLMs](https://arxiv.org/pdf/2612.20615v1#page=4)，2026-12-13 arXiv v1 预印本，PDF pp.3–4 图 2 与 §3.3，式 (7) 起。按剪除位置与保留位置的层内特征余弦匹配，再按兼容程度限制写入。其部署机制在解码器中操作，针对长视频的时序和多层压缩。这里从视觉塔出口的信息做一次写回，不能直接套用该文的成本或对视频的效果。

## 对本轮设计的影响

- **workspace-inference**　因果语言模型的核心可以读到前面出现的视觉token。真实缩短后若损失恰来自这段上下文，冻结主干外重建一部分前驱信息可能有帮助。视觉塔本身在全图交互，限制这里的前驱不代表整个系统空间因果。若双向更好，优先保留双向结果，不把模型结构解释硬套到画面。
- 第一版只含前驱、核心自读和逐点投影。前驱训练完在部署时倒置，混入训练部署分布变化。纳入第一篇先例后，追加独立训练的后继和双向。五臂同起点、同数量可训练参数、同工件和问题。有效读取的键数与分布仍不同。只有前驱与后继都优于无额外输入，才支持额外位置有用的一般解释。只有前驱稳定领先，才追踪前驱特异性。
- **检查**　[上下文模块](../experiments/E001-routing-adaptation/records/CORE-CONTEXT.md)将 16 个核心与训练时的外围 48 个位置分开。保留原生 16、64 和关闭写入的对照，实际部署的语言模型只接收 16 个待检视觉token，参考仍为 16 个。另报完整视觉塔、选择与额外投影的实耗。单次训练主指标为可见件定位及双属性唯一，保留实际三问、两类误报和同菜单回答。
