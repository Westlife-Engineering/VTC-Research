# NeurIPS 2026 的视觉 token 压缩论文，靠什么说服读者？

**对 VTC 选题，最值得借鉴的是让读者看见：同一预算下，换掉你声称起作用的那一步，结果会怎样。** 这是本研究从案例中提炼的写作与实验建议。普通海报里也有这样的对照；当届数据不足以把它当成预测 Spotlight 的规则。

## 三篇 Spotlight，三种验证方法

| 当届主会论文 | 作者让哪两种解释竞争 | 最具区分力的一项证据 |
| --- | --- | --- |
| Braco · 极端压缩 | 改善来自更好的变换基、可读坐标，还是额外保留的空间细节？ | 固定 9 个槽，纯变换、混合、纯空间三组的归一化均分分别为 89.8、93.2、92.0。另在固定 16 槽下替换基与坐标组织。[Fig. 5，PDF p.9](https://arxiv.org/pdf/2609.35232v2#page=9) |
| QViD · 按问题剪枝 | 只要打分看过问题就够了，还是必须提取主导的交互方向？ | 固定同一交互矩阵、同一宿主和 64 个 token，只替换打分方式。列范数与 SVD 的五项归一化均值为 70.3% 和 91.1%。但同样保留 64 个 token 时，QViD 比 V2Drop 更慢，得分改善有代价。[Table 4a，p.9](https://arxiv.org/pdf/2610.33215v1#page=9) · [Table 9，p.17](https://arxiv.org/pdf/2610.33215v1#page=17) |
| AdaCodec · 视频预测编码 | 收益来自更密的时间覆盖，还是预测编码本身？ | 固定采样率与等 token 是两个不同的比较；固定 GOP 的消融再改变帧表示。五个基准上的计时中，首 token 从 9.26 s 到 1.62 s，另计 0.12 s 的编码构建，峰值显存却从 34.6 增至 36.5 GB。[§§4.3–4.7，pp.7–9](https://arxiv.org/pdf/2606.02569v1#page=8) |

三个案例共同揭示了一个可操作的问题：对手能否用同样多的视觉证据、同样多的物理槽、同样的训练或运行成本，重现你报告的优势？这几个条件经常无法同时匹配。论文应给出对应的比较，并说明哪项结论随口径改变。数字均为论文所报（primary-paper）；上述选题判断为 workspace-inference。

## 六个最初的问题，现在能回答到哪里

| 原假说 | 本轮裁决 | 证据和边界 |
| --- | --- | --- |
| H1 · NeurIPS 特别偏爱兼有方法与诊断的论文 | **对 CVPR 有描述性差异，对另两场 ML 会不成立。** | 旧库相同算子口径的 mixed 比例为 NeurIPS 17/53，ICLR 14/39，ICML 11/33，CVPR 6/71。分母是已录用的研究库切片；没有对应投稿基线。[跨会统计](STATS-REPORT.md) |
| H2 · 高展示压缩论文必须给出新定理或理论保证 | **必要条件被反例推翻。** | Braco 对特定残差给出了能量上界。QViD 和 AdaCodec 的主要证据是可检查的干预、观测和对照，核读版本中未找到相应的新形式证明。普通海报中 PACE、TACT-KV 有条件化的命题或定理。公式、局部误差界、下游正确性保证是不同主张。[分层核读表](data/stratified-readings.jsonl) |
| H3 · 能区分竞争解释的对照更容易进高展示 | **两层都有，层级优势证据不足。** | 三篇 Spotlight 均找到这种对照，十篇分层抽取的 Poster 中八篇也找到了。剩下两篇记为证据未确立。海报从有本地 PDF 的有限样本框分层取样，各层抽取比例不同。[抽样框](data/stratified-frame.json) · [逐篇判断](data/stratified-readings.jsonl) |
| H4 · 真实推理计时已经成为所有 VTC 稿的门槛 | **普适门槛有反例；测速边界对效率主张很重要。** | 核读的三篇 Spotlight 和十篇 Poster 中的九篇有硬件时间。OneVision-Encoder 以固定预算的表示质量和运动信号干预为主，所读全文未见压缩推理路径计时。2025 已有分开报告 prefill、decode、缓存的论文。两届尚无可支持“门槛逐年提高”的同口径全文比例。[当届逐篇记录](data/stratified-readings.jsonl) · [上一届原文对照](data/history-2025.md) |
| H5 · 增量或缺强基线是 VTC 拒稿首因 | **拒稿首因无法识别。** | FreshMem 的终评写明，匹配预算的消融回应了归因疑问，两位评审加分，AC 仍保留原创性疑问并建议录用。第三方公开拒稿列表中找到 2 篇核心候选，两篇的最终 AC 和正式决定原 note 均未取得，故无从估计拒稿原因频次。[评审与决定](REVIEW-EVIDENCE.md) |
| H6 · 2026 新增的贡献类型解释了展示分层 | **制度明确，层级效应未能估计。** | 官方目录没有申报类型列。在 18 篇录用样本的 AC 记录中，只有 FreshMem 的 AC 明确转述作者申报 General（第三方转载）；其余 17 篇未提取到显式申报。五类之间缺少可用分母。[当届审稿指南](https://neurips.cc/Conferences/2026/ReviewerGuidelines) · [FreshMem 的 AC 记录](https://openreview.net/forum?id=KQx04YvcFT&noteId=WxQ1mBBmMv) |

## 如何用于自己的选题

**先看方向 5 的预算反转。** 同一篇 RESTORE 论文、同一个 LLaVA-1.5-7B 宿主，给 VisPruner 加同一套修正，64 token 时 OCRBench 从 287 降到 273，128 token 时从 290 升到 294。这个反转比“再提高几个点”提供了更窄的起点。先复现，再交叉内容回填与位置处理，逐题记录修好了哪些、又弄错了哪些。[原文 Table 11，p.13](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26b/cho26b.pdf#page=13)

**正在做的频域–空间课题，直接把 Braco 放在第一行。** 它已经做过固定预算的频域与空间混合。可以区分的新问题是：换一种粗格后，哪些位置值得补细槽会不会随之改变？交换两种粗格选出的补槽位置，能检验收益究竟来自普遍较好的选点，还是特定粗格与局部证据的互补。[I1 当前定义](../../../topics/archive/freq-spatial-hybrid-vtc/IDEAS.md) · [六方向评分及前三项的具体对照](NEURIPS-2026-TASTE-RUBRIC.md)

**读者路径。** 想判断结论可靠程度，先看[统计分母](STATS-REPORT.md)、[高展示与普通海报原文](HIGH-TIERS-VS-POSTERS.md)和[评审证据](REVIEW-EVIDENCE.md)。想复用流程，见[执行单](GPT-HANDOFF.md)、[数据与复算](data/README.md)及[独立审查记录](AUDIT.md)。
