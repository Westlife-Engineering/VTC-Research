# NeurIPS 2026 主会公开评审核查

**查阅日 2026-12-01。** 官方手册规定录用稿开放评审、元评审及讨论。拒稿作者可在通知后两周内选择公开。官方日程给出 9 月 24 日 AoE 的作者通知日和 11 月 6 日 AoE 的定稿日。手册的公开条款未列具体上线日期。OpenReview 当届主页的公开配置包含录用、Reject 标签及拒稿、撤稿 venue ID，并将撤稿列表展示开关设为 false。[主会手册 · Public Posting of Reviews and Discussions](https://neurips.cc/Conferences/2026/MainTrackHandbook) · [官方日程](https://neurips.cc/Conferences/2026/Dates) · [OpenReview 主会配置入口](https://openreview.net/group?id=NeurIPS.cc/2026/Conference)

## 覆盖和证据

| 阶段 | 本次可复核结果 | 口径 |
| --- | --- | --- |
| OpenReview 匿名 API | `notes` 取已知录用和拒稿 forum、`groups` 取会议信息、`notes/search` 分别查录用／拒稿／撤稿，均返回 HTTP 429。普通 forum 页面进入浏览器验证。抽查两篇核心拒稿的 OpenReview PDF 均返回 HTTP 403。 | 直接获取受限，官方可读分母和决策文本记未知。 |
| 录用稿评审 | 按上层核心、图像剪枝、视频记忆、视频剪枝和紧邻方向挑 18 篇。公开转载对 18 篇都提供了可链接的评审文本，共 56 条普通评审、39 条作者回复、18 条元评审 note。 | 目的抽样。以官方展示目录核对录用层级。AcceptOdds 转载保留原始 OpenReview 链接，文本及分数均标 `secondary-relay`，台账不含其生成式摘要。转载未返回独立官方决定 note，部分元评审含终局建议。 |
| 拒稿索引 | Paper Copilot 的主轨论文及评分两个公开表均完整翻页，100 + 194 = 294 个第三方标记为 Reject 的条目。逐行用规范化题名、Reject 标签连接，两表排序不同。题名／摘要／关键词经粗筛得 19 条，粗筛后逐条检查。 | 294 是第三方目录分母。论坛链接来自评分表，另一个工具的 2026-11-29 CLI 示例声称 298，取数时间与规程不同。对下表两篇核心拒稿，普通评审文本、AC 元评审及最终决定原 note 尚未验证。 |
| 撤稿索引 | Paper Copilot 主轨撤稿筛选返回 0 条。 | 0 只描述该第三方筛选页。实际撤稿分母记未知。 |

[录用 note 台账](review-accepted-notes.jsonl) · [拒稿筛选响应哈希、URL 与候选](review-rejected-index.json) · [Paper Copilot 综览](https://papercopilot.com/venue-overview/neurips-2026-venue-overview/) · [CLI 示例](https://pypi.org/project/openreview-downloader/0.1.10/)

## 同届拒稿样本

19 条粗筛有 2 条核心、2 条邻近、15 条超出核心与邻近边界。狭义任务聚焦多模态视觉上下文中 token 的数量、有效参与、缓存或表示开销。邻近记录包括视频生成上下文缓存和 VLM 注意力头剪枝，单列以避免改变核心分母。

| Paper Copilot 论文表行 | 范围 | 题名与可验证观察 | 评审链 |
| --- | --- | --- | --- |
| 6 | 核心 | **Stateful Token Reduction for Long-Video Hybrid VLMs**。题名和第一作者 Jindong Jiang 与 arXiv:2603.00198v1 匹配。v1 PDF pp. 6–7，Tables 2–3，在 256 帧、单 A100 条件比较 Nemotron-Nano-V2 VL 12B 和 Qwen3-VL 8B，Table 3 报 LLM 段的 TTFT（含压缩器开销）。约 25% 保留时，Table 2 混合模型平均涨 1.30，而密集 Transformer 平均降 3.75，两臂底座不同。 | 评分页标 Reject 并显示 5/5/5。普通评审、作者回复、AC 元评审、最终决定 note 均未取得。[forum](https://openreview.net/forum?id=vQPxV27cby) · [论文 v1](https://arxiv.org/pdf/2603.00198v1#page=6) |
| 214 | 核心 | **Relevance Is Not Enough: Complementary Orthogonal Token Pruning for Efficient MLLMs Inference**。第三方题名、作者与评分目录交叉匹配。摘要中的 TaSo 先选与文本指令相关的 token，再从余下视觉 token 用正交化提取互补信息。 | 评分页标 Reject 并显示 1/3/5。原 PDF、普通评审、作者回复、AC 元评审、最终决定 note 均未取得。摘要主底座 LLaVA-1.5-13B 仅供筛选，无法归因为拒稿因素。[forum](https://openreview.net/forum?id=CdmqDRgCnV) |
| 5 | 邻近 | **WorldAttention** 针对交互式视频生成的分层 KV 和混合稀疏注意力。作者页也公开链接原投稿，独立印证 5/5/5 是评审分。 | 评分页标 Reject。原最终决定及元评审未取得。作者页的 Accept/Accept/Accept 描述三条评审评价。[forum](https://openreview.net/forum?id=wlyXfBDlzC) · [作者项目页](https://alibaba-damo-academy.github.io/WorldAttention/) |
| 275 | 邻近 | **Attention-Guided Structural Pruning for Cross-Modal Alignment Preservation in Vision-Language Models** 以视觉 token 的梯度激活度量注意力头，压缩单位是头。 | 评分页标 Reject 并显示 2/2/2/3，原始评审未取得。[forum](https://openreview.net/forum?id=c7B5UUpwol) |

其余 15 条按原索引号保留排除口径。37 是火情预测的联合编码，57 用生成缓存路由做 RL 探索，68 是通用 KV 数学建模，163 压缩 3DGS 渲染传输特征。48、81、93、100、131、176、183、184、196、263、273 落在文本、通用计算或非视觉任务。单次粗筛仍可能漏掉未体现关键词的论文。

Stateful 与 QViD 的可见评分同为 5/5/5，第三方目录对前者标 Reject，会议日程对后者标 Spotlight。该例只支持分数快照无法恢复录用及展示选择。Stateful 的论文展示机制分析、现代底座和硬件账均可在其预印本回查，无法从论文或评分快照得知 AC 的理由。其 v1 Table 1 基线行印为 2.26 秒，与 Tables 2–3 的 4.65 秒不同，Table 1 的倍数也更接近 4.65 秒基线，延迟对比据 Table 3 的明确口径引用。[Stateful v1 pp. 6–7](https://arxiv.org/pdf/2603.00198v1#page=6) · [QViD 评审转载](https://acceptodds.com/papers/neurips2026-152195)

## 同届录用稿的具体评审链

下表把普通评审、作者回复、AC 引文与官方结果分开。标注的作者新增结果属于回复中报告的测试。只有元评审文本明确提及讨论后变化时，才记录 AC 对异议的处理。

| 论文与结果 | AC 与评审提出的问题 | 作者回复与可见后续 |
| --- | --- | --- |
| **AdaCodec，Spotlight** | 初始 AC 请作者在同预算条件分离贡献。普通评审分别追问帧覆盖和表示贡献、原生 H.264、同底座、同训练及种子波动。 [初始 AC](https://openreview.net/forum?id=utdVAXHnlv&noteId=7vAPwljVhA) · [H.264／同底座评审](https://openreview.net/forum?id=utdVAXHnlv&noteId=jbqlO2ILtD) · [帧覆盖评审](https://openreview.net/forum?id=utdVAXHnlv&noteId=4qu5ymWs87) | 作者报告原生 H.264 流对照、把 AdaCodec 迁到 CoPE-VideoLM 宿主的 LLaVA-Video-7B 实验、2 和 16 FPS 同帧覆盖的对照，以及同训练低分辨率 Thumbnail P。两位评审明确提高评分，另一位维持分数；三条最终评语见下方引用及独立复核。该篇独立最终决定 note 与最终 AC 理由未读到。[原生 H.264 与同宿主回复](https://openreview.net/forum?id=utdVAXHnlv&noteId=KtLuN2a6Qr) · [同 FPS 回复](https://openreview.net/forum?id=utdVAXHnlv&noteId=zLBpUyMV5p) · [训练对照回复](https://openreview.net/forum?id=utdVAXHnlv&noteId=25zkWQ22vB) · [调分评审](https://openreview.net/forum?id=utdVAXHnlv&noteId=yijmCUyAYW) · [转载入口](https://acceptodds.com/papers/neurips2026-148821) |
| **Braco，Spotlight** | 可见元评审概述参数化问题及预算曲线。普通评审质疑理论框架的预测能力、基座代际和组件级新意，也追问种子波动。 [AC](https://openreview.net/forum?id=YySQ07LVAC&noteId=savzgTrYof) · [理论与种子评审](https://openreview.net/forum?id=YySQ07LVAC&noteId=KTUPClqSGb) · [宿主评审](https://openreview.net/forum?id=YySQ07LVAC&noteId=USKgzwHKeO) · [新意评审](https://openreview.net/forum?id=YySQ07LVAC&noteId=TN1YuW5pd9) | 作者用同宿主、同数据、同训练的 InternVL3.5-8B 单图块对照回答迁移问题，并给出三个匹配种子的结果。对应评审认可新底座对照，AC 最终判断未读到。 [新底座回复](https://openreview.net/forum?id=YySQ07LVAC&noteId=MeTJoXjJ8i) · [重复运行回复](https://openreview.net/forum?id=YySQ07LVAC&noteId=ZVkc4PLvuI) · [转载入口](https://acceptodds.com/papers/neurips2026-151663) |
| **QViD，Spotlight** | AC 在讨论前重点要求解释理论动机和近邻定位。普通评审问主要增益来自截断奇异子空间还是已有的相关性分数，也问现代底座和多图任务。 [初始 AC](https://openreview.net/forum?id=UqphiAp8hm&noteId=4tB94fbcnq) · [机制评审](https://openreview.net/forum?id=UqphiAp8hm&noteId=6dB2b5SKyT) · [任务覆盖评审](https://openreview.net/forum?id=UqphiAp8hm&noteId=HqBUCOtsiY) | 转载可见 3 条普通评审及初始元评审。作者回应与最终 AC 理由未读到。 [转载入口](https://acceptodds.com/papers/neurips2026-152195) |
| **SwiftVLM，Poster** | AC 起初认可跨层重要性诊断与 RefCOCO 增益，同时指出选层、合并、旁路同时变化，要求共享层位与校准，并追问动态布局、KV 与系统开销。 [初始 AC](https://openreview.net/forum?id=dxV7Vwadng&noteId=ntu63LlQ0V) | 作者报告在同层 3、11、15 和 192-token 预算下重跑 PDrop 与 FEATHER，另做 128-token 的保留 token 对照和 3DSRBench 检验。最终 AC 理由未读到。 [同层复跑](https://openreview.net/forum?id=dxV7Vwadng&noteId=Ja8ikiaPdK) · [旁路对照](https://openreview.net/forum?id=dxV7Vwadng&noteId=kyr9bFbNjb) · [转载入口](https://acceptodds.com/papers/neurips2026-150961) |
| **EchoPrune，Poster** | AC 认可任务、简洁度与验证范围，要求在同条件下区别“时间回声”的重构误差、余弦相似度和注意力打分，补位置编码及高采样密度退化解释。 [初始 AC](https://openreview.net/forum?id=LlfSFn1ZXN&noteId=pCjosPskdz) | 作者报告固定帧数和预算下的朴素注意力／相似度对照，以及 Charades 时间定位。最终 AC 理由未读到。 [打分对照](https://openreview.net/forum?id=LlfSFn1ZXN&noteId=mTnT4YNn7z) · [时间定位回复](https://openreview.net/forum?id=LlfSFn1ZXN&noteId=iNtIqsQ5yc) · [转载入口](https://acceptodds.com/papers/neurips2026-153388) |
| **FreshMem，Poster** | 同一个 AC note 包含初评和终评。初评要求预算匹配的频率／残差消融、FPS 敏感性、近邻区分和对生物类比的收窄。 | 作者补报预算匹配消融、FPS 稳健性与范数对照。AC 终评记录两位评审分别从 3 到 4、2 到 3，称机制归因和稳健性问题得到回应，原创性仍有保留，最终建议 borderline accept。此处可区分讨论阶段 AC 建议与官方 Poster 结果。[初评与终评同一 note](https://openreview.net/forum?id=KQx04YvcFT&noteId=WxQ1mBBmMv) · [作者回应](https://openreview.net/forum?id=KQx04YvcFT&noteId=FFjWzLUnOf) · [转载入口](https://acceptodds.com/papers/neurips2026-153565) |

这些录用案例共同表明，评审反复追问机制归因、近邻和成本公平性，也会认可由新增对照解决的具体异议。FreshMem 的可见终评表明原创性异议可以在录用结果中保留。同届拒稿暂只有题名、分数和第三方决定标签，拒稿因素频率、最终仍未解决的问题，以及这些批评对录用机会的影响都无法估计。

## 有原始 note 定位的外会拒稿参照

沿用上次研究曾直接核读的 ICLR 负样本，只作跨会风险参照。ICLR 2026 的 **Hierarchical Adaptive Eviction** 在 AC 终评中仍留下两个具体问题，双注意力计分与 MustDrop 重合，首层删除索引广播到后层会错配。对理论假设与开销的质疑另有作者回应。**DTR** 和 **AdaptInfer** 也保留元评审及正式决定的原链接。它们的评审证据来自各自投稿事件，禁止用于计算 NeurIPS 拒稿原因。[原研究逐项编码](../../iccv-2027-taste/data/wp3-coding.jsonl) · [Hierarchical Adaptive Eviction 终评](https://openreview.net/forum?id=ulOwQZdSbT&noteId=6VD37BAXIy) · [正式决定](https://openreview.net/forum?id=ulOwQZdSbT&noteId=3M9tSIw4rA)

## 复算

录用表每行含读取 URL、HTML SHA-256 和原始 note ID，下载到本地临时区并按官方展示 ID 以 `<id>.html` 命名。拒稿表头包含四份页面响应及一份撤稿页的完整请求 URL 与 SHA-256。用当前公开页面重取会刷新动态索引，复算时先核对分页、行数与题名集合。[解析脚本](../scripts/review_sources.py) · [拒稿请求记录](review-rejected-index.json)

```powershell
python -B scripts/review_sources.py mirror --seed-crosswalk data/seed-crosswalk.jsonl --catalog-candidates data/catalog-candidates.jsonl --cache $reviewCache --ids 148537 148821 149000 149028 150961 151159 151424 151663 151793 152195 153041 153388 153565 153958 154773 155578 155624 155919 --access-date 2026-12-01 --output "$reviewCache/review-accepted-notes.jsonl"
python -B scripts/review_sources.py negative-index --pages "$reviewCache/copilot-reject-0.json" "$reviewCache/copilot-reject-1.json" --rating-pages "$reviewCache/copilot-reject-rating-0.json" "$reviewCache/copilot-reject-rating-1.json" --withdrawal-page "$reviewCache/copilot-withdraw-0.json" --output "$reviewCache/review-rejected-index.json"
```
