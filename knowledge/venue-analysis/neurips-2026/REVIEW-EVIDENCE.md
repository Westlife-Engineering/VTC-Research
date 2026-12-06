# 同样被问“和已有方法有什么区别”，稿件后来怎样了？

**FreshMem 给出了这一轮最完整的评审链。** 这篇普通海报研究流式视频记忆。公开转载的同一条 AC 记录含初评和终评。初评追问频率与残差分配的作用、帧率稳健性和与近邻的区别。作者随后补报匹配预算的消融、帧率与范数对照。终评记载两位评审分别从 3 升至 4、从 2 升至 3，并保留对原创性的意见，建议 borderline accept。官方目录给出的最终展示为 Poster。它使我们能追踪**哪项具体疑问在讨论中得到回应**，也能看见录用后仍然存在的保留意见。[AC 原 note](https://openreview.net/forum?id=KQx04YvcFT&noteId=WxQ1mBBmMv) · [作者回应](https://openreview.net/forum?id=KQx04YvcFT&noteId=FFjWzLUnOf) · [本次实际读取的转载](https://acceptodds.com/papers/neurips2026-153565)

**AdaCodec 则展示如何把“公平性”变成可回答的问题。** 有评审指出等 token 时输入帧率不同；另一位追问与原生 H.264 和不同底座的比较。作者回复补充同帧率实验、原生编码流对手，以及迁到 CoPE-VideoLM 宿主的实验。官方目录为 Spotlight。可读的 AC 记录是初评，因此无法断言哪一张补表使论文获得 Spotlight。这组定位可以直接用来检查自己的对照：等 token 时，双方是否看过同样多帧、相同分辨率的原始信息？[评审原 note](https://openreview.net/forum?id=utdVAXHnlv&noteId=jbqlO2ILtD) · [作者答复](https://openreview.net/forum?id=utdVAXHnlv&noteId=KtLuN2a6Qr) · [实际读取的转载](https://acceptodds.com/papers/neurips2026-148821)

## 这批来源覆盖了什么

| 单位 | 可追溯数量 | 解释范围 |
| --- | ---: | --- |
| 目的选入的录用论文 | 18 篇 | 包含核心和邻近案例；以大会目录核对展示层级。 |
| 录用论文的可读转载记录 | 56 条普通评审、39 条作者回复、18 条元评审 | 每条保留 OpenReview note ID。文本与评分属于 secondary-relay；收录的是带原 note 的内容。区分讨论前反馈与包含最终建议的 AC 记录。 |
| 第三方公开拒稿列表 | 294 条，关键词召回 19 条，其中 2 篇核心、2 篇邻近 | 拒稿公开有作者选择偏差。此次访问官方 API 遇到 429，两篇核心稿都缺可核的 AC 终评和正式决定原 note。 |
| 第三方撤稿筛选 | 0 条 | 官方撤稿总量未知。 |

两篇核心候选分别是 *Stateful Token Reduction for Long-Video Hybrid VLMs* 和 *Relevance Is Not Enough*。同一第三方列表标为 Reject，可见评分分别为 5/5/5 与 1/3/5。前者的预印本已经报告现代宿主、对照实验和实际 TTFT。看到稿件有这些元素，依然无法从其正文或分数反推 AC 的否决理由。因此本报告没有给 NeurIPS 的“首要拒稿原因”排榜。[Stateful 投稿入口](https://openreview.net/forum?id=vQPxV27cby) · [Relevance Is Not Enough 投稿入口](https://openreview.net/forum?id=CdmqDRgCnV) · [两表连接、原始来源与覆盖](data/review-audit.md)

对未来稿件，最有用的评审准备是提前写清“什么结果会让我放弃当前解释”。例如，同时画同帧率和同 token 两组曲线；对频域–空间混合方法，固定物理槽后替换粗格或补槽位置。这样的设计能直接回答上述两篇录用稿遇到过的问题。它对录用概率的效应尚无估计。[带定位的更多同届评审链与 ICLR 拒稿对照](data/review-audit.md)
