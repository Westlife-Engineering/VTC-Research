# 视觉 token 压缩投稿中，评审要求补什么模型？

核查日为 2026-12-03。纳入 ICLR 2025/2026 和 NeurIPS 2024/2025/2026 主会中有可读 OpenReview 评审文本的图像、视频视觉 token 压缩投稿。HAS 属于帧采样邻例。B 类指需要训练、轻适配或改造视觉表示的方案。

## 录用稿补查：作者补了什么，谁明确认可？

**2026-12-03 严格口径。** 补查 14 个已录用论坛，ICLR 4 个、NeurIPS 10 个；优先选需要训练、适配或改造表示的方法。此次从官方网页及官方响应的历史快照中读到的完整「补实验 → 评审明确认可」链为 0 条，「补实验 → AC 明确认可」链也为 0 条。这里的零是核实条数，实际认可的比例未知。下表的空格表示本次没有取得能填入该格的原始文字。

填表分别核对三种文字：作者答辩需说明已完成的实验和设置；评审跟帖或终评需明确联系该实验与其判断；AC 的 meta-review 或决定理由需明确提到该项补证。仅有接受决定、提分、最终论文新增表格，或 AC 笼统评价答辩充分，均无法建立具体归因。

| 已录用论文及原论坛 | 类型 | 作者补做的实验（原文） | 评审明确认可（原文） | AC 明确认可（原文） | 本次查到的官方页面存档 |
|---|---|---|---|---|---|
| ICLR 2025 · [LLaVA-Mini](https://openreview.net/forum?id=UQJ7CDW8nb) | B | | | | [论坛 HTML 快照](https://web.archive.org/web/20260312144137/https://openreview.net/forum?id=UQJ7CDW8nb) |
| ICLR 2025 · [M³](https://openreview.net/forum?id=ii17KMFtmI) | B | | | | [论坛 HTML 快照](https://web.archive.org/web/20260121070912/https://openreview.net/forum?id=ii17KMFtmI) |
| ICLR 2026 · [HiDrop](https://openreview.net/forum?id=2baJBgfr9S) | B | | | | [论坛 HTML 快照](https://web.archive.org/web/20260419152437/https://openreview.net/forum?id=2baJBgfr9S) |
| ICLR 2026 · [LearnPruner](https://openreview.net/forum?id=Dxb6gBJHby) | B | | | | 该论坛 URL 未检出可用快照 |
| NeurIPS 2024 · [LLaVolta](https://openreview.net/forum?id=5ujp72CiYB) | B | | | | [论坛 HTML 快照](https://web.archive.org/web/20260121010541/https://openreview.net/forum?id=5ujp72CiYB) |
| NeurIPS 2025 · [XComp](https://openreview.net/forum?id=bythzT0b81) | B | | | | [论坛 HTML 快照](https://web.archive.org/web/20260120162733/https://openreview.net/forum?id=bythzT0b81) |
| NeurIPS 2025 · [HoliTom](https://openreview.net/forum?id=6hvaQTKkpF) | A | | | | [论坛 HTML 快照](https://web.archive.org/web/20260607145100/https://openreview.net/forum?id=6hvaQTKkpF) |
| NeurIPS 2025 · [FastVID](https://openreview.net/forum?id=2xS4VtpApy) | A | | | | [论坛 HTML 快照](https://web.archive.org/web/20260527050053/https://openreview.net/forum?id=2xS4VtpApy) |
| NeurIPS 2026 · [Braco](https://openreview.net/forum?id=YySQ07LVAC) | B | | | | 该论坛 URL 未检出可用快照 |
| NeurIPS 2026 · [AdaCodec](https://openreview.net/forum?id=utdVAXHnlv) | B | | | | 该论坛 URL 未检出可用快照 |
| NeurIPS 2026 · [TPRL](https://openreview.net/forum?id=HGL8gQMjLg) | B | | | | 该论坛 URL 未检出可用快照 |
| NeurIPS 2026 · [PACE](https://openreview.net/forum?id=xAMYo8DX9G) | 联合训练宿主与压缩 | | | | 该论坛 URL 未检出可用快照 |
| NeurIPS 2026 · [QViD](https://openreview.net/forum?id=UqphiAp8hm) | A | | | | 该论坛 URL 未检出可用快照 |
| NeurIPS 2026 · [EchoPrune](https://openreview.net/forum?id=LlfSFn1ZXN) | A | | | | 该论坛 URL 未检出可用快照 |

**访问核验。** 实时 OpenReview 论坛返回浏览器验证页或读取错误。Braco 既按 forum 查询，也按作者答辩 note ID 单查，官方 API 两次返回 HTTP 429。对 14 个 forum URL 查询历史存档，7 个有快照，已打开这 7 份原始 HTML 检查正文及嵌入数据。可见页面是投稿信息或论坛页面框架，没有恢复评审对话；HoliTom 的答复区域停在 Loading。另查 4 个确切的论坛 API 响应存档，以及 LLaVA-Mini 和 HoliTom 的带参数 API 存档索引，均未找到可用响应。上述结果限于所查 URL。 [Braco 作者答辩的官方单条 API](https://api2.openreview.net/notes?id=MeTJoXjJ8i) · [HoliTom 官方网页的历史快照](https://web.archive.org/web/20260607145100/https://openreview.net/forum?id=6hvaQTKkpF)

**对前一版结论的更正。** HoliTom「AC 特别认可 Qwen2.5-VL-7B」、Braco「提问评审认可 InternVL3.5-8B」和 AdaCodec「评审认可同宿主补测」目前均来自转载。HoliTom 定稿确有 Qwen2.5-VL-7B 的 Table 6，可独立证明作者做过该实验。认可者身份和认可理由仍须分别核读原始留言。下方历史台账保留这些转载线索与 note 地址供定位，其录用稿条目不进入本节任何证据栏。[HoliTom 定稿，p.21 Table 6](https://openreview.net/pdf?id=6hvaQTKkpF#page=21) · [Braco 评审定位](https://openreview.net/forum?id=YySQ07LVAC&noteId=USKgzwHKeO) · [AdaCodec 评审定位](https://openreview.net/forum?id=utdVAXHnlv&noteId=jbqlO2ILtD)

## 逐案核对

原档指留存的 OpenReview 官方 note 正文。ReviewArena 与 AcceptOdds 是二次转载，含真实评审或作者文字和论坛定位。ReviewArena 可按论坛 ID 查询，独立 rebuttal 和决定 note ID 未随实际读取的样本字段返回，作者答复存在对应评审的 rebuttal 字段，NeurIPS 2024/2025 的终评文字存在 decision_comment 字段。表中按 AC 或评审明确陈述记录哪些问题得到回应，来自作者的结果属于答辩自报。官方大会结果与 AC 初评分别标注。

| 投稿、结果 | 评审明确要求 | 作者补证与可见结局 | 可复核定位 |
| --- | --- | --- | --- |
| **LLaVolta** · NeurIPS 2024 Poster · B | 初稿主要 LLaVA-1.5-7B。两个评审分别追问 LLaVA-13B、LLaVA-NeXT、高分辨率，以及 34B 或 Mini-Gemini。另有人要求 Honeybee 2D 卷积等低成本压缩器基线。 | 答辩报告加 13B 和等压缩率 2D-Conv/C-Abstractor，尝试 448 输入有困难。AC 记多数重大疑问已解决，认可训练成本下降与经验结果，建议录用。所读证据无法确认要求中的 34B 或 Mini-Gemini 实测。 | ReviewArena [规模与分辨率](https://openreview.net/forum?id=5ujp72CiYB&noteId=qdfukhanOM) · [13B/34B 与作者回复定位](https://openreview.net/forum?id=5ujp72CiYB&noteId=ruuFJRMZpA) · [2D 卷积](https://openreview.net/forum?id=5ujp72CiYB&noteId=kP0PuaJZlJ) · [终评论坛](https://openreview.net/forum?id=5ujp72CiYB) · [大会结果](https://papers.neurips.cc/paper_files/paper/2024/hash/871ed095b734818cfba48db6aeb25a62-Abstract-Conference.html) |
| **LLaVA-Mini** · ICLR 2025 Poster · B | 问高低分辨 token 的介入机制、指令微调成本、OCR 表现和通用训练模块。已读问题没有要求换代。 | 镜像有评审及录用状态，未取得答辩或 AC 正文。 | ReviewArena [分析与成本](https://openreview.net/forum?id=UQJ7CDW8nb&noteId=3X9YJy7Gx6) · [训练问题](https://openreview.net/forum?id=UQJ7CDW8nb&noteId=5W5uAaTJQs) · [大会结果](https://proceedings.iclr.cc/paper_files/paper/2025/hash/8400a2ec9ba85bfdb41eb2a584c0876d-Abstract-Conference.html) |
| **AVG-LLaVA** · ICLR 2025 Reject · B | 从 LLaVA-NeXT 验证到 Qwen2-VL 那类原生动态分辨率编码器，并做 LLaVA-NeXT 重复 SFT 数据的训练对照。 | AC 记部分实验及分析得到回应，仍保留增量新意与复杂训练疑问。所读材料未确认 Qwen2-VL 补测。 | 原档 [动态分辨率评审](https://openreview.net/forum?id=94d2OjTags&noteId=HagyXsgYdr) · [训练对照评审](https://openreview.net/forum?id=94d2OjTags&noteId=AOhKR3AVSW) · [AC](https://openreview.net/forum?id=94d2OjTags&noteId=aPbqLceiie) · [决定](https://openreview.net/forum?id=94d2OjTags&noteId=8te20Rj2mV) |
| **LLM-VTP** · ICLR 2025 Reject | 已有 PLLaVA、Tarsier，仍问 ST-LLM、VideoChat 等宿主，并要求同底座和同留存率的直接对照。 | AC 记长视频、补充实验及超参敏感性得到回应，有两人调高评分。所读终评未确认点名宿主已跑，最终仍关切推理贡献过强及裁剪设计。 | 原档 [点名评审](https://openreview.net/forum?id=Acdd83rF1s&noteId=gecpwwizUi) · [同底座评审](https://openreview.net/forum?id=Acdd83rF1s&noteId=1z8BVR8cKw) · [AC](https://openreview.net/forum?id=Acdd83rF1s&noteId=ghxvHahvf7) · [决定](https://openreview.net/forum?id=Acdd83rF1s&noteId=ogojqniBBv) |
| **LVP** · ICLR 2025 Reject · B | 评审承认旧宿主方便公平比较，同时要求用 SigLIP 与 Qwen2.5 语言模型组合验证高分辨率。 | AC 记录答辩加入大量实验和修订，高分辨率 token 设置仍不清，且近邻 Grounding DINO、TokenPacker 和改稿范围仍有疑问。已读资料未确认指定组合实测。 | 原档 [高分辨率问题](https://openreview.net/forum?id=PxBzxO02Ef&noteId=vguGbhYaNX) · [AC](https://openreview.net/forum?id=PxBzxO02Ef&noteId=lkrLmRko6g) · [决定](https://openreview.net/forum?id=PxBzxO02Ef&noteId=dQr7Sr8sFs) |
| **ZipVL** · ICLR 2025 Withdrawn | 两位评审问 LLaVA-1.5-7B/GQA 的阈值结论能否跨模型和任务。 | 原档有普通评审与公开撤稿状态，未取得作者回复、独立撤稿 note 或原因。 | 原档 [评审一](https://openreview.net/forum?id=bx0IbCcBvO&noteId=mROs833xz9) · [评审二](https://openreview.net/forum?id=bx0IbCcBvO&noteId=q8Jyj1MfTo) · [公开状态](https://openreview.net/forum?id=bx0IbCcBvO) |
| **FastVID** · NeurIPS 2025 Poster | 两位评审点名 Qwen2.5-VL。一位指出 LLaVA-OneVision 和已有 Qwen2-VL 的语言主干同属 Qwen2，现有跨家族说服力有限。 | 答辩补 Qwen2.5-VL，与 PruneVID 在可比留存率下比较，并说明视觉编码器、语言主干和 CLS 处理差异。一位评审明确认可，AC 采纳讨论后总体判断并建议定稿纳入答辩材料。 | ReviewArena [评审及回复定位一](https://openreview.net/forum?id=2xS4VtpApy&noteId=ecHbSjD8PW) · [评审二](https://openreview.net/forum?id=2xS4VtpApy&noteId=O9g2h1L5Q4) · [终评论坛](https://openreview.net/forum?id=2xS4VtpApy) · [大会结果](https://neurips.cc/virtual/2025/poster/120084) |
| **HoliTom** · NeurIPS 2025 Poster | 一位要求脱离 LLaVA 视频结构，一位建议补图像训练宿主 SF-LLaVA/TS-LLaVA。答辩亦重述有评审询问 Qwen2.5-VL 长帧输入。 | 新增 Qwen2.5-VL-7B，比较固定 128 帧和动态至 768 帧两种口径。AC 特别指出该底座及其它答辩解决了主要疑问，建议接受。 | ReviewArena [跨宿主评审](https://openreview.net/forum?id=6hvaQTKkpF&noteId=uCxuxVNety) · [可选的旧家族延伸](https://openreview.net/forum?id=6hvaQTKkpF&noteId=CvFyhKf8Kd) · [长输入与回复定位](https://openreview.net/forum?id=6hvaQTKkpF&noteId=J6kQuXb1q8) · [终评论坛](https://openreview.net/forum?id=6hvaQTKkpF) · [大会结果](https://neurips.cc/virtual/2025/poster/119772) |
| **XComp / One Token per Highly Selective Frame** · NeurIPS 2025 Poster · B | 评审肯定 VideoChat-Flash-2B 的长视频收益，同时要求迁移到其他宿主及统一消融的 benchmark，未指定模型规模。 | 作者表示正在做 LLaVA-Next-Video。所读答辩回报未给该实验完成表。AC 认可答辩总体充分，记载评审同意录用。 | ReviewArena [评审及回复定位](https://openreview.net/forum?id=bythzT0b81&noteId=PrdCBythEx) · [终评论坛](https://openreview.net/forum?id=bythzT0b81) · [大会结果](https://neurips.cc/virtual/2025/poster/117133) |
| **HiDrop** · ICLR 2026 Poster · B | 问层间规律能否在 Qwen2.5-VL、Gemma3-VL、Qwen3-VL 复现，有人也要求不同尺寸或宿主。另问可学习 top-k 的训练阶段和重新选层成本。 | 镜像有评审及录用状态，未读到答辩和 AC。正式 PDF 第 7 页表 2 可核查 LLaVA-1.5-7B 的训练和推理账。 | ReviewArena [代际问题](https://openreview.net/forum?id=2baJBgfr9S&noteId=UYahGkXD5o) · [规模问题](https://openreview.net/forum?id=2baJBgfr9S&noteId=COccyfvWOL) · [选层问题](https://openreview.net/forum?id=2baJBgfr9S&noteId=2PoxcBJScS) · [会议版 PDF](https://openreview.net/pdf?id=2baJBgfr9S#page=7) |
| **Entropy-Select** · ICLR 2026 Reject | 初版用 LLaVA-OneVision。普通评审明确要求较新的 Qwen3-VL，另有人建议 InternVideo2、Video-LLaMA。 | AC 记答辩用相同超参补测 Qwen3-VL-8B、InternVL3-9B 的 MVBench，另补超参、可视化及更小留存率。AC 认可对泛化的部分回应，仍认为启发性强、概念和改善幅度有限。 | 原档 [Qwen3-VL](https://openreview.net/forum?id=1fvPaaFuy2&noteId=pVr37HEQRj) · [两视频宿主](https://openreview.net/forum?id=1fvPaaFuy2&noteId=6ks19gt02Z) · [AC](https://openreview.net/forum?id=1fvPaaFuy2&noteId=fny7zPnAEl) · [决定](https://openreview.net/forum?id=1fvPaaFuy2&noteId=u1HzTqa7Lz) |
| **AdaptInfer** · ICLR 2026 Reject | 评审要求从 LLaVA-1.5 转到有竞争力的 Qwen2.5-VL，检查 Qwen2-VL 和 Qwen2.5-VL 的注意力拐点。 | 补 Qwen2-VL。AC 认可对部分设计疑问的澄清，明确指出未补点名的 Qwen2.5-VL，且剪枝层仍可能依赖架构。 | 原档 [评审](https://openreview.net/forum?id=ol5VP3cO0P&noteId=pQVIp9IpsT) · [AC](https://openreview.net/forum?id=ol5VP3cO0P&noteId=VDgJH5LnGz) · [决定](https://openreview.net/forum?id=ol5VP3cO0P&noteId=WfKdsU04IK) |
| **DTR** · ICLR 2026 Reject · B | 要求超出 LLaVA-7B 的规模和架构。评审举 LLaVA-13B、32B 级模型、LLaVA-OneVision、InstructBLIP 和早期 Qwen-VL。 | 补 LLaVA-13B。AC 认可部分尺度验证，保留跨家族和全局最优主张的质疑。 | 原档 [跨架构评审](https://openreview.net/forum?id=wX6L6TevaQ&noteId=WA0Yll3747) · [尺度评审](https://openreview.net/forum?id=wX6L6TevaQ&noteId=V2QoJbkLve) · [AC](https://openreview.net/forum?id=wX6L6TevaQ&noteId=awEX4rL2TJ) · [决定](https://openreview.net/forum?id=wX6L6TevaQ&noteId=8MJCmbmZgq) |
| **CrossLMM** · ICLR 2026 Withdrawn · B | 评审指作者采用 Qwen2.5 与 SigLIP2，对照 LLaVA-OneVision 用 Qwen2 与 SigLIP 且没有 token 缩减。要求同底座、同训练的压缩对手，并区分池化与双交叉注意力的贡献。 | 原档有普通评审和撤稿状态，作者补证、独立撤稿 note 或原因未取得。 | 原档 [公平对照](https://openreview.net/forum?id=8fV7jcTngH&noteId=3IpG18IB7z) · [模块归因](https://openreview.net/forum?id=8fV7jcTngH&noteId=u2o7S8U1Kc) · [公开状态](https://openreview.net/forum?id=8fV7jcTngH) |
| **Hierarchical Adaptive Eviction** · ICLR 2026 Reject | 已评 LLaVA-1.5-7B、Phi3.5-Vision-Instruct、Video-LLaVA。有评审认可所选模型跨度，另要求强近邻、超参和成本验证，本组已读意见未点名另一个宿主。 | AC 记录作者补 SnapKV、AdaKV，回应理论假设并拟补开销细分。最终仍关切 DAP 与 MustDrop 重合、首层选择广播后存在层间错配。 | 原档 [宿主覆盖](https://openreview.net/forum?id=ulOwQZdSbT&noteId=L9lWzjegtj) · [终评](https://openreview.net/forum?id=ulOwQZdSbT&noteId=6VD37BAXIy) · [决定](https://openreview.net/forum?id=ulOwQZdSbT&noteId=3M9tSIw4rA) |
| **SPLIT-VLM** · ICLR 2026 Reject | 评审要求更好的压缩基线、澄清分区消融及补视频验证，有人认可当前跨架构能力。已读问题未点名额外模型宿主。 | AC 记补 VisionZip、VisPruner、CDPruner、视频验证及额外延迟结果，仍保留中高预算差距小、跨层变化量打分偏经验的疑问。元评审中讨论评分变化的条目为 AC 推测。 | 原档 [跨架构覆盖](https://openreview.net/forum?id=UYm4DvmxBj&noteId=BTMBgAqDOq) · [终评](https://openreview.net/forum?id=UYm4DvmxBj&noteId=NufhBi95LV) · [决定](https://openreview.net/forum?id=UYm4DvmxBj&noteId=7fw1eIfHCL) |
| **HAS** · ICLR 2026 Reject · 帧采样邻例 | 论文声称 SOTA。评审举 LLaVA-Video-72B 均匀 64 帧已经超过主表对照，要求在该宿主施加自己的取帧法，以量化选帧的独立收益。 | AC 认为更大模型与强对照不足，并指出新颖性及增益仍有疑问。 | 原档 [评审](https://openreview.net/forum?id=I99GZMkRIJ&noteId=angAXfvHh5) · [AC](https://openreview.net/forum?id=I99GZMkRIJ&noteId=G2pFLcxr07) · [决定](https://openreview.net/forum?id=I99GZMkRIJ&noteId=6HyHzMkh4I) |
| **Braco** · NeurIPS 2026 Spotlight · B | 主表 LLaVA-1.5-7B，附录 Qwen2.5 3B。评审希望选一个较新宿主，举 Qwen3/3.5 系列为例，受控比较 Vanilla、一种方法和 Braco，或解释不可行。 | 作者给 InternVL3.5-8B（语言主干 Qwen3-8B）的同宿主、同训练数据及协议的单图块证据。提问评审明确说跨架构实验说服了他，维持原评分。可见 AC 为初评。 | AcceptOdds [评审及末评语](https://openreview.net/forum?id=YySQ07LVAC&noteId=USKgzwHKeO) · [作者回复](https://openreview.net/forum?id=YySQ07LVAC&noteId=MeTJoXjJ8i) · [AC 初评](https://openreview.net/forum?id=YySQ07LVAC&noteId=savzgTrYof) · [转载](https://acceptodds.com/papers/neurips2026-151663) · [大会结果](https://neurips.cc/virtual/2026/poster/151663) |
| **AdaCodec** · NeurIPS 2026 Spotlight · B | Qwen3-VL-8B 与几项对手的 Qwen2.5 7B LM 不同。评审要求同宿主并检验跨模型，另追问 H.264、同 FPS 和对照训练。 | 补 LLaVA-Video-7B 同宿主、H.264、同 FPS、同训练 Thumbnail P。两名评审把同宿主或训练匹配等补证写入提分理由。可见 AC 为初评。 | AcceptOdds [同宿主评审](https://openreview.net/forum?id=utdVAXHnlv&noteId=jbqlO2ILtD) · [作者回复](https://openreview.net/forum?id=utdVAXHnlv&noteId=KtLuN2a6Qr) · [另一位提分](https://openreview.net/forum?id=utdVAXHnlv&noteId=yijmCUyAYW) · [AC 初评](https://openreview.net/forum?id=utdVAXHnlv&noteId=7vAPwljVhA) · [转载](https://acceptodds.com/papers/neurips2026-148821) · [大会结果](https://neurips.cc/virtual/2026/poster/148821) |
| **QViD** · NeurIPS 2026 Spotlight | 评审点名 Qwen-3、Gemma、Molmo 和多图验证。另一位认为全套对照只在 LLaVA-1.5-7B。 | 提问者末评说大部分问题得到回答，维持接受建议。转载未提供对应作者回复与 AC 终评，未能确定哪款点名宿主实测。 | AcceptOdds [点名及末评](https://openreview.net/forum?id=UqphiAp8hm&noteId=HqBUCOtsiY) · [基线覆盖](https://openreview.net/forum?id=UqphiAp8hm&noteId=k49YOUiiP3) · [AC 初评](https://openreview.net/forum?id=UqphiAp8hm&noteId=4tB94fbcnq) · [转载](https://acceptodds.com/papers/neurips2026-152195) · [大会结果](https://neurips.cc/virtual/2026/poster/152195) |
| **EchoPrune** · NeurIPS 2026 Poster | 一位评审肯定 Qwen3-VL 2B/8B 同测，另一位指出 Qwen3-VL 的任务及高帧覆盖较少。另问能否跨模型共享配置。 | 答辩加 Qwen3-VL-8B 的高帧结果和 Charades。提问者称主要疑问得到解决并提分，其意见也涉及时间连续性和帧数。可见 AC 为初评。 | AcceptOdds [认可尺度覆盖](https://openreview.net/forum?id=LlfSFn1ZXN&noteId=BWesrKt5sG) · [追问及提分](https://openreview.net/forum?id=LlfSFn1ZXN&noteId=vhLvgrkCgJ) · [作者回复](https://openreview.net/forum?id=LlfSFn1ZXN&noteId=iNtIqsQ5yc) · [AC 初评](https://openreview.net/forum?id=LlfSFn1ZXN&noteId=pCjosPskdz) · [转载](https://acceptodds.com/papers/neurips2026-153388) · [大会结果](https://neurips.cc/virtual/2026/poster/153388) |
| **TPRL** · NeurIPS 2026 Poster · B | 评审明确接受 LoRA 作为方法组成，要求披露并补同 LoRA 对照或冻结 LLM 主表，也指出 Qwen2.5-VL-3B 的任务覆盖较少。 | 末评语记答辩回答了冻结与匹配预算等问题。一人调升至 Accept，一人上调分项，仍有任务相关回退和收益幅度的保留意见。 | AcceptOdds [冻结与改分一](https://openreview.net/forum?id=HGL8gQMjLg&noteId=4hXffJFCxV) · [冻结与改分二](https://openreview.net/forum?id=HGL8gQMjLg&noteId=7aJyGElEgf) · [任务回退](https://openreview.net/forum?id=HGL8gQMjLg&noteId=H2iJhMiHaa) · [转载](https://acceptodds.com/papers/neurips2026-153958) · [大会结果](https://neurips.cc/virtual/2026/poster/153958) |
| **PACE** · NeurIPS 2026 Poster · 原生宿主与压缩联合研究 | 初稿主证据来自作者训练的 Ours-2B。要求外部开放原生 MLLM 以拆分新宿主、额外 H/W 投影与压缩器贡献，也问跨规模和任务。 | 补外部 SAIL-7B，固定宿主、留存和层位的比较。一人提分，另一人认为外部模型的证据主要支持保留性能，广泛增益仍受宿主所限。 | AcceptOdds [外部宿主评审](https://openreview.net/forum?id=xAMYo8DX9G&noteId=yTln8K866w) · [保留意见](https://openreview.net/forum?id=xAMYo8DX9G&noteId=LaYy0lVEuJ) · [作者补证](https://openreview.net/forum?id=xAMYo8DX9G&noteId=7jcoOHAh0f) · [转载](https://acceptodds.com/papers/neurips2026-148537) · [大会结果](https://neurips.cc/virtual/2026/poster/148537) |

## 点名频数与模型尺度

### 严格一手口径

OpenReview 原档 API 快照共 **10 个核心投稿**（8 拒稿、2 撤稿），加 1 个拒稿的帧采样邻例。核心的 ICLR 2025 案例为 AVG-LLaVA、LLM-VTP、LVP、ZipVL，ICLR 2026 案例为 Entropy-Select、AdaptInfer、DTR、CrossLMM、Hierarchical Adaptive Eviction 和 SPLIT-VLM。上述两届的接受稿及 NeurIPS 2024–2026 评审正文来自带论坛定位的第三方导出。其大会录用结果可另用官方来源核查。只用一手评审原档的频数如下。

| 被点名的宿主或规模 | 只计 OpenReview 原档的投稿 | 去重数 |
| --- | --- | ---: |
| Qwen2-VL | AVG-LLaVA、AdaptInfer | 2 |
| Qwen2.5-VL | AdaptInfer | 1 |
| Qwen3-VL | Entropy-Select | 1 |
| 上述三代 Qwen-VL 并集 | AVG-LLaVA、AdaptInfer、Entropy-Select | 3 |
| 早期 Qwen-VL（评审引用 arXiv:2308.12966） | DTR | 1 |
| Qwen2.5 语言模型搭配 SigLIP | LVP | 1 |
| ST-LLM、VideoChat | LLM-VTP | 各 1 |
| InternVideo2、Video-LLaMA | Entropy-Select | 各 1 |
| LLaVA-13B、LLaVA-OneVision、InstructBLIP、32B 级模型 | DTR | 各 1 |
| LLaVA-Video-72B | HAS 帧采样邻例 | 核心 0，邻例 1 |

其余核心原档中，ZipVL 只要求测试其他模型与任务，CrossLMM 明确要求同底座、同训练协议，Hierarchical Adaptive Eviction 与 SPLIT-VLM 有评审认可初稿的模型覆盖。CrossLMM 里的 Qwen2.5、SigLIP2、Qwen2 和 SigLIP 出现在已有实验差异的描述中。上述要求提供跨架构、控制变量和公平匹配证据，不进入指定新宿主的频数。 [ZipVL](https://openreview.net/forum?id=bx0IbCcBvO&noteId=mROs833xz9) · [CrossLMM](https://openreview.net/forum?id=8fV7jcTngH&noteId=3IpG18IB7z) · [Hierarchical Adaptive Eviction](https://openreview.net/forum?id=ulOwQZdSbT&noteId=L9lWzjegtj) · [SPLIT-VLM](https://openreview.net/forum?id=UYm4DvmxBj&noteId=BTMBgAqDOq)

### 含评审转载的扩展口径

按投稿论坛去重。单论坛里同名模型的重复要求算一次。计数面向提出新增宿主实验、泛化验证或加强指定宿主覆盖的文字，作者自行选择的补实验型号、以及评审只用于描述初稿和基线差异的型号不计。主表覆盖 22 个核心投稿事件（12 录用、8 拒稿、2 撤稿）和 1 个邻例。资料可得性与定向纳入影响频数，数字仅描述这一组投稿。

| 被点名的宿主或家族 | 去重投稿 | 数量 |
| --- | --- | ---: |
| Qwen2-VL | AVG-LLaVA、AdaptInfer | 2 |
| Qwen2.5-VL | FastVID、HoliTom（答辩重述）、HiDrop、AdaptInfer、TPRL（明确批评 3B 任务覆盖，非新增型号） | 5 |
| Qwen3-VL／Qwen3 系视觉模型 | HiDrop、Entropy-Select、Braco（举 Qwen3/3.5，未指定视觉检查点）、QViD（原文 Qwen-3）、EchoPrune（要求加强已有宿主的高帧覆盖） | 5 |
| Qwen 三代的投稿并集 | AVG-LLaVA、FastVID、HoliTom、HiDrop、Entropy-Select、AdaptInfer、Braco、QViD、EchoPrune、TPRL | 10 |
| 原版 Qwen-VL | DTR，评审引用 arXiv:2308.12966 | 1 |
| Qwen2.5 语言模型 + SigLIP | LVP（指定高分辨率组合） | 1 |
| LLaVA-OneVision、InstructBLIP、32B 级模型 | DTR | 各 1 |
| Gemma 家族 | HiDrop（原文 Gemma3-VL）、QViD | 2 |
| LLaVA-13B | LLaVolta、DTR | 2 |
| LLaVA-NeXT、34B 级 LLaVA、Mini-Gemini | LLaVolta | 各 1 |
| Molmo | QViD | 1 |
| ST-LLM、VideoChat | LLM-VTP | 各 1 |
| InternVideo2、Video-LLaMA | Entropy-Select | 各 1 |
| SF-LLaVA、TS-LLaVA | HoliTom（可选扩展） | 各 1 |
| LLaVA-Video-72B | HAS 帧采样邻例 | 1，核心 0 |

严格限于明确要求新增、且写出 **Qwen3-VL** 名称的有 HiDrop 与 Entropy-Select 两篇。InternVL3-9B 和 InternVL3.5-8B 在这组是作者选择的补证，分别对应 Entropy-Select 和 Braco。两次要求 LLaVA-13B 的答辩都做了，LLaVolta 的证据组合获得 AC 认可，DTR 仍留下跨家族问题。

**2B–4B 可以承载小模型主结论。** XComp 的评审明确认可 2B 结果，要求的是异构宿主。PACE 被问的是自训模型与压缩方法混杂，外部 SAIL-7B 用来拆开两项变量。Braco 附录 3B 证据仍留下代际外推疑问，更新的 8B 宿主和同训练对照获得提问者认可。EchoPrune 的 2B/8B 同代矩阵得到直接肯定，8B 追加实验回应的是长视频评测覆盖。HAS 中的大模型要求指向无范围限定的 SOTA 声称。样本中可见的规模担忧依宿主、论断和主表覆盖而定。 [XComp](https://openreview.net/forum?id=bythzT0b81&noteId=PrdCBythEx) · [PACE](https://openreview.net/forum?id=xAMYo8DX9G&noteId=yTln8K866w) · [Braco](https://openreview.net/forum?id=YySQ07LVAC&noteId=USKgzwHKeO) · [EchoPrune](https://openreview.net/forum?id=LlfSFn1ZXN&noteId=BWesrKt5sG) · [HAS](https://openreview.net/forum?id=I99GZMkRIJ&noteId=angAXfvHh5)

## B 类可以怎样补证

- **低成本对照有 AC 认可的历史正例。** LLaVolta 的 AC 认定答辩整体解决了主要疑问。实际补证之一是同压缩率直接比较 1D Pool、2D-Conv 和 Honeybee C-Abstractor，再把方案扩大到 LLaVA-13B。Braco 的现代 8B 小矩阵和 AdaCodec 的同宿主重跑获得评审明示认可。两篇 NeurIPS 2026 稿的最终 AC 取舍仍缺。 [LLaVolta 对照及回复定位](https://openreview.net/forum?id=5ujp72CiYB&noteId=kP0PuaJZlJ) · [LLaVolta 终评论坛](https://openreview.net/forum?id=5ujp72CiYB) · [Braco](https://openreview.net/forum?id=YySQ07LVAC&noteId=USKgzwHKeO) · [AdaCodec](https://openreview.net/forum?id=utdVAXHnlv&noteId=jbqlO2ILtD)
- **LoRA 和多阶段训练的审查点是比较协议与独立收益。** TPRL 评审接受 LoRA 为设计选择，要求把适配和压缩增益拆清。AVG-LLaVA 的 AC 仍质疑四阶段训练与近邻增量。对 B 类安排一个训练协议一致的 Vanilla、一个匹配预算且有竞争力的简洁压缩基线和完整方案，再用相同预算关闭或替换被主张的核心模块，可以逐项回答这些意见。若新模型只给到自己的压缩臂，CrossLMM 的评审实例表明这仍会触发宿主混杂质疑。带小模型部署价值的结果可先限定在 2B–4B，若做普适性承诺，再补一款不同接口的 7–8B 宿主并记视觉编码器、位置编码、离线校准与训练范围。该实验组合属于基于案例的推论。 [TPRL](https://openreview.net/forum?id=HGL8gQMjLg&noteId=4hXffJFCxV) · [AVG-LLaVA](https://openreview.net/forum?id=94d2OjTags&noteId=aPbqLceiie) · [Braco 补证](https://openreview.net/forum?id=YySQ07LVAC&noteId=MeTJoXjJ8i)

## 来源范围

- NeurIPS 2026 的 **Stateful Token Reduction** 和 **Relevance Is Not Enough** 目前仍只有第三方 Reject 状态索引及部分其他资料。Stateful v1 pp. 6–7 Tables 2–3 已有 Qwen3-VL-8B、Nemotron-Nano-V2 VL 12B 比较和 TTFT。其评审、AC 与最终决定文本均未取得，故不纳入主表或用作「有现代宿主仍因模型被拒」的证据。 [Stateful 预印本 v1](https://arxiv.org/pdf/2603.00198v1#page=6) · [Stateful 论坛](https://openreview.net/forum?id=vQPxV27cby) · [Relevance Is Not Enough 论坛](https://openreview.net/forum?id=CdmqDRgCnV) · [覆盖审计](../knowledge/venue-analysis/neurips-2026/data/review-audit.md)
- ICLR 的官方会后报告说明 2026 年发生评分重置、讨论冻结与 AC 重派。元评审中的预测调分保持为推测。 [ICLR 官方会后报告](https://blog.iclr.cc/2026/)
- **在审补充，ICLR 2027 CentroidPrune。** 一位评审点名 Qwen-VL、InternVL、DeepSeek-VL 与 TransPrune、HAWK、Hi-Lo Prune，要求同架构和预算做强对照。作者报告补 Qwen3-VL-8B、InternVL3-8B、DeepSeek-VL-7B，以及文档任务，并声明现有实验限于 7–8B 单图。未取得最终决定，不计入上表。 [要求补模型的评审](https://openreview.net/forum?id=OVyHNgqgJD&noteId=Xtexn1doSY) · [作者回复](https://openreview.net/forum?id=OVyHNgqgJD&noteId=TAQbXmjvuH) · [范围和后续证据](https://openreview.net/forum?id=OVyHNgqgJD&noteId=EIeo4k2iUr) · [转载](https://acceptodds.com/papers/iclr2027-33287)
- 资料入口包括 [ICLR 官方原档](../knowledge/venue-analysis/iccv-2027/data/negatives-pool.jsonl)、[逐项核读](../knowledge/venue-analysis/iccv-2027/data/wp3-coding.jsonl)、[NeurIPS 2025 大会索引](../knowledge/venue-analysis/neurips-2026/data/history-candidates.jsonl)、[NeurIPS 2026 note 台账](../knowledge/venue-analysis/neurips-2026/data/review-accepted-notes.jsonl) 和 [ReviewArena 数据卡](https://huggingface.co/datasets/anonymousNeurIPS2026submission4281/reviewarena)。核读 ReviewArena 的 iclr 或 neurips split，按 forum_id 获取对应论文并阅读 reviews_json 的各评审及其 rebuttal，以及 decision 和 decision_comment。官方 API 匿名请求本次返回 HTTP 429，部分论坛触发浏览器验证。各条明确列出已知原始 note，单有决定／答辩正文而缺独立 ID 时指向原论坛。
