# VTC 投稿该选哪些 MLLM 底座？

**执行摘要｜证据截至 2026-12-03，面向 2027 投稿。** 可以只选 **LLaVA-1.5 + Qwen2.5-VL**。ICLR 2026 的 *Reading Images Like Texts* 就在这两个 7B 宿主上给出游程压缩结果。这个组合能回答“从固定网格到原生动态网格，方法是否仍有效”。如果摘要要承诺适用于现代 MLLM、高分辨率细节或异构视觉接口，我会把第二个完整实验预算给 **InternVL3.5-8B**。已有 Fourier 权重、对照或代码时，用 **Qwen2.5-VL-7B** 作主表；从头做免训方法时，优先 **Qwen3-VL-8B + InternVL3.5-8B**。[ICLR 2026，p.9 Table 1](https://proceedings.iclr.cc/paper_files/paper/2026/file/d8c653706a0009f187a99bd4e7ea42b8-Paper-Conference.pdf#page=9) · [UniPruneBench，2025，§4](https://arxiv.org/html/2511.02650v2#S4)

| 投稿场景 | 两个 checkpoint 的优先组合 | 有第三个 checkpoint 时 |
|---|---|---|
| 免训剪枝、合并、KV 压缩 | Qwen3-VL-8B 主表 + InternVL3.5-8B 复验同一算法 | 加 LLaVA-1.5-7B 复跑原作者强基线；若核心贡献专指混合状态缓存，第三个换 Qwen3.5-9B |
| 训练型表示压缩，算力受限 | Qwen2.5-VL-7B 完整主表 + InternVL3.5-8B 做小而匹配的复验 | 加 LLaVA-1.5-7B 对齐 Fourier/Braco；若更关心跨代视觉注入，改加 Qwen3-VL-8B |
| 同时研究小模型和常用尺寸 | Qwen3-VL-4B 密集消融 + Qwen3-VL-8B 关键质量和成本主表 | 加 InternVL3.5-8B，补同规模异构接口；已有 Qwen2.5 流程可平移为 3B/7B |

以上是 **workspace-inference**。有明确记录的是：评审会追问一个层位、阈值或压缩算子如何迁移，也会追问不同宿主或额外训练是否造成表面优势。在严格来自 OpenReview 官方 API 原档的 10 个核心投稿中，Qwen2-VL、Qwen2.5-VL、Qwen3-VL 分别被 2、1、1 个投稿点名；三代合计 3 个去重投稿。这个原档样本全为拒稿或撤稿。它能证明这些追问真实发生，不能给出审稿人总体偏好排名。[评审台账与取样边界](REVIEW-EVIDENCE.md)

## 模块 1　主实验实测底座与代际变化

[逐篇论文、表号与分母](PAPER-CENSUS.md)记录 2024–2026 六会定向样本及下半年 arXiv 切片；另从 2026 四会预先固定的 105 篇候选中每会抽 5 篇，回到 PDF 独立核读，以检查只看经典论文带来的偏差。两组可以相互检验，同篇不跨组加票。[四会固定抽样与长尾模型](STRATIFIED-CHECK.md)

| 六会定向样本 | 篇数 | 自有方法实测 LLaVA 系 | 实测原生 Qwen 多模态系 | 实测 InternVL 系 |
|---|---:|---:|---:|---:|
| A：免训，含 1 篇仅校准策略 | 12 | 12 | 9 | 2 |
| B：训练压缩模块或适配宿主 | 10 | 9 | 1 | 1 |
| 合计，接受正文图和补充实验 | 22 | 21 | 10 | 3 |
| 同一分母，仅计核过的正文定量表 | 22 | 19 | 8 | 3 |

统计单位为一篇论文对一个家族的一次命中；可多选。LLaVA 包含依该架构重训的 B 类模型。7B、13B 不重复计家族票。下半年切片另有 7 篇，6 篇用原生 Qwen，其中 3 篇用 Qwen3-VL 或 Qwen3.5。定向样本偏向经典命名方法，固定抽样则包含专用与邻近任务，两者都不代表领域市场份额。[逐篇编码和版本敏感性](PAPER-CENSUS.md) · [固定抽样规则、逐项主表](STRATIFIED-CHECK.md)

| 家族 | 截点时适合承担的角色 | 能支撑这个判断的实测 |
|---|---|---|
| LLaVA-1.5 / NeXT / 初代 OneVision / 视频分支 | 1.5 是历史对齐主力，NeXT 保留高分 AnyRes 对照价值，初代 OneVision 在图像和视频压缩中仍有现成比较，LLaVA-Video 是独立视频宿主。 | DivPrune、VisionZip、SparseVLM 与 AIM 的模型身份见原表。VLM-Pruner 的 LLaVA-1.5、NeXT、LLaVA-Video 和 Qwen2-VL 各有结果。[逐篇表](PAPER-CENSUS.md) · [VLM-Pruner，CVPR 2026，pp.6–7](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_VLM-Pruner_Buffering_for_Spatial_Sparsity_in_an_Efficient_VLM_Centrifugal_CVPR_2026_paper.pdf#page=6) |
| Qwen2-VL → 2.5-VL → 3-VL → 3.5 | Qwen2-VL 仍有旧法复现价值。2.5-VL 是有现成基线的现代主力。3-VL 已进入正式主表；3.5 已有真实压缩结果，尤其适合混合注意力主张。 | 固定抽样中 Qwen2.5-VL 主结果命中 7/20、Qwen2-VL 4/20、Qwen3-VL 2/20。EchoPrune 在同篇中实测 Qwen2.5-VL-7B 和 Qwen3-VL-2B/8B。同期 CAPT 仍选 Qwen2.5-VL-7B；CoRePrune 已有 Qwen3.5-9B 主表。证据支持代际并用，无法估计替代速率。[EchoPrune，2026，Tables 2–3](https://arxiv.org/pdf/2605.10050v1#page=7) · [CAPT，2026，§3–4](https://arxiv.org/html/2610.33688v1#S3) · [CoRePrune，2026，Table II](https://arxiv.org/pdf/2609.26484v1#page=8) |
| InternVL2/2.5 → 3/3.5 | 2/2.5 有实测遗产；3 是统一基准里的异构锚点；3.5 可做当代交叉复验，也可单独承载一整项训练型研究。 | IF-Prune 的辅助打分器用 InternVL2.5-1B，实际被剪宿主为 InternVL2-8B/26B。UniPruneBench（2025 年预印本，ACM MM 2026 展示）主表是 InternVL3-8B，ViCO 在 InternVL3.5 上有成系列的训练结果。[IF-Prune，CVPR 2026，p.6](https://openaccess.thecvf.com/content/CVPR2026/papers/Sun_IF-Prune_Information-Flow_Guided_Token_Pruning_for_Efficient_Vision-Language_Models_CVPR_2026_paper.pdf#page=6) · [UniPruneBench](https://arxiv.org/html/2511.02650v2#S4) · [ViCO，NeurIPS 2026 作者 v2，pp.5–6](https://arxiv.org/pdf/2510.12793v2#page=5) |
| OneVision-1.5、Gemma、DeepSeek、MiniCPM、GLM 等 | OneVision-1.5 是原生动态分辨率的新系列；DeepSeek-VL2、MiniCPM-V2.6、Gemma 4、GLM-4.1V、Llama-3.2-Vision 等各有可核的 VTC 结果。做视频可选 VideoLLaMA3。 | 长尾表区分作者新方法的宿主、正文迁移表、dense 外部对照及只改注意力而保留所有输出 token 的邻近结果。现有样本不足以给“无人使用”或“上升最快”排序。工程上，是否已有同接口强基线、模型能否回答指定细节任务，比名称更能解释其作为本实验候选的价值。[长尾证据](STRATIFIED-CHECK.md) · [CAPT，2026，两个训练宿主](https://arxiv.org/html/2610.33688v1#S3) |

## 模块 2　评审、答辩与决定

**录用稿专项补查（2026-12-03）。** 单独回查 14 个 ICLR / NeurIPS 录用论坛。此次无法从官方原文核实某项答辩实验获评审或 AC 明确认可；两类结果已逐案留空。Braco、AdaCodec 和 HoliTom 的认可线索仍为转载。下文推荐的两宿主方案是实验设计判断。[录用稿逐案空表、原论坛与快照](REVIEW-EVIDENCE.md)

**最清楚的红线是把单宿主规律写成跨架构结论。** 同时测 LLaVA-1.5-7B/13B 可以支撑同接口的尺度复验。DTR 补 13B 后，AC 仍保留跨家族疑问；ZipVL 被问到在 LLaVA-1.5-7B/GQA 上得出的阈值是否适用于其他任务和模型。固定 336 输入尤其难以验证长宽比、分辨率和小字改变后压缩是否仍有效。后一项是工程推论。[DTR，ICLR 2026 AC](https://openreview.net/forum?id=wX6L6TevaQ&noteId=awEX4rL2TJ) · [ZipVL，ICLR 2025 评审](https://openreview.net/forum?id=bx0IbCcBvO&noteId=mROs833xz9)

**“最新”与“异构”都曾被明确追问，触发原因不同。** AdaptInfer 的补测证明 Qwen2-VL 上有趋势，AC 仍点出要求中的 Qwen2.5-VL 和需要重新选择剪枝层的问题。Entropy-Select 的评审已明确点名 Qwen3-VL；AC 记载作者补了两款现代模型，仍以增量性与效果幅度等理由建议拒稿。AVG-LLaVA 被问及原生动态分辨率，说明将相同固定格换大语言模型回答不了该问题。[AdaptInfer，ICLR 2026 AC](https://openreview.net/forum?id=ol5VP3cO0P&noteId=VDgJH5LnGz) · [Entropy-Select，ICLR 2026 AC](https://openreview.net/forum?id=1fvPaaFuy2&noteId=fny7zPnAEl) · [AVG-LLaVA，ICLR 2025 评审](https://openreview.net/forum?id=94d2OjTags&noteId=HagyXsgYdr)

**对 B 类，尚未查到固定的底座数量底线，或“需要训练就获宽容”的比较研究。** 跨模型的附加训练会引入新的归因问题。CrossLMM 被指出使用了更强语言与视觉骨干，旧系统的较低分数无法单独证明压缩器收益。Braco 是最接近频域选题的正例：答辩在 InternVL3.5-8B 上补同训练配方、单图块对照，提问评审明确认可。证据来自带原始 note 定位的转载；可核的是该评审的反应，缺少最终 AC 将录用归因于此的原文。单图块结果也仍留有跨块细节问题。[CrossLMM，ICLR 2026 评审](https://openreview.net/forum?id=8fV7jcTngH&noteId=3IpG18IB7z) · [Braco，NeurIPS 2026 作者答辩](https://openreview.net/forum?id=YySQ07LVAC&noteId=MeTJoXjJ8i) · [评审末评语](https://openreview.net/forum?id=YySQ07LVAC&noteId=USKgzwHKeO)

**点名频率和补测结局要分开看。** 原档里明确点名 Qwen3-VL 的有 Entropy-Select；若纳入可定位转载，还能加 HiDrop。较宽口径里的“Qwen-3 系”、作者自选的 InternVL3.5、要求已有 8B 扩充长视频任务，都不能算三次“审稿人指定新增 Qwen3-VL”。关于“已完整测过原生 Qwen2.5-VL 以后，又被明确要求升级到 Qwen3.5 或指定 InternVL3.5”，原档样本未建立这样一条完整链。完整台账覆盖 22 项核心投稿及 1 个邻例，列明哪个数字来自评审、作者或 AC。[逐案决定、严格与扩展频数](REVIEW-EVIDENCE.md)

## 模块 3　架构接口、评测与现成代码

[工程对照表](INTERFACES.md)列出模型配置、尺寸、固定源码、两套评测框架入口和现成方法实现。选第二个宿主时，可以直接问“它新增了哪一个会令算法失效的条件”。

| 第一宿主 → 第二宿主 | 新增检验条件 | 频域/位置敏感方法应记录什么 |
|---|---|---|
| LLaVA-1.5 → Qwen2.5-VL | 固定 24×24 → 动态矩形与原生 2×2 merger | 实际图像网格、方形与宽屏文档、merger 前后各自的分母，频域系数如何对应空间位置 |
| Qwen2.5-VL → Qwen3-VL | 同为动态输入，但 patch 大小、位置处理与 DeepStack 跨层视觉注入改变 | 主视觉表示与各旁路是否按相同映射压缩；同像素上两模型的原始槽数也会不同 |
| Qwen3-VL → InternVL3.5 | 原生矩形 → 448² 动态切块、pixel shuffle、可额外加入缩略图 | 每块预算、缩略图去留、块缝附近 OCR/定位、实际块数，以及两个宿主各自的 dense 参考 |
| Qwen3-VL → Qwen3.5 | 语言侧由另一种机制消费视觉序列，部分层以 Gated DeltaNet 维护循环状态 | 区分 prefill 前压缩与 decode 中撤销缓存；对循环状态及全注意力 KV 分别确定干预和计时边界 |

上表是由源码得到的实验设计建议。支持一款模型的评测入口，只证明能构造宿主调用。移植依赖 CLS、注意力权重、FlashAttention 后端或固定 token 起点的剪枝器，需分别验证。源码中发现的适配与作者主论文里的实测各自单列。[各宿主的 checkpoint、路径、方法和证据](INTERFACES.md)

## 模块 4　2027 组合决策

| 策略 | 适合支撑的投稿主张 | 剩余的主要质疑 | 预算判断 |
|---|---|---|---|
| **A　只选 LLaVA-1.5** | 复现历史链路、解释固定格某种现象，或与只在该平台发布的基线精确对齐 | 当图像长宽比、视觉接口或语言侧注入改变时，关键机制和收益未知；7B→13B 只改变一部分变量 | 工程成本最低。通用免训论文风险最高；作为单一平台的机制研究可成立 |
| **B　LLaVA-1.5 + Qwen2.5-VL** | 从固定格迁移到动态非方网格；与公开 Fourier、经典剪枝器对齐 | 更新视觉旁路和切块结构均未覆盖。如果现代宿主只给几个容易的题，核心结论仍由旧宿主决定 | 对已有资产的 B 类性价比高。让 Qwen2.5-VL 承担**主表**、匹配强基线与原生高分辨率，再据实限定泛化范围 |
| **C　Qwen2.5-VL + InternVL3/3.5（或 OneVision）** | 同时代两种视觉打包方式间复验，特别适合阅读、定位和跨块细节 | 需控制像素和 tile 上限。初代 OneVision 的 AnyRes 可增加切块差异；OneVision-1.5 也走原生动态格，不能沿用同一句异构理由 | 已有 Qwen2.5 训练管线时优先。要对齐 UniPruneBench 选 InternVL3，要对接较新的研究可选 3.5 |
| **D　Qwen3-VL + InternVL3.5 + 可选 LLaVA-1.5** | 同时覆盖 DeepStack 动态网格、切块 pixel shuffle，以及旧方法精确复现 | 两个 8B 的文本骨干可同源于 Qwen3，对“独立语言模型家族”外推仍有限。对混合状态 KV 的论断另需该类宿主 | 面向开放式免训方法优先。训练型第三宿主只承担一个预先定义的问题，别稀释前两宿主的匹配对照 |

**给你的频域/块 DCT 路线。** Fourier 作者发布的 Qwen2.5-VL 结果是 3B。若现有成果也基于该 checkpoint，可把 3B 留给块大小、频带、压缩位置的密集消融。补主表时优先在同代 7B 复验，再做 InternVL3.5-8B 的局部迁移。若总预算只能容纳两个训练 checkpoint，且主张是跨接口，则直接采用 7B + 异构 8B，省掉小模型整套消融；若主张是小模型部署，则保留 3B + 7B，并明确结论限于这一家族。各选择分别对应一个可检验的问题。[Fourier，ECCV 2026 作者 v3](https://arxiv.org/pdf/2508.06038v3) · [固定抽样中的 IF-Prune、FocusUI、EchoPrune](STRATIFIED-CHECK.md)

在 20%、40%、60% 保留率上，主宿主建议至少并列原始 dense、同数据同步数适配的 dense、匹配输出槽数的空间池化/块聚合与拟议频域方案。若方法卖点是频率选择，再加同算子去掉频率选择的消融。第二宿主可先固定两个预算和三类任务：通用 VQA、小字 OCR、数值/空间定位。预先选公开数据，报告 dense 和压缩后绝对分、配对修复/回退、实际 token 数和端到端首 token 时间；工业仪表读数用来解释公开任务观察到的失效类型。以上为实验设计建议。CAPT 的同训练研究在两种宿主上把数据收益与压缩适配收益拆开，也展示了 LLM 阶段与端到端加速可以相差很大。[CAPT，2026，§3–5](https://arxiv.org/html/2610.33688v1#S3)

## 模块 5　证据边界与自查

- **时间与范围。** 截点为台北时间 2026-12-03，12 月余下日期及 2027 各会最终取舍仍未发生。本报告按会议届次和 arXiv 首发日期分别记账。论文表支持“实际使用”；2027 风险判断和预算建议均为 workspace-inference。
- **评审可见性。** ICLR 2025/26 有可以回读的官方原始 note 快照，本次严格口径为 8 拒稿、2 撤稿。NeurIPS 2025/26 的录用身份可通过官方会场核对；部分评审与答辩仅由带原始定位的逐字转载恢复，单列为扩展证据。两个 NeurIPS 2026 拒稿候选未查到可核的官方评审链。NeurIPS 2025 拒稿也缺足以构造代表性分母的公开记录。CVPR、ICCV、ECCV、ICML 的论文主表可核，本次未取得可作这些会议拒稿或 rebuttal 整体分母的公开记录。撤稿原因、未公开 AC 意见和在审决定均保留未知。[评审来源说明](REVIEW-EVIDENCE.md) · [NeurIPS 2026 主会手册](https://neurips.cc/Conferences/2026/MainTrackHandbook)
- **复核与纠错。** iLLaVA 的 InternVL2.5 最初仅由部署图命中；重新读会议版 p.8 Table 3，确认 InternVL2.5-8B、初代 OneVision-7B、MiniCPM-V2.6-8B 都有作者方法行，已回填计数。Braco 的 Qwen2.5 文本骨干与答辩新增的 InternVL3.5 分开记录。TASM 主表中的 Llama-3.2-Vision 与 MiniCPM 是 dense 对照，作者方法所在的 Qwen2-VL 行才计主宿主。[iLLaVA，ICLR 2026，p.8](https://proceedings.iclr.cc/paper_files/paper/2026/file/77c87a15bbf0aad017c53995b832cf84-Paper-Conference.pdf#page=8) · [统计明细](PAPER-CENSUS.md) · [四会抽查](STRATIFIED-CHECK.md)
- **工程证据。** 论文及评审为 Tier 1，接口和 adapter 为 Tier 2 只读核查。本次未加载模型、运行 benchmark 或复现作者结果。报告中“实测”指论文作者在指定宿主上的实验；本项目的执行里程碑为 not-run。[静态工程核查](INTERFACES.md)
