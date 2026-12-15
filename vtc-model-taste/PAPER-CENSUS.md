# VTC 论文实际评测模型盘点

截至 2026-12-03，Tier 1。在一手核验的六会方法样本中，**21/22** 使用 LLaVA 系架构，**18/22** 包含 LLaVA-1.5 或其重训模板，**10/22** 使用原生 Qwen-VL 系，**3/22** 使用 InternVL 系。近代 Qwen 在 2026 六会的实测可定位到 TwinPrune 正文图和 VLM-Pruner、Hi-Lo Prune 的正式补充表，分子分别来自不同实验范围。2026 下半年首次出现于 arXiv 且未纳入六会的 7 篇可见性切片里，**6/7** 用到任一 LLaVA、**6/7** 用到任一 Qwen-VL、**3/7** 用到 Qwen3-VL 或 Qwen3.5。两个分母以不同目的构造，无法量化整个领域的迁移速度。

## 统计口径与证据

- 六会指 CVPR、ICCV、ECCV、ICLR、ICML、NeurIPS，2024–2026 按正式出版或公开录用届次。ICCV 取 2025 届，ECCV 取 2024/2026 届。经典种子、六会官方题录及本地一手 PDF 优先核验。通过官方站点、arXiv 和引用链扩展。检索用 `visual token` / `vision token` 配合 `pruning` / `compression` / `merging`，另按 `Qwen3-VL`、`Qwen3.5`、`InternVL3.5`、`Gemma` 和既有方法名补查。MLLM 的本地索引只用于召回，证据列以一手论文为准。
- A 为冻结宿主上实时剪枝或合并，A* 表示外加数据校准且不更新模型权重。B 为主要设置要训练或适配压缩接口、剪枝器或宿主的论文，允许同篇存在无训练分支。C 为系统 benchmark 或诊断。A* 可从 A 的分母单独扣除。训练属性依据作者自有实验路径，比较表里的第三方方法不参与分类。
- 每篇论文对每代模型至多计一次，尺寸、预算、任务、预印本版数和重复图表均不增加票数。一篇可命中数个家族。正文列收录作者自己的方法或诊断在该宿主上给出的定量表/图，附录列收录其额外实测家族。只报模型配置、相关工作、外部 baseline，或以该语言模型担任评分者、数据生成者、提议者，不计模型命中。视频适配可入样，只有原始视频宿主确实参与压缩才计视频家族。模型实例名缺失时保留表中代际。
- 在训练型论文里，LLaVA-1.5 架构模板和已加载的冻结官方 checkpoint 都可被计为 L15，并在证据列写清。Qwen 仅指原生多模态系统。只有 Qwen 文本模型、替换语言骨干、借用数据，或改用 AnyRes-style 预处理均不改变原 VLM 家族。MGM 指 Mini-Gemini，MCPM 指 MiniCPM-V，GLM 指 GLM-4.6V-Flash，G4 指 Gemma 4。LV 是系列汇总栏，涵盖 Video-LLaVA、LLaVA-NeXT-Video 和 LLaVA-Video 三种宿主，具体模型依各行记录。LO 单列 OneVision。
- 32 篇为有意覆盖经典命名论文及晚近多模型论文的核验样本。2026H2 切片按 7 月 1 日至 12 月 3 日首次提交 arXiv，含其他会场与预印本，已归入六会的工作去重。窗口为部分年度，按日期无法覆盖未公开论文。2026 较新模型的定向补查也会抬高其可见性，年度行只描述样本。证据状态为 `partial`，核查范围是各行所列实验、作者版本及身份来源。所有票均可追到 `primary-paper` 的定量实验；汇总计数属于 `workspace-inference`。

模型代号依次为 L15（LLaVA-1.5）、LN（LLaVA-NeXT/1.6）、LO（OneVision）、LV（视频 LLaVA 分支）；Q1（Qwen-VL/Chat）、Q2（Qwen2-VL）、Q25（Qwen2.5-VL）、Q3（Qwen3-VL）、Q35（Qwen3.5 多模态）；I2、I25、I3、I35（InternVL 2、2.5、3、3.5）。

## 逐篇登记

| ID | 届次或窗口 | 层 | 工作 | 正文命中 | 仅附录新增家族 | 实测模型、版本与定位 |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | ECCV 2024 | A | FastV | `L15 LV Q1` | — | **LLaVA-1.5-7B/13B、Qwen-VL-Chat-7B**（PDF p.10 Tab.1），**Video-LLaVA**（p.13 Tab.6）；冻结模型上的压缩评测。 [ECCV 2024 论文](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10478.pdf#page=10) |
| 02 | CVPR 2025 | A | DivPrune | `L15 LN LV` | — | **LLaVA-1.5-7B/13B、LLaVA-NeXT-7B（1.6 Vicuna）、LLaVA-NeXT-Video-7B-DPO**（PDF p.4 §4.1，p.6 Tab.1、p.7 Tab.2）；原作的压缩宿主均来自 LLaVA 系列。 [CVPR 2025 论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Alvar_DivPrune_Diversity-based_Visual_Token_Pruning_for_Large_Multimodal_Models_CVPR_2025_paper.pdf#page=4) |
| 03 | CVPR 2025 | A | VisionZip | `L15 LN LV MGM` | — | 免训自有结果为 **LLaVA-1.5-7B、LLaVA-NeXT-7B、Video-LLaVA**（PDF pp.5–6 Tab.1–3）；附录确认 **LLaVA-1.5-13B**（补充 PDF p.3 Tab.10），另有 **LLaVA-NeXT-13B**（p.5 Tab.14）。主文 pp.5–6 另有标 ‡ 的投影微调行，免训与适配结果并列。正文 p.7 Fig.4 实测 **Mini-Gemini**，补充 p.6 Tab.15 确认为 7B 并给出免训与投影适配行。 [CVPR 2025 论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.pdf#page=6) · [补充 PDF](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yang_VisionZip_Longer_is_CVPR_2025_supplemental.pdf) |
| 04 | ICML 2025 | A | SparseVLM | `L15 LV Q2` | `MGM` | 作者录用后 v4 §4.1–4.2 Tabs.1–3 为 **LLaVA-1.5、Qwen2-VL、Video-LLaVA**；App.B 列出 LLaVA-1.5-7B/13B，App.C Fig.9 另外在 **Mini-Gemini** 上实测。Qwen2-VL 的主表标题到代际，暂不推填参数规模。 [ICML 2025 题录](https://proceedings.mlr.press/v267/zhang25s.html) · [作者 v4 §4](https://arxiv.org/html/2410.04417v4#S4) · [作者 v4 补充](https://arxiv.org/html/2410.04417v4#A3) |
| 05 | ICCV 2025 | A | AIM | `L15 LO` | — | **LLaVA-OneVision-7B**（视频，PDF p.5 Tabs.1–2）和 **LLaVA-1.5-7B**（图像，p.6 Tab.3）。OneVision 使用 Qwen2 语言组件，该实验的宿主计为 OneVision。 [ICCV 2025 论文](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhong_AIM_Adaptive_Inference_of_Multi-Modal_LLMs_via_Token_Merging_and_ICCV_2025_paper.pdf#page=5) |
| 06 | ICCV 2025 | A* | VFlowOpt | `LN LO Q2` | — | **LLaVA-OneVision-7B、LLaVA-NeXT-7B、Qwen2-VL-7B**（PDF pp.6–7 Tabs.1–4，后者为 Tab.3）。它固定宿主权重，针对各宿主从 30 个无标注样本优化剪枝策略，列为 A*。 [ICCV 2025 论文](https://openaccess.thecvf.com/content/ICCV2025/papers/Yang_VFlowOpt_A_Token_Pruning_Framework_for_LMMs_with_Visual_Information_ICCV_2025_paper.pdf#page=6) · [作者 v2 §4](https://arxiv.org/html/2508.05211v2#S4) |
| 07 | NeurIPS 2025 | A | CDPruner | `L15 LN LV Q25` | — | **LLaVA-1.5-7B、LLaVA-NeXT-7B、LLaVA-Video-7B、Qwen2.5-VL-7B**（PDF pp.6–9，Tabs.1–4）。 [NeurIPS 2025 论文](https://proceedings.neurips.cc/paper_files/paper/2025/file/2433fec2144ccf5fea1c9c5ebdbc3924-Paper-Conference.pdf#page=6) |
| 08 | ICLR 2026 | A | iLLaVA | `LO Q25 I25 MCPM` | — | **Qwen2.5-VL-7B**（PDF pp.6–7 Tabs.1–2，图像与视频）；p.8 §4.5 Tab.3 还实测 **LLaVA-OneVision-7B、InternVL2.5-8B、MiniCPM-V2.6-8B**。p.7 Fig.3 另含 iLLaVA 应用于 **InternVL2.5-26B** 的量化部署对照，图中的 InternVL2.5-8B 与 Qwen2.5-VL-3B 是原模型对照。 [ICLR 2026 论文 Tab.3](https://proceedings.iclr.cc/paper_files/paper/2026/file/77c87a15bbf0aad017c53995b832cf84-Paper-Conference.pdf#page=8) |
| 09 | CVPR 2026 | A | TransPrune | `L15 LN Q25` | — | **LLaVA-1.5-7B、LLaVA-NeXT-7B、Qwen2.5-VL-7B**（作者 v2 §4 Tabs.1–3，最后一个为 Tab.3）；CVF 正式页也明确三代宿主。 [CVPR 2026 题录](https://openaccess.thecvf.com/content/CVPR2026/html/Li_TransPrune_Token_Transition_Pruning_for_Efficient_Large_Vision-Language_Model_CVPR_2026_paper.html) · [作者 v2 §4](https://arxiv.org/html/2507.20630v2#S4) |
| 10 | NeurIPS 2024 | B | MQT | `L15` | — | **MQT-LLaVA** 以 **LLaVA-1.5/Vicuna-v1.5-7B** 为架构模板，训练 query transformer 与语言骨干（PDF pp.4–5 §4.1/Tab.1）。Qwen-VL(-Chat) 出现于外部对照行。 [NeurIPS 2024 论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/59c147c7d4fdb732daea3064eab949bf-Paper-Conference.pdf#page=5) |
| 11 | ICLR 2025 | B | M³ | `L15 LN` | — | 训练压缩版 **LLaVA-1.5-7B 与 LLaVA-NeXT**（PDF pp.6–7 Tabs.1–3）。Qwen-VL/Chat 是 Tab.1 外部基线。 [ICLR 2025 camera-ready](https://openreview.net/pdf?id=ii17KMFtmI#page=6) |
| 12 | ICLR 2025 | B | LLaVA-Mini | `L15` | — | **LLaVA-Mini/Vicuna-7B**、同架构的 HD 版和 **LLaMA-3.1-8B-Instruct** 语言骨干变体（PDF p.7 设置与 Tab.1）；视频也是作者的 Mini 模型（pp.7–8 Tabs.2–5）。以 LLaVA-1.5 架构模板入账。正文中分析的 LLaVA-1.6/Mistral、LLaVA-NeXT 与外部基线 Qwen-VL 不作为 Mini 压缩宿主。 [ICLR 2025 论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/8400a2ec9ba85bfdb41eb2a584c0876d-Paper-Conference.pdf#page=7) |
| 13 | ICCV 2025 | B | LLaVA-PruMerge | `L15 LV` | — | **LLaVA-1.5-7B/13B** 的正式主表采用 LoRA 一轮（PDF p.6 Tab.1），**Video-LLaVA-7B** 插入时免训（p.7 Tab.3）。按图像主路径列 B。Qwen-VL/Chat 是外部对照。 [ICCV 2025 论文](https://www.openaccess.thecvf.com/content/ICCV2025/papers/Shang_LLaVA-PruMerge_Adaptive_Token_Reduction_for_Efficient_Large_Multimodal_Models_ICCV_2025_paper.pdf#page=6) |
| 14 | CVPR 2025 | B | PyramidDrop | `L15 LN LV` | — | **LLaVA-1.5-7B、LLaVA-NeXT-7B、Video-LLaVA**（PDF pp.5–6 §4/Tabs.1–3）。论文同时研究训练加速、训练后推理和直接推理，归类依据是带 PyramidDrop 训练的图像主表。 [CVPR 2025 论文《Conical Visual Concentration》](https://openaccess.thecvf.com/content/CVPR2025/papers/Xing_Conical_Visual_Concentration_for_Efficient_Large_Vision-Language_Models_CVPR_2025_paper.pdf#page=6) |
| 15 | ICLR 2026 | B | LearnPruner | `L15 LN` | — | **LLaVA-v1.5-7B 与 LLaVA-NeXT-7B**（PDF pp.7–8 Tabs.1–2）；保持宿主冻结也要训练附加剪枝器。 [ICLR 2026 论文 Tab.1](https://openreview.net/pdf?id=Dxb6gBJHby#page=7) · [Tab.2](https://openreview.net/pdf?id=Dxb6gBJHby#page=8) |
| 16 | CVPR 2026 | B | HTC-VLM | `L15` | — | **LLaVA-1.5/Vicuna-7B**，正式主结果 PDF pp.5–7 §5/Tabs.1–2，骨干设置可与作者 v2 §6.2 对读。扩充稿 v2 §6.6 另评 **Qwen-VL-Chat 与 LLaVA-NeXT**，在下文做版本敏感性检查。 [CVPR 2026 论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_Hybrid_Token_Compression_for_Vision-Language_Models_CVPR_2026_paper.pdf#page=6) · [2026-08-11 扩充稿 v2](https://arxiv.org/html/2512.08240v2) |
| 17 | ECCV 2026 | B | Fourier | `L15 Q2 Q25` | — | **LLaVA-v1.5-7B/13B、原生 Qwen2-VL-2B、原生 Qwen2.5-VL-3B**。本地论文 PDF pp.10–12 Tabs.2–4、p.14 Tab.6；按相同意图对不同 VLM 分别适配。DCT 开销与可训练性是两列，主结果使用经过适配的模型。“Fourier-VLM”和“Fourier Compressor”作为同一工作。 [ECCV 2026 Springer 正式章](https://link.springer.com/chapter/10.1007/978-3-032-37035-8_16) · [作者 v3](https://arxiv.org/pdf/2508.06038v3) |
| 18 | NeurIPS 2026 | B | Braco | `L15` | — | **LLaVA-1.5-7B**（作者 v2 PDF pp.7–8 Tab.1/§4）；扩展到 **AnyRes-style** 图像管线及 **Qwen2.5-3B 语言骨干**（p.21 Tab.8）。目前的模型身份支持 LLaVA 式高分输入和语言骨干替换，表中这两条超出已核实的原生 LLaVA-NeXT 和 Qwen2.5-VL 模型命中口径。 [NeurIPS 2026 官方目录](https://neurips.cc/virtual/2026/poster/151663) · [作者 v2](https://arxiv.org/pdf/2609.35232v2#page=7) |
| 19 | NeurIPS 2026 | B | ViCO | `I35` | — | **InternVL3.5-4B/8B/14B/30B-MoE/38B/241B-MoE**（作者 v2 PDF pp.5–6 §4.2 Tabs.1–2），附录增加 **1B/2B**（p.11 Tabs.5–6）；一致性适配和路由训练。 [NeurIPS 2026 官方目录](https://neurips.cc/virtual/2026/poster/150712) · [作者 v2](https://arxiv.org/pdf/2510.12793v2#page=5) |
| 20 | CVPR 2026 | C | Information Horizon | `L15 Q25` | — | **LLaVA-1.5-7B、Qwen2.5-VL-7B**（作者 v2 §4.4/5.1 Fig.9/Tabs.1–2）。论文主问题是层深、任务与模型对随机剪枝的敏感性，也实测将随机剪枝接到既有方法后的压缩结果。 [CVPR 2026 题录](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_When_Token_Pruning_is_Worse_than_Random_Understanding_Visual_Token_CVPR_2026_paper.html) · [作者 v2](https://arxiv.org/html/2512.07580v2) |
| 24 | NeurIPS 2026 | A | TwinPrune | `L15 Q3 I35` | — | 2026-10-13 arXiv 首发，作者 v2。按官方目录归入六会。**InternVL3.5-8B** 的预填充与解码主表（PDF pp.7–9 Tabs.2–3）；正文 Fig.4 还实测 **LLaVA-1.5-7B、Qwen3-VL-4B、InternVL3.5-38B** 的 decode KV 驱逐，§4.1 总共列出 InternVL3.5-2B/4B/8B/38B 和 Qwen3-VL-2B/4B（含跨规模/附录条件）。这些模型的证据覆盖范围不同。 [NeurIPS 2026 官方目录](https://neurips.cc/virtual/2026/poster/151130) · [v2 原论文](https://arxiv.org/pdf/2610.17530v2#page=8) |
| 31 | CVPR 2026 | A | VLM-Pruner | `L15 LN LV Q2` | `Q3` | **LLaVA-1.5-7B/13B、LLaVA-NeXT-7B、Qwen2-VL-7B-Instruct、LLaVA-Video-7B**（作者 v4 §4 Tabs.1–4）。正式补充 PDF p.1 Tab.7 在 **Qwen3-VL-4B-Instruct** 上实测。 [CVPR 2026 题录](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_VLM-Pruner_Buffering_for_Spatial_Sparsity_in_an_Efficient_VLM_Centrifugal_CVPR_2026_paper.html) · [作者 v4](https://arxiv.org/html/2512.02700v4#S4) · [正式补充 Tab.7](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_VLM-Pruner_Buffering_for_CVPR_2026_supplemental.pdf#page=1) |
| 32 | CVPR 2026 | A | Hi-Lo Prune | — | `LV Q3` | 正式补充 PDF p.2 Tabs.7–8 实测 **Video-LLaVA-7B 和 Qwen3-VL-8B**。补充 p.1 列 **Qwen2-VL-2B、Qwen2.5-VL-7B** 的实验设置，正式摘要也报告跨三代评估。本轮读取的结果表为补充版本，已计量化结果的两个模型，其余两代保留为待主表核验。 [CVPR 2026 题录](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_Hi-Lo_Prune_Look_at_What_Youll_Lose_before_Pruning_with_CVPR_2026_paper.html) · [正式补充 Tabs.7–8](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Sun_Hi-Lo_Prune_Look_CVPR_2026_supplemental.pdf#page=2) |
| 21 | 2025 窗外 | B | InternVL-X | `I2` | — | **InternVL2 系架构**的自训 **InternVL-X/X-HD**，InternLM2-1.8B 与 InternLM2.5-7B 语言骨干（PDF p.6 Tab.1 与训练设置）。LLaVA-1.5/NeXT 出现在数据参考及基线，Qwen-VL 为基线。2025-03-27 预印本 v1，本轮未建立六会录用身份。 [原论文 v1](https://arxiv.org/pdf/2503.21307v1#page=6) |
| 22 | ACM MM 2026 · 六会外 | C | UniPruneBench | `L15 Q25 I3` | — | 主表 **LLaVA-v1.5-7B、InternVL3-8B、Qwen2.5-VL-7B**（v2 §3.3/§4 Tabs.1–3）；**InternVL3-1B** 在正文规模图与 App.B 表，**Qwen2.5-VL-3B** 在附录（PDF pp.15–16 Tabs.6–7）。三家族五模型来自同一个 benchmark。2025 年预印本 v2；ICLR 2026 对应投稿已撤回，此后列入 ACM Multimedia 2026 正式日程 Poster-Wa-F7，作为六会外 benchmark 单列。[ICLR 论坛](https://openreview.net/forum?id=Vu7iQO3f9u) · [官方状态快照](../knowledge/venue-analysis/iccv-2027/data/negative-decisions.jsonl) · [ACM MM 2026 会议日程 p.44](https://2026.acmmm.org/site/ACMMM2026_Full_Programme.pdf#page=44)。 [v2 全文](https://arxiv.org/html/2511.02650v2#S4) · [ICLR 在审稿](https://openreview.net/pdf/822660c3762affd89fd17438f3f2a545444d4cea.pdf#page=1) |
| 23 | 2026H2 | A | CoRePrune | `L15 LN LV Q35 I35 GLM` | — | 2026-09-22 v1。**LLaVA-1.5-7B、Qwen3.5-9B、LLaVA-1.6-7B、InternVL3.5-8B、LLaVA-Video-7B-Qwen2**（PDF p.8 Tabs.I–III，p.12 App.A 给全名）。**GLM-4.6V-Flash** 仅在 p.9 Tab.V 的裁剪时间表对照上实测，未覆盖五个主评估模型的整套预算和基准。 [v1 原论文](https://arxiv.org/pdf/2609.26484v1#page=8) |
| 25 | 2026H2 | A* | QCPruner | `L15 LN LV Q25` | — | 2026-09-17 v1。**LLaVA-1.5-7B、LLaVA-NeXT-7B、LLaVA-Video-7B、Qwen2.5-VL-7B**（PDF pp.5–6 Tabs.1–2；全文补充过各任务细项与系数校准）。冻结权重，有在独立数据上选择的系数，列 A*。 [v1 原论文](https://arxiv.org/pdf/2609.19990v1#page=5) |
| 26 | 2026H2 | A | RI-Prune | `LO Q25 Q3` | — | 2026-11-04 v1，已列入 CIKM 2026 官方议程。**Qwen2.5-VL-7B-Instruct、LLaVA-OneVision-7B、Qwen3-VL-8B-Instruct**（§5.1、Tabs.1–3）。多图输入。 [官方议程](https://cikm2026.diag.uniroma1.it/cikm-program/program.html) · [v1 原论文](https://arxiv.org/html/2611.06047v1#S5) |
| 27 | 2026H2 | A | SinkPruner | `L15 Q25` | — | 2026-09-01 v1，另见 Findings of EMNLP 2026 正式题录。**LLaVA-1.5-7B、Qwen2.5-VL-7B**（§4.2–4.4 Tabs.1–4，视频仍用 Qwen2.5-VL；§D 实现设置）。 [v1 原论文](https://arxiv.org/html/2609.01004v1#S4) · [正式题录](https://aclanthology.org/2026.findings-emnlp.657/) |
| 28 | 2026H2 | A | BtsPruner | `L15 LN` | — | 2026-11-03 v1。**LLaVA-1.5-7B 和 LLaVA-NeXT-7B**（§4 Tabs.1–2），保留了以早期 LLaVA 家族为工作台的晚近反例。 [v1 原论文](https://arxiv.org/html/2611.04537v1#S4) |
| 29 | 2026H2 | B | VisCo | `L15 Q2` | — | 2026-07-14 首发，v2，作者标注 ACM MM 2026。**LLaVA-1.5-7B 与 Qwen2-VL-2B/7B**（PDF pp.4–5 Tabs.1–2），学习可压缩记忆 token；VisCo 和 InternVL 系的 ViCO 是两篇不同工作。 [v2 原论文](https://arxiv.org/pdf/2607.12756v2#page=5) · [arXiv 版本页](https://arxiv.org/abs/2607.12756v2) |
| 30 | 2026H2 | C | How Much Can We Prune? | `Q3 G4` | — | 2026-10-13 v1。**Qwen3-VL-4B-Instruct、Gemma 4 E4B-it**（PDF p.6 §3，p.7 Fig.2 的两种模型上的定量曲线，p.16 App.A 有模型 ID 与适配路径）。离线搜 token 子集作为上界近似，列 C。 [v1 原论文](https://arxiv.org/pdf/2610.23974v1#page=7) |

## 复算汇总

以下分子含附录新增家族。系列命中先在同论文内去重，因而可能小于左侧各代际之和。

| 分母 | 篇数 | L15 / LN / LO / LV | Q1 / Q2 / Q25 / Q3 / Q35 | I2 / I25 / I3 / I35 | MGM / MCPM / GLM / G4 | 任一 LLaVA / Qwen / InternVL |
| --- | ---: | --- | --- | --- | --- | --- |
| 六会 A（含 A*） | 12 | 9 / 6 / 3 / 7 | 1 / 3 / 3 / 3 / 0 | 0 / 1 / 0 / 1 | 2 / 1 / 0 / 0 | 12 / 9 / 2 |
| 六会 A（去 A*） | 11 | 9 / 5 / 2 / 7 | 1 / 2 / 3 / 3 / 0 | 0 / 1 / 0 / 1 | 2 / 1 / 0 / 0 | 11 / 8 / 2 |
| 六会 B | 10 | 9 / 3 / 0 / 2 | 0 / 1 / 1 / 0 / 0 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 | 9 / 1 / 1 |
| 六会方法合计 | 22 | 18 / 9 / 3 / 9 | 1 / 4 / 4 / 3 / 0 | 0 / 1 / 0 / 2 | 2 / 1 / 0 / 0 | 21 / 10 / 3 |
| 六会 2024 方法 | 2 | 2 / 0 / 0 / 1 | 1 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 2 / 1 / 0 |
| 六会 2025 方法 | 10 | 9 / 6 / 2 / 6 | 0 / 2 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 2 / 0 / 0 / 0 | 10 / 3 / 0 |
| 六会 2026 方法 | 10 | 7 / 3 / 1 / 2 | 0 / 2 / 3 / 3 / 0 | 0 / 1 / 0 / 2 | 0 / 1 / 0 / 0 | 9 / 6 / 3 |
| C benchmark/诊断（跨窗口） | 3 | 2 / 0 / 0 / 0 | 0 / 0 / 2 / 1 / 0 | 0 / 0 / 1 / 0 | 0 / 0 / 0 / 1 | 2 / 3 / 1 |
| 2026H2 方法（A/A*/B） | 6 | 5 / 3 / 1 / 2 | 0 / 1 / 3 / 1 / 1 | 0 / 0 / 0 / 1 | 0 / 0 / 1 / 0 | 6 / 5 / 1 |
| 2026H2 A（含 A*） | 5 | 4 / 3 / 1 / 2 | 0 / 0 / 3 / 1 / 1 | 0 / 0 / 0 / 1 | 0 / 0 / 1 / 0 | 5 / 4 / 1 |
| 2026H2 合计 | 7 | 5 / 3 / 1 / 2 | 0 / 1 / 3 / 2 / 1 | 0 / 0 / 0 / 1 | 0 / 0 / 1 / 1 | 6 / 6 / 1 |
| 所有登记 | 32 | 25 / 12 / 4 / 11 | 1 / 5 / 9 / 5 / 1 | 1 / 1 / 1 / 3 | 2 / 1 / 1 / 1 | 29 / 18 / 6 |

以下只计所核正文的结果表，即从正文列扣除 VisionZip 的 MGM 定量图、TwinPrune 的 L15/Q3 定量图，以及诊断类 How Much Can We Prune? 的两条正文曲线。该狭义口径对以曲线报告结论的研究不敏感，保留为交叉检查。未核正文表的 Hi-Lo Prune 在该口径下保留于分母，模型命中来自上一表。

| 分母 | 篇数 | L15 / LN / LO / LV | Q1 / Q2 / Q25 / Q3 / Q35 | I2 / I25 / I3 / I35 | MGM / MCPM / GLM / G4 | 任一 LLaVA / Qwen / InternVL |
| --- | ---: | --- | --- | --- | --- | --- |
| 六会 A（含 A*） | 12 | 8 / 6 / 3 / 6 | 1 / 3 / 3 / 0 / 0 | 0 / 1 / 0 / 1 | 0 / 1 / 0 / 0 | 10 / 7 / 2 |
| 六会 B | 10 | 9 / 3 / 0 / 2 | 0 / 1 / 1 / 0 / 0 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 | 9 / 1 / 1 |
| 六会方法合计 | 22 | 17 / 9 / 3 / 8 | 1 / 4 / 4 / 0 / 0 | 0 / 1 / 0 / 2 | 0 / 1 / 0 / 0 | 19 / 8 / 3 |
| 六会 2026 方法 | 10 | 6 / 3 / 1 / 1 | 0 / 2 / 3 / 0 / 0 | 0 / 1 / 0 / 2 | 0 / 1 / 0 / 0 | 7 / 4 / 3 |
| 2026H2 合计 | 7 | 5 / 3 / 1 / 2 | 0 / 1 / 3 / 1 / 1 | 0 / 0 / 0 / 1 | 0 / 0 / 1 / 0 | 6 / 5 / 1 |

- 六会逐年方法分母按会议届次划为 2、10、10 篇。六会 A 含校准共 12 篇，LLaVA 系 12/12，Qwen 系 9/12。扣除 VFlowOpt 后，分别为 11/11、8/11。B 有 10 篇，LLaVA 系 9/10，原生 Qwen 系 1/10，InternVL 系 1/10。加上作为诊断登记的 Information Horizon，六会宽口径为 23 篇，LLaVA 系 22/23，原生 Qwen 系 11/23，InternVL 系 3/23。UniPruneBench 的五个 checkpoint 属于同一篇 benchmark 的三个家族，原论文宿主统计仍逐篇按证据列。
- 版本敏感性。CVPR 版 HTC-VLM 的实验骨干以 LLaVA-1.5 入主列。若采用 8 月作者 v2 的扩充结果，新增其 Q1 与 LN 各一票，六会方法的 LLaVA 系仍为 21/22，原生 Qwen 系为 11/22，B 的原生 Qwen 为 2/10。 [HTC-VLM v2](https://arxiv.org/html/2512.08240v2)
- 2026H2 切片首次提交日期与正式录用身份分别核对。TwinPrune 在 NeurIPS 2026 官方目录，因此按六会去重。H2 剩余 7 篇共出现 2 篇 Qwen3-VL、1 篇 Qwen3.5。排除带其他会场身份的 RI-Prune、SinkPruner 和 VisCo 后，其余 4 篇的 Qwen3-VL/Qwen3.5 为 2/4，LLaVA 为 3/4。BtsPruner 提供晚近 LLaVA-only 的直接例子。
- 另外核到 CVPR 主会 QuietPrune 的官方摘要列 Qwen3-VL 和 InternVL3，正式 PDF 当次未能读到实验表，该篇在分母之外。其他会场的 GeoPrune 正式摘要列 Qwen3-VL、Qwen3.5。CoverPruner 主文 Tabs.1–3 实测 LLaVA-1.5、LLaVA-NeXT、Qwen2.5-VL。这些线索帮助定位样本外的选型。 [QuietPrune，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Gao_QuietPrune_Query-Guided_Early_Token_Pruning_for_Vision-Language_Models_CVPR_2026_paper.html) · [GeoPrune，Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1913/) · [CoverPruner，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.349/)

跨代一手例子包括 FastV 的 Qwen-VL-Chat、SparseVLM/VFlowOpt 的 Qwen2-VL、Fourier 的 Qwen2-VL/Qwen2.5-VL、CDPruner/TransPrune 的 Qwen2.5-VL 及 iLLaVA 的 InternVL2.5 与 MiniCPM-V2.6。ViCO 原生 InternVL3.5 和 Braco 的 Qwen2.5 文本骨干提供了两种不同的适配证据。现有样本支持保留 LLaVA-1.5 作历史对照，同时用真实 Qwen3-VL/Qwen3.5 新增跨代实验。模型适配难度和选型原因须结合模型结构、代码和训练协议另行论证。
