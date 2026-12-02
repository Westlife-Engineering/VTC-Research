# ICCV 审稿生态与学术 Taste 初步调研报告（面向 2027 VTC 投稿）

> **工作层级**：Tier 1（Venue Research & Taste Calibration）｜**调研日期**：2026-11-29  
> **目标会议**：**ICCV 2027**（香港 HKCEC，主会 2027-10-05 至 10-07，Workshops/Tutorials 10-03 至 10-04；截稿日官方尚未发布，按往届周期预计在 **2027 年 3 月初**，紧随 **CVPR 2027 放榜日 2027-02-25** 后约 1–2 周）  
> **关联文档**：[2026-vtc-landscape.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/2026-vtc-landscape.md) · [framework.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/framework.md) · [TASTE-FRAMEWORK.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/iccv-2027-taste/TASTE-FRAMEWORK.md) · [GPT-HANDOFF.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/iccv-2027-taste/GPT-HANDOFF.md)

> **证据边界声明**：
> 1. 本报告综合了公开论坛检索（Reddit、X/Twitter 与资深 CV 学者博客、中文学术社区知乎/小红书/科技媒体聚合、OpenReview 讨论）、CVF 官方公告与统计、以及本地只读 `MLLM` 2026 四会库（`N=473`）的交叉实证统计。
> 2. 经 `site:linux.do` 检索，**Linux.do 公开索引中未发现直接讨论 ICCV/CVPR 审稿偏好的帖子**（受平台以开发运维/AI 工具为主的定位及登录墙限制），本报告明确标为 `not-found`，不作编造。
> 3. 论坛检索返回的是**社区共识、审稿经验与假说来源**（标注 `community-discussion` / `secondary-relay`），**不等于经大样本验证的因果规律**；真正的定量实证交由 GPT 按 [GPT-HANDOFF.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/iccv-2027-taste/GPT-HANDOFF.md) 对 ICCV 2025 / ECCV 2026 / CVPR 2026 原文与 OpenReview 样本核验。

---

## 核心判断（先给结论）

1. **打破最大迷思**：中文圈流传甚广的“CVPR 重工程、ICCV 重深度理论、ECCV 重欧洲数学”在 2025–2027 年大模型/多模态时代**已严重夸大甚至失真**。ICCV 2025 启用约 **11,859 名审稿人**且强制全员审稿，与 CVPR 审稿池高度重叠，Reddit 上频繁出现 CVPR 拒稿转投 ICCV 撞上同一审稿人的案例。
2. **真正决定你 ICCV 2027 胜率的不是“ICCV vs CVPR 的玄学口味”，而是三个硬结构差异**：
   - **结构差异 ①（CV 阵营 vs ML 阵营的本质分化）**：CVPR/ICCV/ECCV 审稿人对“套壳 LLM、把视觉 token 当纯 1D 序列做启发式打分”极度反感，强偏好**视觉中心（Vision-Centric）问题、空间/几何/细粒度感知洞察、直击视觉失效的可视化证据**，以及干净独立的 `method` 贡献（本地 2026 四会实测：CVPR 纯 `method` 占比 **80.1%**，而 ICLR/ICML/NeurIPS 仅 **58%–62%**）。
   - **结构差异 ②（“CVPR 二战转投潮”推高实证底线）**：CVPR 2027 放榜日为 **2027-02-25**，距离 ICCV 2027 预计截稿日仅隔 1–2 周。你的首投稿件将直接与大批**经历过 CVPR 3 位审稿人拷打、补齐了基线与消融的“二战精修稿”**同台竞争，任何基线遗漏、老底座偷懒或系统测速缺口都会在初审直接出局。
   - **结构差异 ③（Findings 分流机制正在抬高主会“洞察门槛”）**：CVF 官方明确披露 **ICCV 先行试点了 Findings Track**（CVPR 2026 随后正式跟进），专门吸收“技术健全但创新偏增量”的论文。这意味着过去那种靠“没有致命硬伤 + 微弱涨点”混进主会的**“蟑螂论文（Cockroach Paper）”**空间被大幅压缩，主会（尤其是 Highlight / Oral）更看重**简洁而反直觉的洞察（Beauty/Insight）**。
3. **对 VTC 赛道的直接结论**：2025 年还能靠 LLaVA-1.5 免训练新打分指标中 ICCV Poster（如 *VisPruner*、*VFlowOpt*），到 **ICCV 2027 时这条路已接近死胡同**。真正贴合 ICCV 2027 高评价 Taste 的 VTC 路线是：**用极具视觉冲击力的失效诊断开篇 + 在现代原生分辨率/混合架构上解决真实视觉或系统瓶颈 + 方案简洁优雅、真机延迟与细粒度视觉任务（OCR/定位/高分辨率/多图/视频）闭环**。

---

## 一、官方硬事实：ICCV 2025 实情与 ICCV 2027 窗口

以下事实核查自 CVF 官网（`iccv.thecvf.com` / `thecvf.com`）、ICCV 2025 会议记录（`eventhosts.cc`）与 PaperCopilot / OpenAccept 统计（访问日期 `2026-11-29`）：

| 维度 | ICCV 2025（夏威夷，已闭幕） | CVPR 2026 / ECCV 2026（近邻对照） | ICCV 2027（香港，目标届） | 证据来源 |
| --- | --- | --- | --- | --- |
| **投稿与录用规模** | 有效投稿 **11,239**；录用 **~2,701**（部分统计为 2,698）；总录用率 **~24.0%** | CVPR 2026：16,092 投 / 4,090 中（**25.42%**）；ECCV 2026：10,473 投 / 2,883 中（**27.53%**） | 预计维持 12k–15k+ 竞争态势（`workspace-inference`） | `official-source` / `secondary-relay`（注：2,698 vs 2,701 微差交 GPT 核对 OpenAccess） |
| **顶层分层（Oral / Highlight）** | **Oral 64 篇（0.57% / 占录用 2.37%）**；**Highlight 263 篇（2.34% / 占录用 9.74%）** | 维持极高选择性 | 预计沿用 Oral / Highlight 分层 | `official-source`（`eventhosts.cc`；注意 PaperCopilot 网页抓取曾把 Oral 误标为 2,702，已排雷） |
| **评审体量与新政** | **6 PC、~510 AC、~11,859 Reviewer**；强制所有合格投稿作者审稿；个人投稿上限 25 篇；**严重失职/疑似 LLM 代审/逾期交审可触发审稿人本人投稿 Desk Reject** | ECCV 2026 引入显式 **Contribution Types**（算法/实证/数据集/理论），明令不得仅因未刷爆旧 SOTA 拒稿；CVPR 2026 正式推出 **Findings Track**（承接 **ICCV 试点**） | 预计延续强制审稿、反 LLM 代审与 Findings 分流机制 | `official-source`（`iccv.thecvf.com`, `thecvf.com`, `ecva.net`） |
| **截稿与转投窗口** | 2025-03 截稿，2025-06-25 放榜，2025-10-19–23 开会 | CVPR 2027 已于 **2026-11-16** 截稿，**2027-02-25** 放榜 | 主会 **2027-10-05–07**（HKCEC）；截稿日待官宣，预计 **2027 年 3 月初** | `official-source`（`thecvf.com`）与 `estimate`（截稿日） |

### ICCV 2025 全会主题分布（`scime.ai` 基于 2,701 篇录用论文统计，`secondary-relay`）
- **前五大方向占全会 75.8%**：**3D Vision（562 篇，20.8%）**、**Image Generation（439 篇，16.3%，+4.3 pts）**、**Video（416 篇，15.4%，+3.9 pts；其中 Video Generation 占 203 篇）**、**Vision-Language & Multimodal（411 篇，15.2%，+7.7 pts，增速第一；其中 MLLM 从 2023 年约 10 篇暴涨至 203 篇）**、**Detection & Segmentation（220 篇，8.1%）**。
- **直接证伪“ICCV 偏爱纯理论/纯语言”的硬数字**：`Architectures and Efficiency` 占 91 篇（3.4%）、纯 `LLMs` 仅 18 篇（0.7%）、`Learning Theory and Algorithms` 仅 **12 篇（0.4%）**、`Optimization` 仅 **6 篇（0.2%）**。

### ICCV 2025 最高奖项透出的“顶层学术审美”
- **Best Paper (Marr Prize)**：*Generating Physically Stable and Buildable Brick Structures from Text*（*BrickGPT*，CMU 朱俊彦团队等）——**物理世界可落地 + 结构约束 + 强视觉直观性**。
- **Best Student Paper**：*FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models*——**核心洞察简洁优雅（免反演）+ 视觉效果极度惊艳**。
- **Best Paper Honorable Mention**：*Spatially-Varying Autofocus*——**硬核计算成像/底层视觉**。
- **Best Student Paper Honorable Mention**：*RayZer: A Self-supervised Large View Synthesis Model*——**大规模自监督 3D 视图合成**。
- **MLLM 方向代表 Oral**：*Token Activation Map to Visually Explain Multimodal LLMs*（*TAM*）——**用因果过滤解决 MLLM 视觉 token 解释的冗余激活，视觉可解释性极强**。

> **观察（`workspace-inference`）**：没有一篇顶奖是靠“套壳 VLM + 复杂多模块堆叠 + 在老 VQA 榜上多涨 0.8 分”拿到的。ICCV 顶层审美高度一致地奖赏**物理/几何/视觉直觉强、核心机制干净、肉眼一眼能看懂为什么好**的工作。

---

## 二、跨平台权威论坛与学者讨论全览

### 2.1 Reddit（`r/MachineLearning`、`r/computervision`）——一线投稿者与审稿人的真实体感
- **共识 1：三大会学术含金量 1:1 等价，现实选会靠日历而非玄学**（`community-discussion`）。大量帖文指出 CVPR/ICCV/ECCV 审稿池高度重合，发哪个会主要取决于工作何时做完（11 月赶 CVPR，落榜或错过就滚到 3 月的 ICCV/ECCV）。
- **共识 2：CVPR → ICCV 撞见“同一审稿人”极其常见**（`community-discussion`）。有作者吐槽 CVPR 拒稿后认真修改重投 ICCV，仍收到疑似复制粘贴旧意见的评审，甚至无视上一轮 Rebuttal 已补的实验。启示：**改投或首投都必须把显眼漏洞修在正文醒目处，不能指望审稿人细读附录**。
- **共识 3：ICCV 2025 初审普遍偏严（Borderline Reject 拥堵）**（`community-discussion`）。2025 年 5 月出分帖中大量作者反馈初审均分偏低（社区估算集中在 ~2.8 / 偏谨慎负分），在 1 页严格限制的 Rebuttal 中能否精准补实验、打动 **AC（Area Chair）** 成为生死线；若三审出现分歧且无人“Champion（力挺）”，AC 在 24% 指标压力下大概率直接拒稿。
- **共识 4：对“VLM 套壳（Wrapper）”的审稿疲劳已爆发**（`community-discussion`）。Reddit 讨论普遍认为，把现成 VLM/MLLM 套到下游任务再加一点增量小技巧的“easy accept 时代已经结束”，如今审稿人见到此类文章动辄给 `incremental / just a wrapper`。

### 2.2 X (Twitter) 与资深 CV 学者 / PC / AC 公开论述——拆解顶层 Taste 的本质
- **Michael J. Black（马普所所长，*Novelty in Science. A guide for reviewers*）**（`primary-source` 博客/Medium）：
  - 点破 CV 审稿圈最大误区——**把“复杂性（Complexity）”误当成“新颖性（Novelty）”**。低水平审稿人常以“只是改了损失函数/方法太简单”拒稿，而顶级 AC 真正推崇的是**“美与简洁（Beauty & Simplicity）”**——一个微小、干净却别人没想到的机制改动带来显著突破，远胜强行堆砌三四个模块的繁杂 pipeline。
- **Bill Freeman（MIT/Google）与 Devi Parikh（*How to Write a Good CVPR Submission* / *Good Citizen* 系列）**（`primary-source` 教程/博文）：
  - 提出著名的 **“蟑螂论文（Cockroach Paper）”** 批判：没人真正喜欢或觉得有启发，但因为四平八稳找不到硬伤而侥幸存活的增量论文。近年 CVF 推动 **Contribution Types** 与 **Findings Track**，核心目标就是把“蟑螂论文”分流出去，把主会和 Highlight 留给有**胆识、清晰洞察与概念影响**的工作。
- **Aaron Hertzmann（Adobe / 原多伦多大学）**（`primary-source` 博客）：
  - 长期批评 CVPR/ICCV 大规模审稿的匹配噪声与“唯定量刷榜”倾向，同时指出视觉社区对自动化定量验证、严密基线对比的刚性要求远高于图形学社区。
- **AC 视角的共通法则**（`community-discussion` / AC 复盘博客）：
  - 打分表（Soundness / Contribution / Presentation）只是基线过滤，**真正救活边缘稿件或推举 Oral/Highlight 的是 AC 的“Research Taste”**——即你的论文能否在前两页（Abstract + Intro + Fig.1）让忙碌的 AC 一眼看到一个**让人记住的“Aha Spark”**。同时大量 AC 复盘指出，Rebuttal 后审稿人真正深度讨论的比例远低于作者想象，因此**初稿的清晰度与第一印象决定 80% 命运**。

### 2.3 中文学术社区（知乎、小红书、量子位/科技媒体聚合）
- **传统刻板印象 vs 当代现实修正**（`community-discussion`）：
  - 传统帖子仍常总结：CVPR 偏工业界/大模型应用与极限 SOTA；ICCV 偏精炼、高门槛、看重 Story 与 Insight；ECCV 偏欧洲学院派/数学与几何。
  - **但近两届（ICCV 2025 / CVPR 2026）一线体验帖明显转向现实主义**：吐槽重心集中在 **ICCV 2025 “全员审稿”引发的评审质量方差**、疑似 LLM 生成的“薛定谔审稿意见”、1–6 分制下 **3.67–4.0 分成为最惨烈生死线**（有社区统计称初审均分 >4.0 仅约 4%，>3.67 约 36%，`secondary-relay` 待核），以及“纯刷点无洞察越来越难过、二战三战成常态”。
- **关于 Linux.do 的核查说明**：
  - 经 `site:linux.do` 定向检索（`ICCV`、`CVPR`、`顶会`、`审稿`），公开索引结果为空（`not-found`）。该社区主阵地在开发工具、LLM 部署与极客交流，并非 CV 顶会审稿讨论主阵地；如你在站内登录态下看过特定经验贴，可手动补充进后续审计，本报告不凭空推断。

### 2.4 OpenReview 与 CVF 针对 VTC（Visual Token Compression）的专项审稿痛点
结合 OpenReview 公开 VTC 投稿讨论（如 *ReCo*、*InfoPrune*、*D2Pruner*、*MoB* 等审稿脉络）及 ICCV 2025 / CVPR 2026 / ECCV 2026 录用轨迹，审稿人对 VTC 论文的**四大高频拒稿/压分痛点**已非常清晰（`community-discussion` + `primary-paper`）：
1. **“又一个 FastV 换皮打分器”（Incremental Scoring Swap）**：只换一个注意力/距离/图指标做免训练剪枝，精度-压缩比曲线仅微弱领先 FastV / VisionZip / DivPrune，被直接判增量。
2. **“LLaVA-1.5 576-token 基准已饱和”**：只测老旧固定分辨率 576-token 底座（LLaVA-1.5）+ 传统 VQA（GQA/MME/POPE），审稿人普遍追问能否泛化到 **动态原生分辨率底座（Qwen2.5-VL / Qwen3-VL / InternVL3）**、高分辨率 OCR/文档、长视频或多图场景。
3. **“理论 FLOPs 与真机延迟脱节”**：稀疏索引、动态路由或需提取 $N \times N$ 注意力矩阵（**不兼容 FlashAttention**）导致“token 砍了 75%，Prefill/TTFT 真机几乎没变快甚至变慢”，审稿人现在频繁硬性索要 A100/H100 真实延迟与 KV 显存。
4. **“只看平均分、无视细粒度视觉退化与校准崩塌”**：审稿人越来越关注剪枝对**空间定位、小字 OCR、物体计数、模型置信度校准（ECE）和幻觉**的隐性伤害。

---

## 三、本地实证基线：从 `MLLM` 2026 四会（N=473）看 CV 顶会 vs ML 顶会的真实 VTC Taste 差异

在等 GPT 补全 **ICCV 2025 + ECCV 2026** 全量卡片前，我们直接对本地只读 [papers.jsonl](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/data/papers.jsonl)（`N=473`）做了跨会议只读统计（`local-measurement`，口径完全对齐 `framework.md`），立即暴露出 **CV 阵营（以 CVPR 2026 为锚）与 ML 阵营（ICLR / ICML / NeurIPS 2026）** 在 VTC 上的显著 Taste 分化：

| 指标维度 | CVPR 2026 (`n=156`, 狭义 `71`) | ICLR 2026 (`n=86`, 狭义 `39`) | ICML 2026 (`n=98`, 狭义 `33`) | NeurIPS 2026 (`n=133`, 狭义 `53`) | 信号解读（待 GPT 用 ICCV 2025 / ECCV 2026 交叉检验） |
| --- | :---: | :---: | :---: | :---: | --- |
| **纯 `method` 占比**（vs `mixed` 混合诊断） | **80.1%** vs 15.4% | 59.3% vs 31.4% | 58.2% vs 34.7% | 61.7% vs 36.1% | **最强分化信号**：CV 顶会压倒性偏爱落地清晰的方法论；纯诊断/分析占比极低（1.3%），诊断必须落到强方法上 |
| **狭义压缩位置：`vision_encoder`** | **14.1%** | 5.1% | 15.2% | 9.4% | CV 阵营明显更关注视觉前端（ViT / 编码侧）而非纯语言侧 |
| **狭义压缩位置：`kv_cache`** | **5.6%**（最低） | 7.7% | **15.2%** | **11.3%** | 纯 LLM KV Cache 压缩更吃 ML 顶会（ICML/NeurIPS）口味；投 CV 顶会必须绑定视觉结构/高分/多图特性 |
| **狭义训练模式：`training_free` / `compressor_training`** | 32.4% / **35.2%** | 35.9% / 15.4% | **45.5%** / 21.2% | 22.6% / 32.1% | CVPR 高度接纳轻量/专用压缩器训练（35.2%）与免训并重；狭义 `rl_or_post_training` 在 CVPR 仅 **1.4%** |
| **狭义任务覆盖：`Video` / `OCR-Doc` / `Grounding`** | **49.3%** / 36.6% / 36.6% | 43.6% / **48.7%** / 30.8% | 42.4% / 39.4% / 33.3% | 39.6% / 28.3% / **47.2%** | CV 阵营对视频与高密视觉任务期待最高；**注意此为多选口径**，拆成单选后 CVPR 狭义 VTC 中**纯图像/非视频占 50.7%（36/71）**、**图像+视频双测占 32.4%（23/71）**、**纯视频仅占 16.9%（12/71）**（全池 156 篇中纯图 64.1%、双测 20.5%、纯视频 15.4%；因 `MLLM` 建库偏图像视角，全会无偏比例交 GPT WP1 核实） |
| **系统账：`compressor_overhead` / `throughput_batch`** | 60.6% / 9.9% | 89.7% / 5.1% | 81.8% / 12.1% | 86.8% / 9.4% | 过去 CV 顶会写压缩器自身开销比例低于 ML 会（60.6% vs 82–90%），**补齐真实端到端系统账是强差异化加分项** |

### ICCV 2025 & ECCV 2026 已检出的 VTC 录用样本初窥（`screened`，全量交 GPT 补齐）
- **ICCV 2025（CVF OpenAccess 已检出代表作）**：
  - *VisPruner*（**已核实为 Poster，非 Highlight**）：批驳文本-视觉注意力偏置，改用纯视觉线索 + 相似度剪枝。
  - *Feather the Throttle (FEATHER)*：揭示早层剪枝系统性误杀图像上半部分 token、重创视觉定位任务，提出早期均匀采样多阶段剪枝——**典型“视觉空间失效诊断 + 简洁修复”ICCV 味**。
  - *VFlowOpt*（视觉信息流熵图 + 回收机制）、*LLaVA-PruMerge*、*AIM*（前置合并+层内剪枝）、*ShortV*（冻结无效层视觉 token 更新）、*V2PE*（可变视觉位置编码解决多模态长上下文）、*FrameFusion* / *STTM*（四叉树多粒度时空合并）/ *DyTo* / *KVTP*（长视频压缩）、*FOLDER*、*Visual Token Compression Enhances Model Robustness*（压缩增强鲁棒性/抗越狱）。
- **ECCV 2026（已检出代表作，标示 2026 视觉顶会最新水位）**：
  - *ToDRE*（多样性 + 信息迁移）、*CLSE*（跨层频谱演化引导剪枝）、*PriorTR*（空 token 探针消除模型先验偏置）、*CoverPrune*（3D VLM 最优传输覆盖率剪枝）、*ParVTS*（主体/非主体并行调度）。

---

## 四、对 `2026-vtc-landscape.md` 六大候选方向的“ICCV 2027 Taste 初步体检”（供 GPT 实证校准）

> 以下为基于本轮论坛与初样调研的**先验判断（`workspace-inference`）**，最终结论须经 GPT 完成 [GPT-HANDOFF.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/iccv-2027-taste/GPT-HANDOFF.md) 的 WP1–WP5 量化验证后修正。

| `2026-vtc-landscape.md` 候选方向 | 初判 ICCV 2027 契合度 | 为什么贴合 / 不贴合 ICCV Taste | 若投 ICCV 2027 必须补强的“视觉叙事与实验防线” |
| --- | :---: | --- | --- |
| **T1 · 方向 1：特征级粗压缩 × 特征空间按需展开（免重跑 ViT）** | **★★★★★（最契合，冲 Highlight/Oral 潜力最高）** | 极强**视觉直觉（人眼扫视→局部聚焦的 Coarse-to-Fine 视觉金字塔）**，直击单向压缩 OCR 天花板与像素 Zoom 重跑 ViT 变慢的双重痛点，Teaser 图天然极具冲击力。 | 避免写得像纯系统缓存工程；核心卖点要落在**视觉特征金字塔层级信息保留 + 清晰可控的延迟交叉点曲线**，与 *VGR* / *LensVLM* 做干净对比。 |
| **T2 · 方向 6：高分辨率原生 ViT × 窗口/块/Merger 结构化早压（FlashAttention 兼容）** | **★★★★☆（高度贴合视觉前端基因）** | 本地 2026 数据证明 CV 阵营显著偏爱 `vision_encoder` 前端突破（14.1% vs ICLR 5.1%）；直面 1M–2M 像素高分图与 2D-RoPE / 2×2 Merger 视觉结构，远离老套路。 | 绝不能写成底层 CUDA 工程调优报告；必须提炼出**高分辨率视觉空间熵分布与结构化早压的原理性规律**，并用四段真机 TTFT 拆账证明突破 1.5× 天花板。 |
| **T1 · 方向 3：混合线性(GDN)/全注意力骨干 × 异构层视觉压缩** | **★★★★☆（题材极新、撞车少，但需防“偏 ML 架构味”）** | 紧跟 Qwen3.5 等 2026 旗舰混合底座，天然免疫“LLaVA-1.5 饱和”质疑；若能可视化展示**线性层递归状态中视觉细节被冲刷的机制**，极易打动 AC。 | ICCV 审稿池中熟悉 GDN/SSM 底层数学的人比例低于 ICLR/NeurIPS；须用**极其直观的视觉案例与空间退化热力图**把“状态覆写”讲成视觉故事，而非纯序列建模论文。 |
| **T2 · 方向 5：无干扰回填 + RoPE 位置保持 × OCR/计数逐题翻转归因** | **★★★☆☆–★★★★☆（稳健中稿型，需防被判增量/Findings）** | 极像 *FEATHER* / *When Token Pruning is Worse than Random* 的“反直觉视觉诊断 + 优雅修复”路数（解释 *RESTORE* 为何反跌 14 分）；低算力快验证。 | **风险点**：若修复方法显得太小众或增益偏小，极易被 ICCV 分流到 Findings 或判 `incremental`。必须把“特征叠加干扰 + RoPE 空间身份坍塌”上升为**所有合并/补偿类 VTC 的普适机制**，并在现代高分底座上给出干净且大幅的成对正翻转收益。 |
| **T1 · 方向 2：Sparsity Forcing 塑形 × 物理 KV/块稀疏 × LoRA** | **★★★☆☆（强方法，但天然略偏 ICLR/NeurIPS 口味）** | 科学价值极高，但 GRPO 后训练 + KV 驱逐在视觉顶会属于稀缺路线（CVPR 2026 狭义 RL 仅 1.4%），容易遭遇“像在改进一篇 ICLR 论文的工程短板（增量感）”质疑。 | 若选投 ICCV，切忌写成“给 Sparsity Forcing 加 LoRA 和块稀疏”；必须重塑为**面向高密视觉任务（OCR/定位）的硬件原生稀疏视觉表示学习**，证明模型学到了符合视觉结构的块级稀疏注意力。 |
| **T2 · 方向 4：多页/多图 RAG × Prefix-Cache 持久化 + 按问取回** | **★★☆☆☆–★★★☆☆（偏系统/MLSys/NeurIPS 口味）** | 本地 2026 数据显示纯 `kv_cache` 在 CVPR 仅占 5.6%（低于 ICML 15.2%）；Prefix Caching、PCIe 搬运与高并发 HBM 账更像 MLSys / NeurIPS 叙事。 | 除非把主问题强绑定到**视觉多页文档版面/多图跨视角视觉关联**，否则投 ICCV 容易被视觉审稿人质疑“视觉贡献不足、更像 LLM Serving 系统工作”。 |

---

## 五、当前缺口与交给 GPT 的核心验证使命

本报告完成了**论坛声音搜集、官方机制摸底与 2026 本地四会对比**，但仍有 4 个关键实证缺口**必须通过大样本核查闭环**，不能停留在论坛体感：
1. **缺少 ICCV 2025 与 ECCV 2026 的全量 VTC 论文编码**：我们尚不知道 ICCV 2025 在 13 轴上究竟更像 CVPR 2026，还是确实比 CVPR 更偏重机制/理论/特定位置。
2. **缺少 `Oral / Highlight` vs `Poster` 的配对实证对比**：论坛说“ICCV 爱简洁洞察”，必须用 ICCV 2025 的 64 篇 Oral + 263 篇 Highlight（特别是 MLLM/VTC/Efficiency 子集）对照普通 Poster 算出真实的区分度（Lift）。
3. **缺少负样本（OpenReview 拒稿 & Findings 分流稿）的系统统计**：只看中稿存在严重幸存者偏差，必须量化 VTC 论文究竟死在哪些具体审稿意见上。
4. **缺少 2025→2026→2027 门槛漂移曲线与转投比例实测**：需要通过 arXiv `v1` 时间戳和底座/指标演进，算出 **ICCV 2027 的准入底线**。

以上四项全部拆解为可执行的量化指标体系（见 [TASTE-FRAMEWORK.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/iccv-2027-taste/TASTE-FRAMEWORK.md)）和分包执行单（见 [GPT-HANDOFF.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/iccv-2027-taste/GPT-HANDOFF.md)）。
