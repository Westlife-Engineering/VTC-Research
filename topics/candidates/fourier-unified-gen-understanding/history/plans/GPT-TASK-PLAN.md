# 并发探索任务书（路 4 / 4）：跳出纯理解型 VTC——统一多模态（理解+生成）与高分辨率视觉生成中的渐进式频域表征与压缩

> **给执行主进程（GPT Orchestrator）的独立运行约定**：本任务**独立运行**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式，**不引入该工作流的段间人工选题暂停**。**Phase 0–4 已获连续执行授权**：主进程拥有本路线内的自主处置权（推进、收敛、至多 1 轮重构或提前终止），全程自主闭环并交付最终路线结论（`推进` / `暂缓` / `终止`）。
> **研究定位与可读性要求**：本课题刻意跳出竞争极度白热化的纯 VQA 剪枝小圈子，将 [fourier-backbone-landscape](../../../../projects/fourier-backbone-landscape/literature/reading-guide.md) 的 2D-DCT/小波正交主干向上泛化到**统一理解–生成多模态模型（Unified MLLM）与高分辨率视觉生成（DiT / VAR / 图像编辑）**——视觉生成本身天然遵循“低频定结构、高频定纹理”的频域物理律，且 token 爆炸规模与算力痛点远高于传统 VQA。底层台账可详尽以便查证，但**必须交付 2–3 分钟可读决策导读 `../../literature/READABLE-GUIDE.md`**；严禁退化为纯归因诊断。

---

## 0. 全局硬约束与工作边界

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 严格限定在 **Tier 1（文献、跨界原语与方法设计）+ Tier 2（静态资产与先导探针规划）**。
   - **严禁**安装环境、下载权重/数据集或运行 GPU 训练/推理命令；所有未实跑命令标 `unverified`，显存与耗时标 `estimate` 并说明估算依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` **严格只读**；已有参考目录 `topics/projects/fourier-backbone-landscape/` **只读复用**，不得修改。
   - 本课题所有产出统一写入：`c:\Users\ZENGZX\Desktop\VTC Research\topics\fourier-unified-gen-understanding\`。
2. **证据与溯源纪律**：
   - 正交标注资产状态：`Literature`、`Code`、`Resources`、`Execution`（本轮恒为 `not-run`）。
   - 关键主张与数字逐条标注来源：`primary-paper`、`secondary-relay`、`workspace-inference`、`estimate`。**摘要与搜索片段仅用于初筛，严禁冒充全文证据。**
   - 同一工作的 arXiv 与顶会正式版合并去重，明确区分 *已录用/已发表*、*预印本*、*在审*。
3. **本课题核心研究问题与物理硬墙防线**：
   - **双子赛道扫描后择优聚焦（Phase 1 摸清拥挤度，Phase 2 锁定更有赢面的 1–2 个主战场，绝不摊大饼）**：
     - `Sub-4A` **统一理解–生成 MLLM（Unified MLLM）**：如 *BAGEL*、*Janus-Pro*、*Show-o / Show-o2*、*BLIP3-o*、*MetaQuery*、*Mogao* 等开源统一模型。核心矛盾是**理解端要低频语义压缩、生成/编辑端要高频细节保真**，双视觉编码器或长上下文多轮编辑导致推理显存与序列长度爆炸。探索**理解与生成共享的渐进式频域/小波视觉表示或编辑上下文频域压缩**。
     - `Sub-4B` **高分辨率视觉生成 / DiT 推理加速**：如 *FLUX*、*SD3.5*、*Qwen-Image*、*VAR / Infinity* 等开源 DiT/AR 模型。核心矛盾是高分辨率（1K–2K）生成时空间 token 达数千个、自注意力 $O(N^2)$ 成为主瓶颈，且去噪早步主要生成低频构图、晚步才精雕高频纹理。探索**时间步自适应的频域/2D-DCT Token 压缩与可逆高频恢复**（与 *TeaCache*、*TaylorSeer*、*ToMe-SD*、*Token Merging for DiT*、*FreeU* 正面区分）。
   - **必须正面解决的物理与系统硬墙**：
     1. **生成端像素级保真与可逆性硬墙**：理解任务可以不可逆丢弃高频，但图像生成/编辑要求最终输出纹理锐利无伪影——方法必须严格证明**频域压缩如何在后续步/解码端无损或可控恢复高频细节**（而非一味模糊画质）；
     2. **真实端到端加速与 FlashAttention 兼容**：必须把 2D-DCT/iDCT 或小波分解的 GPU kernel 开销、反变换延迟计入总时间，正面对比强工程对手（如 *TeaCache* / *TaylorSeer* / 特征缓存），不能只报理论 FLOPs；
     3. **训练成本现实性**：若涉及统一模型 Tokenizer 重训，须评估单卡/小规模学术算力能否微调适配（如轻量频域 Adapter / 免训推理加速 / 少量数据 LoRA），避免产出“必须 256 张 H100 从头预训练”的不可行方案。
4. **并发、单写者与精准模型分派（不鲁莽上 Astra）**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（总上限 ≤ 3）；子代理不得再派发下级代理；主进程统一写盘。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 选用理由与核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、路线处置与起草 `../../literature/READABLE-GUIDE.md` | 串行主控 | **`gpt-6.2-astra (high)`** | 种子复用、防扎堆快检、文档总装，并握有红灯处置、是否授权 1 轮重构、是否启动 `W4` 与最终「推进/暂缓/终止」定论权 |
| `W1-Unified-Gen-Comp` | Phase 1（统一 MLLM 视觉表征/压缩 + DiT/AR 生成端 Token 压缩与缓存加速扫描） | 与 `W1-CrossDomain` 并行 | `gpt-6.2-sol (high)` | 回答“别人已做到哪 & 强工程加速基线（TeaCache/ToMe 等）的天花板在哪” |
| `W1-CrossDomain-Freq-Gen` | Phase 1（扩散频谱演化理论、Wavelet/DCT Tokenizer、渐进尺度生成 VAR 原语） | 与 `W1-Unified` 并行 | `gpt-6.2-sol (high)` | 回答“频域物理律与可逆渐进表征有哪些成熟机制可借” |
| `A1-Fact-Audit` | Phase 1 审核（聚焦会改变方向判断的关键证据与画质/速度实测口径） | 独立干净上下文 | `gpt-6.2-sol (high)` | 重点核实 DiT/统一模型频域加速是否已撞车、FID/GenEval/真实延迟对比是否公平 |
| **`W2-Method-Architect`** | Phase 2（在 `4A`/`4B` 中择优锁定主改造 SOTA、硬墙推演、起草 1–4 个完整 `Method` 或判无解） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：可逆渐进频域架构设计 + 画质保真/真实加速/训练门槛三重硬墙验算 |
| `W3-Novelty-Scout` | Phase 3a（继承 `W1` 台账，仅补候选特有的机制组合与完整近邻） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准增量查重，覆盖 CVPR/ICCV/ECCV/NeurIPS/ICLR 及 2026 下半年 arXiv |
| **`W3-Judge-Redteam`** | Phase 3b（完整方法 Δ 裁决、Scope Gate、新公式打分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：冷酷防换皮且防错削成窄诊断；逐候选评分后给出路线首选或全线止损依据 |
| `W4-Probe-And-Assets` | Phase 4a（核查首选方案能否用单卡 24G 分钟级探针验证 + 开源模型资产） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 核实单卡可跑的开源 DiT / 统一 MLLM 与分钟级频带敏感度探针；若推翻假设退回 `W3-Judge` 复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部文档、路线结论与依据一致性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：在主进程写完 `../../literature/READABLE-GUIDE.md` 后终审导读结论、可逆保真逻辑与算力现实性 |

> 若当前运行环境无法按名指定子代理模型，须在 `../versions/STATUS-V1.md` 如实登记实际模型，严禁静默降级。

---

## 1. 目标交付物清单（全部落盘于 `topics/candidates/fourier-unified-gen-understanding/`）

| 文件 | 负责人 / 阶段 | 核心内容与可读性要求 |
| --- | --- | --- |
| `../versions/STATUS-V1.md` | Phase 0 建档，全程更新 | 阶段恢复点、种子资产映射、**近 6 个月防扎堆快检结果**（分列 `Sub-4A` 与 `Sub-4B` 拥挤度）、审核纠错链 |
| `../../literature/01-LANDSCAPE-AND-PRIMITIVES.md` | Phase 1（主进程合并） | 顶部 1 页可读版图摘要 + ① 统一 MLLM 与 DiT/AR 生成端 token 压缩/加速台账（≤20 篇）+ ② 扩散频谱演化/小波/DCT 渐进表征原语库（≤12 篇） |
| `../../literature/02-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟裁决表」+ 选定主改造 SOTA 与痛点证据 + 可逆保真/真实加速/算力硬墙排查表 + 1–4 个完整 `Method` 方案（或无解论证）+ 完整近邻 Δ 矩阵、Scope Gate、新版 `Method` 评分（`V` 含 `P`、`R` 作备注）与**路线级裁决** |
| `03-FIRST-PROBES.md` | Phase 4a（仅存活时产出） | 路线首选方案在开源 DiT 或统一 MLLM 上的**单卡 24G 分钟级先导探针**与可行性判断、40–80G 扩展路径、固定仓库 commit / 权重资产清单（命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **专门给研究者读的 2–3 分钟决策指南**：① 路线最终结论（`推进` / `暂缓` / `终止`）与 `4A`/`4B` 拥挤度对比；② 路线首选的完整 Method（大白话讲清原理、为什么比空间剪枝/缓存更强、如何保画质，或终止依据）；③ 最大对手与赢面；④ 单卡首日探针；⑤ 供 4 路横向 PK 的标准打分卡 |

---

## 2. 分阶段任务编排与执行细则

### Phase 0：只读种子摸底 + 近 6 个月防扎堆快检（主进程直执，`astra`）

1. **复用本地已核事实**：只读读取 `topics/projects/fourier-backbone-landscape/literature/reading-guide.md`（提取 2D-DCT / Wavelet / 频率坐标的基础性质，确认在理解端已验证的优缺点）。
2. **近 6 个月（2026-06 至 2026-12）arXiv + 顶会防扎堆快检（分列 `Sub-4A` 与 `Sub-4B`）**：
   - `Sub-4A` 检索 `("unified multimodal" OR "understanding and generation" OR "BAGEL" OR "Janus" OR "Show-o") AND ("token compression" OR "visual token" OR frequency OR Fourier OR wavelet OR progressive)`；
   - `Sub-4B` 检索 `("Diffusion Transformer" OR "DiT" OR "FLUX" OR "visual generation") AND ("token compression" OR "token reduction" OR "token pruning") AND (frequency OR Fourier OR DCT OR wavelet)`；
   - 在 `../versions/STATUS-V1.md` 分别给出 `4A` 与 `4B` 的拥挤度分级（绿/黄/红灯）。若某子赛道红灯而另一子赛道绿/黄灯，主进程直接在 Phase 1 调整核查优先级；若双双红灯，优先交 `W1` 深核最接近完整工作，自主收敛或提前走终止闭环。

---

### Phase 1：双路并行调研——统一模型/DiT 压缩现状 vs 跨界频域生成原语（2×`sol` 并行 → `A1` `sol` 审核）

#### `W1-Unified-Gen-Comp`（`gpt-6.2-sol (high)`）
- **职责**：扫描 2024–2026 顶会 + 2026 下半年 arXiv 中（上限 **20 篇**）：
  1. **统一理解–生成 MLLM 的视觉表征与效率瓶颈**（如 *BAGEL*、*Janus-Pro*、*Show-o2*、*BLIP3-o*、*UniTok* 等如何处理理解与生成视觉 token 冲突、以及针对统一模型的视觉压缩/编辑上下文压缩新工作）；
  2. **DiT / 高分辨率图像生成的 Token 压缩与加速 SOTA**（如 *ToMe-SD*、*Token Merging/Pruning for DiT*、*TeaCache*、*TaylorSeer*、*ToCa*、频域/小波 DiT 压缩新作），重点登记**真实端到端 wall-clock 加速比、画质指标（GenEval / DPG-Bench / FID / ImageReward）与是否需重训**。

#### `W1-CrossDomain-Freq-Gen`（`gpt-6.2-sol (high)`）
- **职责**：跳出单纯 token 剪枝，检索**频域生成物理律与渐进正交表征**的成熟原语（上限 **12 篇**）：
  1. **扩散去噪频谱演化规律**：揭示早期去噪步低频主导、晚期去噪步高频主导的理论与算法（如 *FreeU*、*FreqPrior*、频域噪声调度与频域引导）；
  2. **渐进/多尺度频域 Tokenizer**：*VAR*（Next-Scale Prediction）、*Wavelet Diffusion*、*DCT-based Image Tokenizer*、频域隐空间分解（低频结构 + 高频细节残差编码）；
  3. **可逆变换加速算子**：块/全局 2D-DCT 与 Haar 小波在 GPU 上与 FlashAttention 兼容的低开销融合路径。

#### `A1-Fact-Audit`（`gpt-6.2-sol (high)`，独立干净上下文）
- **聚焦会改变方向判断的关键证据**：重点核实“DiT 频域 token 压缩是否已被 2026 年新作（尤其是与 TeaCache/TaylorSeer 组合者）高度覆盖”、“统一 MLLM 视觉压缩是否真有低算力切入口”；核验速度/画质一手表格，缺陷记入 `../versions/STATUS-V1.md` 修正后放行 Phase 2。

---

### Phase 2：择优锁定主战场、硬墙推演与完整 `Method` 起草（`W2-Method-Architect`，`astra`）

- **职责**：单人综合架构设计，基于 Phase 1 拥挤度与杠杆率在 `Sub-4A`（统一模型）与 `Sub-4B`（高分 DiT/编辑加速）中择优聚焦，严禁摊大饼或提出需百卡从头预训练的方案。
- **必完成 3 项硬任务**：
  1. **锁定主改造 SOTA 与痛点锚点**：明确选定 1 个开源强 SOTA 底座与加速/表征基线，给出其高分辨率或长编辑链下的具体延迟/显存/冲突痛点（`primary-paper`）；单列最强工程对手（如 *TeaCache* / *TaylorSeer* 或统一模型原生双编码器）。
  2. **三重硬墙推演表**：精确说明 ① 高频细节如何无损/渐进恢复（不糊图）；② 含正反变换在内的真实端到端加速算账（为何能快过或正交叠加于特征缓存）；③ 训练/适配门槛（免训推理加速、轻量 LoRA/Adapter 还是局部模块微调，确保学术级算力可执行）。
  3. **起草 1–4 个独立、简洁、具备主文体量的 `Method` 候选（允许仅交 1 个最强方案或诚实判无解）**：写清一句话核心原语、跨界思想、拟推动的「画质/理解分 × 真实加速比」工作点、相对简单替代（如普通空间下采样/ToMe/直接降步数/纯特征缓存）的不同预测。

---

### Phase 3：增量完整查新、新 Skill 评分与路线级裁决（`W3-Novelty-Scout` `sol` → `W3-Judge-Redteam` `astra`）

1. **`W3-Novelty-Scout`（`gpt-6.2-sol (high)`）**：继承 `W1` 台账，仅针对 Phase 2 成形候选特有的机制组合做增量查重（2023–2026-12），优先补齐最接近完整对手的一手定位。
2. **`W3-Judge-Redteam`（`gpt-6.2-astra (high)`，独立干净上下文）**：复用新版 `SKILL.md` §6–§7 判据：
   - 完整 CPW Δ 对照表 + 三项硬裁决 + **Stage A（Novelty `≥L3` + Falsifiability + Scope Gate）**；
   - 诊断降级与全灭处置：若全部淘汰/降级，写清依据并判断是否存在本路内的具体替代机制供主进程授权 `W2` **至多重构 1 轮**，否则直接走终止结局、跳过 `W4`；
   - 通过项按 **`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`** 打分（单列 `T` 与 `R` 备注，守 `N≥3, S≥3, P≥3`），并必交**路线级裁决**。

---

### Phase 4：先导探针可行性核查 → 撰写导读 → 独立终审（`W4` `sol` → 主进程写导读 → `A4` `astra` 终审）

1. **`W4-Probe-And-Assets`（`gpt-6.2-sol (high)`，仅存活时启动）**：
   - 核查路线首选方案能否在**单卡 24 GB、分钟级**完成最小区分性探针（如：在开源 DiT 如 SD3.5/FLUX 或开源统一模型如 Janus/BAGEL 轻量版上，零训练对不同去噪步/不同任务做 2D-DCT 频带截断与可逆还原扫描，对照普通下采样/ToMe，测出画质–延迟敏感度窗口；命令标 `unverified`、开销标 `estimate`）；
   - 列出 **Tier-M（40–80 GB）** 与 **Tier-L（多卡）** 完整基准评测/适配方案（GenEval / DPG-Bench / 图像编辑 / 理解主表）；
   - 若 `W4` 发现速度算不过账、画质掉点不可逆或显存超限导致最小探针不成立，退回 **`W3-Judge` 定向复议**后再进导读撰写。
2. **主进程起草完整 `../../literature/READABLE-GUIDE.md`（`gpt-6.2-astra (high)`）**：1.5–2 页平实中文，含最终结论（`推进/暂缓/终止`）、`4A`/`4B` 拥挤度对比、首选方法大白话解读（或终止依据）、最大对手与赢面、单卡首日探针，以及**统一 4 路横向对比卡**。
3. **`A4-Final-Audit`（`gpt-6.2-astra (high)`，独立干净上下文，位于导读之后）**：终审 `../../literature/READABLE-GUIDE.md` 及全部底层依据（`01`–`03`、`../versions/STATUS-V1.md`），严查可逆画质保真、真实墙钟加速与算力门槛；主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）

1. **结局 A · Phase 0 红灯（双子赛道均 >8 篇直接近邻）**：主进程将最接近完整工作交 `W1` 优先深核；确认高度覆盖后自主收敛至剩余差异，或直接产出「终止本路」版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体且在本路内的替代机制时，主进程授权 `W2` **至多重构 1 轮**并由 `W3` 复评；否则直接跳过 `W4`，产出「终止本路」版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给出路线首选 → `W4` 核查最小区分探针可行性（若推翻假设由 `W3-Judge` 复议）→ 主进程起草完整 `../../literature/READABLE-GUIDE.md` → `A4` 终审全部产物与导读 → 主进程修正定稿。**终审定稿即全部完成，直接交付最终路线结论。**
