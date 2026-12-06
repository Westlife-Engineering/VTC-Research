# 并发探索任务书（路 2 / 4）：跨出纯 Transformer 红海——混合线性/全注意力骨干中的频域视觉压缩与状态抗冲刷

> **给执行主进程（GPT Orchestrator）的独立运行约定**：本任务**独立运行**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式，**不引入该工作流的段间人工选题暂停**。**Phase 0–4 已获连续执行授权**：主进程拥有本路线内的自主处置权（推进、收敛、至多 1 轮重构或提前终止），全程自主闭环并交付最终路线结论（`推进` / `暂缓` / `终止`）。
> **研究定位与可读性要求**：本课题结合 [fourier-backbone-landscape](../../../../projects/fourier-backbone-landscape/literature/reading-guide.md) 的频域正交主干与 [2026-vtc-landscape.md](../../../../../knowledge/landscapes/2026-vtc-landscape.md) 方向 3（下一代混合骨干代际迁移），面向 **Linear-Attention / GDN / SSM + Full-Attention / MLA 异构多模态骨干**（如 Qwen3.5 3:1 混合架构与开源 Mamba-VLM），探索“频域解耦 + 异构层压缩与递归状态抗冲刷”的高上限通用方法。底层台账可详尽以便查证，但**必须交付 2–3 分钟可读决策导读 `../../literature/READABLE-GUIDE.md`**；严禁退化为纯归因诊断。

---

## 0. 全局硬约束与工作边界

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 严格限定在 **Tier 1（文献、跨界原语与方法设计）+ Tier 2（静态资产与先导探针规划）**。
   - **严禁**安装环境、下载权重/数据集或运行 GPU 训练/推理命令；所有未实跑命令标 `unverified`，显存与耗时标 `estimate` 并说明估算依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` **严格只读**；已有参考目录 `topics/projects/fourier-backbone-landscape/`、`2026-vtc-landscape.md` **只读复用**，不得修改。
   - 本课题所有产出统一写入：`c:\Users\ZENGZX\Desktop\VTC Research\topics\fourier-hybrid-linear-backbone\`。
2. **证据与溯源纪律**：
   - 正交标注资产状态：`Literature`、`Code`、`Resources`、`Execution`（本轮恒为 `not-run`）。
   - 关键主张与数字逐条标注来源：`primary-paper`、`secondary-relay`、`workspace-inference`、`estimate`。**摘要与搜索片段仅用于初筛，严禁冒充全文证据。**
   - 同一工作的 arXiv 与顶会正式版合并去重，明确区分 *已录用/已发表*、*预印本*、*在审*。
3. **本课题核心研究问题与物理硬墙防线**：
   - **主改造 SOTA Baseline**：开源混合线性/全注意力 VLM（优先核实 **Qwen3.5 系列开源 VL 权重**、*InfiniteVL*、*Mamba-VL / Cobra / VL-Mamba / Jamba-VL* 等真实可运行骨干）及其现有压缩基线（*DTP*、*HEED*、*TimeViper*，以及直接迁移来的 *Fourier Compressor* / *VisionZip*）。
   - **核心泛化切口**：在 3:1 线性/全注意力混合骨干中，占 75% 深度的线性/状态空间层**既没有 $O(N^2)$ 注意力矩阵供 FastV/SparseVLM 打分，也不产生随序列长度线性增长的 KV 显存**；其真矛盾变为“**固定容量递归状态被大量高频/冗余视觉 token 冲刷覆写（State Pollution / Decay）**”，而 KV 显存与二次注意力账本集中在仅占 25% 的 Full-Attention 层。重点探索：
     - `H1` **频域解耦的异构层视觉路由**：用正交频域/小波将视觉表示解耦为低频全局骨架（稳定写入线性层递归状态、抗冲刷）与高频局部细节（按需或稀疏驻留 Full-Attention 层 KV）；
     - `H2` **频域能量 × 状态写入门控（$\Delta$ / decay）联合过滤**：在线性层利用频域先验与状态步长/衰减门控抑制低信息背景对固定状态的污染，兼顾前向加速与长上下文保真；
     - `H3` **面向 MLA / 低秩全注意力层的频域 KV 协同**：探索变换域表示与低秩/共享全局 KV 机制的兼容压缩。
   - **必须正面解决的物理与资产硬墙**：
     1. **真实开源混合 VLM 权重核查（防空心立项）**：Phase 1/4 必须实证核查当前 HuggingFace / GitHub 上确实存在可下载、可单卡/双卡推理的**开源混合线性+全注意力（或 SSM）VLM 权重与源码**（若 Qwen3.5 开源 VL 或主流混合 VLM 权重未开放或架构与传闻不符，必须如实标明并锁定实际可用开源骨干）；
     2. **混合模型真实成本账本**：严禁拿纯 MHA 的 $2LNh_{kv}d_hb$ 公式虚算混合架构显存节省；必须按 `MLLM/wiki/efficiency/Resource-Ledger.md` 拆清 Linear 层前向状态计算、Full-Attention 层 KV 字节与端到端延迟占比；
     3. **2D 频域表示喂入 1D 因果递归状态的序列化摩擦**：显式分析 2D-DCT 系数/粗格按何种顺序进入带衰减的因果线性状态，避免因衰减抹掉关键低频/高频项。
4. **并发、单写者与精准模型分派（不鲁莽上 Astra）**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（总上限 ≤ 3）；子代理不得再派发下级代理；主进程统一写盘。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 选用理由与核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、路线处置与起草 `../../literature/READABLE-GUIDE.md` | 串行主控 | **`gpt-6.2-astra (high)`** | 种子复用、防扎堆快检、文档总装，并握有红灯处置、是否授权 1 轮重构、是否启动 `W4` 与最终「推进/暂缓/终止」定论权 |
| `W1-Hybrid-VLM-Comp` | Phase 1（混合线性/SSM/MLA 多模态架构与视觉压缩论文 + 开源骨干清点） | 与 `W1-CrossDomain` 并行 | `gpt-6.2-sol (high)` | 回答“别人已做到哪 & 哪些开源混合 VLM 权重真实可用” |
| `W1-CrossDomain-SSM-Spectral` | Phase 1（跨界频域 SSM、HiPPO 正交记忆基、线性注意力抗遗忘/频域状态滤波） | 与 `W1-Hybrid` 并行 | `gpt-6.2-sol (high)` | 回答“有哪些跨领域信号处理/SSM 理论机制值得借” |
| `A1-Fact-Audit` | Phase 1 审核（聚焦会改变方向判断的关键证据与开源权重真实性） | 独立干净上下文 | `gpt-6.2-sol (high)` | 重点核实开源混合骨干真实架构（3:1 GDN 等）、已有压缩方法边界与显存口径 |
| **`W2-Method-Architect`** | Phase 2（锁定改造对象、硬墙推演、起草 1–4 个完整 `Method` 或诚实判无解） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：异构层频域路由机制设计 + 混合架构真实算力/状态衰减数学推演 |
| `W3-Novelty-Scout` | Phase 3a（继承 `W1` 台账，仅补候选特有的机制组合与完整近邻） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准增量查重，避免重复搜 `W1` 已有文献 |
| **`W3-Judge-Redteam`** | Phase 3b（完整方法 Δ 裁决、Scope Gate、新公式打分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：冷酷防换皮且防错削成窄诊断；逐候选评分后给出路线首选或全线止损依据 |
| `W4-Probe-And-Assets` | Phase 4a（核查首选方案能否用最小区分性探针验证 + 开源混合权重/代码资产） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 核实单卡 24G 可跑的开源混合 VLM 与分钟级状态冲刷探针；若推翻可行性假设，退回 `W3-Judge` 复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部文档、路线结论与依据一致性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：在主进程写完 `../../literature/READABLE-GUIDE.md` 后终审导读结论、真实硬件账本与证据边界 |

> 若当前运行环境无法按名指定子代理模型，须在 `../versions/STATUS-V1.md` 如实登记实际模型，严禁静默降级。

---

## 1. 目标交付物清单（全部落盘于 `topics/archive/fourier-hybrid-linear-backbone/`）

| 文件 | 负责人 / 阶段 | 核心内容与可读性要求 |
| --- | --- | --- |
| `../versions/STATUS-V1.md` | Phase 0 建档，全程更新 | 阶段恢复点、种子资产映射、**近 6 个月防扎堆快检结果**、审核纠错链（`原判断 → 证据 → 修订 → 状态`） |
| `../../literature/01-LANDSCAPE-AND-PRIMITIVES.md` | Phase 1（主进程合并） | 顶部 1 页可读版图摘要 + ① 混合线性/SSM/MLA VLM 架构与压缩台账（≤20 篇，含真实开源权重清单）+ ② 跨界频域状态空间/正交记忆原语库（≤12 篇） |
| `../../literature/02-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟裁决表」+ 主改造混合骨干与真实成本账本 + 物理硬墙排查表 + 1–4 个完整 `Method` 方案（或无解论证）+ 完整近邻 Δ 矩阵、Scope Gate、新版 `Method` 评分（`V` 含 `P`、`R` 作备注）与**路线级裁决** |
| `../../designs/03-FIRST-PROBES.md` | Phase 4a（仅存活时产出） | 路线首选方案在真实开源混合 VLM 上的**单卡 24G 分钟级状态冲刷/区分探针**与可行性判断、40–80G 扩展路径、固定仓库 commit / 权重资产清单（命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **专门给研究者读的 2–3 分钟决策指南**：① 路线最终结论（`推进` / `暂缓` / `终止`）与拥挤度；② 路线首选的完整 Method（大白话讲清原理、解决混合架构什么真瓶颈、如何结合频域与状态层，或终止依据）；③ 最大对手与赢面；④ 单卡首日探针；⑤ 供 4 路横向 PK 的标准打分卡 |

---

## 2. 分阶段任务编排与执行细则

### Phase 0：只读种子摸底 + 近 6 个月防扎堆快检（主进程直执，`astra`）

1. **复用本地已核事实**：只读读取：
   - `2026-vtc-landscape.md` 方向 3（提取 *InfiniteVL*、*TimeViper*、*DTP*、*HEED* 卡片线索）；
   - `c:\Users\ZENGZX\Desktop\MLLM\wiki\efficiency\Resource-Ledger.md`（提取 Qwen3.5 / DeepSeek-VL2 / V4.1 混合层架构与显存拆账事实，严格只读）；
   - `topics/projects/fourier-backbone-landscape/literature/reading-guide.md`（提取 Fourier/DCT 极低预算全局支撑特性）。
2. **近 6 个月（2026-06 至 2026-12）arXiv + 顶会防扎堆快检**：
   - 检索 `("linear attention" OR "Gated DeltaNet" OR "Mamba" OR "hybrid" OR "SSM") AND ("VLM" OR "MLLM" OR "visual token") AND (compression OR pruning OR frequency OR Fourier OR state)` 及 `("Qwen3.5" OR "DeepSeek-VL2") AND ("visual token" OR "token compression")`；
   - 在 `../versions/STATUS-V1.md` 标出拥挤度分级（绿/黄/红灯）。若亮红灯，主进程交 `W1` 优先深核最接近完整工作，自主收敛或提前走终止闭环。

---

### Phase 1：双路并行调研——混合骨干 VTC 现状 vs 跨界频域 SSM 原语库（2×`sol` 并行 → `A1` `sol` 审核）

#### `W1-Hybrid-VLM-Comp`（`gpt-6.2-sol (high)`）
- **职责**：① 扫描 2024–2026 顶会 + 2026 下半年 arXiv 中所有涉及 **Linear-Attention / GDN / Mamba / Hybrid / MLA 多模态视觉压缩或视觉状态对齐**的论文（上限 **20 篇**，覆盖 *InfiniteVL*、*DTP*、*HEED*、*TimeViper* 等及最新新作）；② **同步清点截至 2026-12 真实开源且有 HF 权重的混合多模态 VLM 底座**（明确层比、参数量、是否含 2D/M-RoPE 与视觉接口形式）。

#### `W1-CrossDomain-SSM-Spectral`（`gpt-6.2-sol (high)`）
- **职责**：跳出 VTC 小圈子，检索**频域滤波、正交记忆基与线性注意力抗遗忘/状态压缩**的成熟跨界思想（上限 **12 篇**）：
  1. **正交基与状态记忆理论**：HiPPO（正交多项式/Fourier 记忆投影）、S4 / Spectral State Space Models（频域卷积与长期记忆保持）；
  2. **线性注意力/GDN 状态容量与抗冲刷机制**：DeltaNet / Gated DeltaNet 状态写入与遗忘门控、测试时状态压缩、防视觉冗余覆盖策略；
  3. **2D 视觉序列化与频域扫描**：频域从低到高排序（Zigzag / 径向频带扫描）对 1D 因果衰减状态的影响、小波多尺度分解接入 SSM。

#### `A1-Fact-Audit`（`gpt-6.2-sol (high)`，独立干净上下文）
- **聚焦会改变方向判断的关键证据**：重点核实“哪些混合 VLM 权重真实开源可跑（避免纸上架构）”、核实 *InfiniteVL* / *DTP* / *HEED* 是否已解决“频域+异构层状态抗冲刷”、核实显存/计算占比数据来源；缺陷记入 `../versions/STATUS-V1.md` 修正后放行 Phase 2。

---

### Phase 2：主改造对象锁定、硬墙推演与完整 `Method` 起草（`W2-Method-Architect`，`astra`）

- **职责**：单人综合架构设计（不凑数），严禁写纯诊断或脱离真实开源混合骨干的空想。
- **必完成 3 项硬任务**：
  1. **锁定真实开源混合骨干与主改造对象**：锁定 1–2 个已核实开源权重的混合 VLM 底座，列出其 Linear 层 vs Full-Attention 层的真实计算与 KV 占比账本，明确现有纯 MHA 剪枝方法为何失效及 *DTP*/*HEED*/*InfiniteVL* 的短板。
  2. **物理与数学硬墙推演表**：精确推导视觉序列经 2D-DCT/小波变换后，如何以最优顺序/门控写入 1D 因果线性状态（防衰减冲刷）并与 Full-Attention 层的稀疏 KV 配合，写出明确的 FLOPs、KV 字节与状态保真边界。
  3. **起草 1–4 个独立、简洁、具备主文体量的 `Method` 候选（允许仅交 1 个最强方案或诚实判无解）**：写清一句话核心原语、跨界思想、拟推动的「长视觉上下文质量（抗冲刷）× 真实延迟/显存」工作点、相对简单替代（如直接截断输入、只剪 Full-Attention 层、或纯步长 $\Delta$ 剪枝）的不同预测。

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
   - 核查路线首选方案能否在**真实开源混合 VLM + 单卡 24 GB（或标明最小显存档）、分钟级**完成最小区分性探针（如：在高分辨率单图或多图长上下文上，测量线性层递归状态对早/晚视觉细节的遗忘与高频冲刷幅度，对照原序 patch vs 频域低频粗格/径向重排的状态保持率与 Full-Attention KV 占用；命令标 `unverified`、开销标 `estimate`）；
   - 列出 **Tier-M（40–80 GB）** 与 **Tier-L（多卡）** 扩展路线；
   - 若 `W4` 发现目标开源混合权重不可用或最小探针不成立，退回 **`W3-Judge` 定向复议**后再进导读撰写。
2. **主进程起草完整 `../../literature/READABLE-GUIDE.md`（`gpt-6.2-astra (high)`）**：1.5–2 页平实中文，含最终结论（`推进/暂缓/终止`）、首选方法大白话解读（或终止依据）、最大对手与赢面、单卡首日探针，以及**统一 4 路横向对比卡**。
3. **`A4-Final-Audit`（`gpt-6.2-astra (high)`，独立干净上下文，位于导读之后）**：终审 `../../literature/READABLE-GUIDE.md` 及全部底层依据（`01`–`03`、`../versions/STATUS-V1.md`），严查混合架构显存账本与开源权重真实性；主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）

1. **结局 A · Phase 0 红灯（近 6 个月直接近邻 >8 篇）**：主进程将最接近完整工作交 `W1` 优先深核；确认高度覆盖后自主收敛至剩余差异，或直接产出「终止本路」版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体且在本路内的替代机制时，主进程授权 `W2` **至多重构 1 轮**并由 `W3` 复评；否则直接跳过 `W4`，产出「终止本路」版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给出路线首选 → `W4` 核查最小区分探针可行性（若推翻假设由 `W3-Judge` 复议）→ 主进程起草完整 `../../literature/READABLE-GUIDE.md` → `A4` 终审全部产物与导读 → 主进程修正定稿。**终审定稿即全部完成，直接交付最终路线结论。**
