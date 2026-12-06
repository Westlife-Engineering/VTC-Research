# 独立研究任务书（后 Fourier 路 1 / 4）：高分原生 ViT 极早期「地址 vs 内容解耦」弹性粒度视觉压缩

> **给执行主进程（GPT Orchestrator）的独立运行约定**：本任务**独立连续运行 Phase 0–4（已获连续执行授权）**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式（`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`），不引入段间人工选题暂停。主进程握有本路线内最终处置权（`推进` / `暂缓` / `终止`）。
> **核心定位与松绑声明**：本路线正式**松绑固定 Fourier / 2D-DCT 基限制**，承接 [路线 3 V2 导读](../../../fourier-channel-space-asymmetric/literature/READABLE-GUIDE-V2.md) 与 [总版图方向 6](../../../../../knowledge/landscapes/2026-vtc-landscape.md) 暴露的双重根因——① 高分原生 ViT（1M–4M 像素）占整机 TTFT 大头，路 3 V2 因保留全图 8,192 行常驻窄支导致 2M 像素估算 TTFT（157.9 ms）仍慢于等 800 槽直接缩图（149.0 ms）；② 现有加 token 方法把**「多给一个独立可寻址位置（新 M-RoPE 槽，付长期 LLM KV 税）」**与**「在原位置增强清晰内容（局部细特征载荷，不增 LLM 序列长）」**捆绑出售。本任务瞄准 **`L4` 级新视觉压缩原语**，并优先打造**低 GPU·h 主力方案（轻量模块/局部适配）+ 完整多卡 Scaling 规划**。

---

## 0. 全局硬约束、资产复用边界与低 GPU·h + Scaling 双档原则

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 限定 **Tier 1（增量文献、机制推演与方法架构）+ Tier 2（低算力先导与多卡 Scaling 实验协议、静态资产核查）**；严禁安装依赖、下载权重或启动 GPU 运行；未实跑命令标 `unverified`，显存与 GPU·h 估测标 `estimate` 并写明计算依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` 及 `topics/` 下其他课题目录**严格只读，绝不改动**。
   - 严格区分 `primary-paper / secondary-relay / workspace-inference / estimate / local-measurement`；摘要仅作初筛，严禁冒充全文证据。
2. **只读复用资产与“禁回头路”黑名单**：
   - **直接只读复用（严禁重扫）**：
     - [路线 3 V2 增量文献表](../../../fourier-channel-space-asymmetric/literature/01-DELTA-LANDSCAPE-V2.md) 已核近邻：*Rescuing Your Pruning*（Table 3 1.6M 像素 TTFT 拆账）、*Glance-ETD*（`2611.20006v1`，HR4K 3.13× 但 OCRBench 0.90×）、*RVLM*（`2611.29146v2`，区域聚合+粗细定位 86.6 vs 84.4）、*LLaVA-UHD v3*（ECCV 2026，ViT 内逐通道早缩）、*DVSP*（`2611.11058v1`）、*PixelPrune*（`2604.00886v1`）、*LookZoom*（`2610.32664v2`）、*RUTA*（`2608.04132v1`）、*F2Net*、*CoVisco*、*FastVLM*；
     - [方向 1 归档裁决](../../../../archive/coarse-to-fine-feature-expansion/IDEAS.md) 已核反例（避免重走普通“粗看+按需回看”红海）；
     - Qwen3-VL `v4.57.3`（DeepStack 三路注入接口）与 Qwen2.5-VL 静态源码定位（复用自路 3 V1/V2 记录）。
   - **永久禁入黑名单**：
     1. 禁止为“保卫固定 DCT/Haar 基不可替代”添加人为限制（空间滤波、卷积/MLP 打包、多尺度局部残差均可作主实现）；
     2. 禁止在 ViT 全程维持全图 8,192+ 行常驻窄支导致实测 TTFT 落后于等槽原生缩图；
     3. 禁止不经检验就把“图像梯度/AC 能量/重构残差高”等同于“需要拆地址或升高清”；
     4. 禁止退化为与 *Glance-ETD / RVLM / DVSP* 同构的单一“先粗看再统一 1→4 拆块”或重跑整页高分 ViT 的像素 Zoom。
3. **低 GPU·h 优先 + 完整 Scaling 双档设计原则（用户明确偏好）**：
   - **主力方案（Low-GPU·h First）**：优先设计**冻结大主干主体（或仅开放极轻量浅层分叉头 + 内容增强适配器 + 低秩 LoRA）**的架构，目标单配置核心训练控制在 **`≤ 20–60 A100/H100 GPU·h`**（1–4×80GB 可在 1 天内跑通），绝不依赖千卡级 ViT 从头重训（避开 *LLaVA-UHD v3* 4M 样本 / ~9,600 GPU·h 路线）。
   - **两级验证分档**：
     - **Tier-P（极低算力一刀证伪 Pilot，1–2×80GB，目标 `≤ 15–30 GPU·h`）**：第一关**不依赖聪明路由器**——固定候选块与源特征，直接在自然高分文档/定位切片上做 Oracle 与受控双臂检验，实测「原槽补内容」vs「分裂独立子地址」在等增量时间下是否存在显著的任务交叉反转；若连 Oracle 上限都拉不开差距，当场止损。
     - **Tier-S（4–8×A100/H100 80GB 完整 Scaling 蓝图）**：在主力低 GPU·h 方案过关后，系统规划 **模型尺度（7B/8B → 32B）、像素尺度（1M → 2M → 4M）与任务泛化（DocVQA / InfoVQA / OCRBench / HR-Bench 4K / 高分 RefCOCO / 通用幻觉护栏）** 的扩展主表与精确 GPU·h 预算账本。
4. **核心探索切口与与其他 3 路的正交边界**：
   - **本路聚焦**：高分单图/单页密集文档（1M–4M 像素）的**极早期空间稀疏 ViT 架构 +「地址（Addressing）vs 内容（Content）」解耦动作空间**，核心追求 **ICCV/CVPR 顶配视觉原语**（对照 `ICCV-TASTE.md` 五条红线 R1–R5）。
   - **与其他 3 路正交分工**：不做长视频 DiT 双速生成（路 2），不做 50–128 页多轮 KV 分层缓存与 PCIe 搬运系统（路 3），不做 on-policy GRPO/自蒸馏全局稀疏后训练塑形（路 4）。
   - **建议重点推演的 2–3 个候选切口（Phase 2 可收敛为 1–2 个最强主方法，绝不凑数）**：
     - `C1` **极浅层三路弹性粒度分叉（Coarse / Content-Enriched / Address-Split）**：在 ViT 极浅层（如第 2–4 层，而非第 8 层）即跳过全图密集后段；80% 背景/简单区走便宜粗格（1 粗槽），~10–15% 孤立模糊细节区在**不增语言槽数**前提下走局部细特征融合/浅层多尺度注入（如适配 DeepStack 或原槽增强载荷，省掉全部额外 LLM KV 税），仅 ~5–10% 同格多目标/密集表格/邻字歧义区才触发局部高分块并分裂为独立 M-RoPE 子地址。
     - `C2` **错漏类型驱动的轻量前端分流器**：不按特征能量盲猜，而是利用低清粗图/浅层特征，由极轻量分流头预测两类不同失败风险——`p_blur`（看得清位置但字形模糊→补内容）与 `p_collision`（同格多实体/行列边界冲突→拆地址），用极低成本离线反事实标签（粗图答错但仅补内容可救 vs 仅拆地址可救）监督，训练成本极低。
5. **并发、单写者与模型分派**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（上限 ≤ 3）；子代理不再派发下级代理；主进程统一写盘。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、路线处置与起草 `../../literature/READABLE-GUIDE.md` | 串行主控 | **`gpt-6.2-astra (high)`** | 只读继承既有资产、Phase 0 防扎堆快检、文档总装，握有红灯处置、至多 1 轮重构授权、是否启动 `W4` 与最终「推进/暂缓/终止」定论权 |
| `W1-EarlyViT-AddressContent` | Phase 1（增量扫极早期 ViT 稀疏/块早压、多粒度地址编码、高分文档/定位最新对手） | 与 `W1-LowCost-Primitives` 并行 | `gpt-6.2-sol (high)` | 补齐 2024–2026-12 极早期高分 ViT 稀疏、区域/子块寻址与 *RVLM/Glance-ETD/DVSP* 细粒度核查（上限 ≤20 篇，跳过路 3 V2 已详核项） |
| `W1-LowCost-Primitives` | Phase 1（解耦内容增强与独立地址原语、低 GPU·h ViT 局部适配、反事实错漏分类监督） | 与 `W1-EarlyViT` 并行 | `gpt-6.2-sol (high)` | 补齐极低算力局部特征注入、非均匀 M-RoPE/位置保持、错漏类型判别原语（上限 ≤12 篇） |
| `A1-Fact-Audit` | Phase 1 审核（核查 *RVLM/Glance-ETD/LLaVA-UHD v3* 一手数据与 TTFT/训练口径） | 独立干净上下文 | `gpt-6.2-sol (high)` | 核实近邻是否已解耦地址与内容、检查 TTFT 测量边界与隐蔽训练成本 |
| **`W2-Method-Architect`** | Phase 2（1M/2M/4M 全链 TTFT 账本、5 道硬墙推演、起草 1–2 个 `L4` 潜力低 GPU·h 主方法） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：构造“补内容 vs 拆地址”交叉反转机制与极早期无常驻全图窄支架构，兼顾低 GPU·h 与多卡 Scaling |
| `W3-Novelty-Scout` | Phase 3a（继承路 3 V2 + 本路 `W1` 台账，仅补候选特有组合的增量查重） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准排查 2023–2026-12 是否存在显式解耦“原槽补内容”与“拆独立地址”的高分 ViT 早压完整工作 |
| **`W3-Judge-Redteam`** | Phase 3b（完整 Δ 裁决、5 道硬墙审查、Scope Gate、Method 评分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：严查能否在等实测 TTFT 下击败直接缩图、*RVLM* 与单一固定策略；全灭时至多授权重构 1 轮 |
| `W4-Exp-And-Scale-Designer` | Phase 4a（核查两级验证设计：低 GPU·h Tier-P 一刀证伪 + 4–8 卡 Tier-S Scaling 蓝图） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 核实 Qwen2.5/3-VL 源码插点、FlashAttention 规整性、低 GPU·h 精确预算与 32B/4M Scaling 账本；若不可行退回 `W3-Judge` 复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部文档、TTFT/GPU·h 账本与导读真实性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：终审全链 TTFT 拆分、跨层注入预算透明度、Matched-Training 公平锁与导读结论 |

---

## 1. 目标交付物清单（全部落盘于 `topics/candidates/address-content-decoupled-vtc/`）

| 文件 | 阶段 / 负责人 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS.md` | 立项建档，全程更新 | 继承边界、Phase 0 防扎堆快检结论、审核纠错链与最终恢复点 |
| `../../literature/01-LANDSCAPE-AND-PRIMITIVES.md` | Phase 1（主进程合并） | 顶部 1 页核心摘要 + ① 极早期高分 ViT 早压与多粒度寻址近邻台账（≤20 篇）+ ② 低算力内容/地址解耦原语库（≤12 篇） |
| `../../literature/02-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟裁决表」+ **1M/2M/4M 像素全链 TTFT 账本（不含常驻全图窄支）** + 5 道硬墙推演 + 1–2 个低 GPU·h 完整 `Method` + 完整近邻 Δ 矩阵、Scope Gate、Method 评分与**路线级裁决** |
| `../../designs/03-EXPERIMENTS-AND-SCALING.md` | Phase 4a（仅存活时产出） | **两级验证与 Scaling 设计**：① **Tier-P（1–2×80GB，≤15–30 GPU·h）**：免聪明路由器的 Oracle 交叉反转探针 + 最小低算力原型；② **Tier-S（4–8×A100/H100 80GB）**：小 GPU·h 主力完整表 + 7B/8B→32B 与 1M→4M Scaling 扩展实验及真机 TTFT 评测协议（命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **1.5–2 页高信噪比决策导读**：① 一句话结论与核心痛点；② 大白话讲清“补内容 vs 拆地址”为何能同时赢等时缩图与 *RVLM/Glance-ETD*；③ 小 GPU·h 主力成本 vs 4–8 卡 Scaling 成本拆账；④ 一刀证伪门槛；⑤ **统一「后 Fourier 4 路横向 PK 卡」** |

---

## 2. 分阶段任务编排

### Phase 0：只读继承与防扎堆快检（主进程直执，`astra`）
1. 只读复核 [路线 3 V2 导读](../../../fourier-channel-space-asymmetric/literature/READABLE-GUIDE-V2.md)、[路线 3 V2 增量表](../../../fourier-channel-space-asymmetric/literature/01-DELTA-LANDSCAPE-V2.md)、[方向 1 归档裁决](../../../../archive/coarse-to-fine-feature-expansion/IDEAS.md) 及 [ICCV-TASTE.md](../../../../../knowledge/venue-analysis/iccv-2027/ICCV-TASTE.md)（重点对照 R1–R5 红线）。
2. **2026-06 至 2026-12 增量防扎堆快检**：用 3–5 组朴素检索词排查“高分 ViT 极早期稀疏分流”“解耦通道/内容增强与独立空间位置分裂”“原生分辨率弹性粒度文档理解”的最新预印本，更新 `../versions/STATUS.md` 拥挤度分级。

### Phase 1：双路并行调研（2×`sol` 并行 → `A1` `sol` 审核）
- **`W1-EarlyViT-AddressContent`（`sol`，上限 ≤20 篇，跳过路 3 V2 已详核项）**：
  1. 深核 *RVLM*、*DVSP*、*Glance-ETD*、*PixelPrune*、*LLaVA-UHD v3* 在「何时增加新位置 vs 何时仅增强原位置特征」上的机制边界，以及它们在 OCRBench/密集文档上的真实 TTFT 退化原因；
  2. 检索 2024–2026-12 极早期 ViT 块级稀疏（如 *Faster ViT with Adaptive Patches*、*OneVision-Encoder*、*ViCO* 及最新动态 patchify/混合分辨率 ViT），特别关注无需全图跑完 ViT 的低成本结构。
- **`W1-LowCost-Primitives`（`sol`，上限 ≤12 篇）**：
  1. 跨界检索“不增序列长度的内容载荷增强”（局部特征打包、多层浅注入如 DeepStack 局部写回、多尺度特征融合）与“独立子地址分裂”（1→4 局部 M-RoPE / *PPE* 边界）；
  2. 检索极低 GPU·h（LoRA / 轻量路由头 / 冻结主干局部微调）在高分 MLLM 上改变视觉 token 组织时的收敛边界（结合 *Matryoshka* Table 11 与 *ViCO* Table 3 警示，严防陷入“大改表示却硬冻 LLM 导致暴跌”陷阱）。
- **`A1-Fact-Audit`（`sol`，独立干净上下文）**：核实近邻核心数字、一手页码与训练成本，修补盲区后放行 Phase 2。

### Phase 2：全链 TTFT 账本、5 道硬墙与低 GPU·h `Method` 起草（`W2-Method-Architect`，`astra`）
起草 **1–2 个真正具备 `L4` 潜力、低 GPU·h 可落地的完整 `Method`**（不凑数；若不成立允许诚实判无解），须全部过以下 **5 道硬墙**：
1. **「地址 vs 内容」交叉反转预测门**：必须构造可检验、可逐例定位的反转机制——相同额外时间下，明确预言哪类视觉输入“原槽补内容”严格优于“拆独立子地址”，哪类反之，并在自然数据上证明两种错误都占可观比例（防 *ICCV-TASTE* R1 区分度红线）；
2. **等实测 TTFT 反超直接缩图门（彻底攻破路 3 V2 157.9 vs 149.0 ms 困境）**：给出 1M / 2M / 4M 像素下 `浅层分流 + 局部高清块计算 + 宽支/LLM Prefill + Decode` 的显式 FLOPs 与延迟拆账，证明**去掉常驻全图窄支后**，实测 TTFT 真正低于或持平同质量整图缩小，且兼容 FlashAttention/SDPA 规整张量执行；
3. **跨层/隐藏预算透明与双向翻转门（`AGENTS.md §7 #1, #8`）**：若使用浅层注入/DeepStack 类“补内容”动作，必须公开每一层读取的源特征数、投影带宽和真实耗时（严禁宣称零成本）；细节恢复必须报告逐题“错→对”与“对→错”双向计数；
4. **低 GPU·h 适配与 Matched-Training 公平门（`AGENTS.md §7 #4`）**：明确主力方案的开放参数量、数据规模与 GPU·h（目标单臂 `≤ 20–60 A100/H100 GPU·h`），严禁靠“大改表示但不更新适配层”撞上 *Matryoshka/ViCO* 失配墙，也必须强制配齐**同初始化、同数据暴露、同算力、同可训参数量的单一固定策略（仅补内容 / 仅拆地址 / 直接缩图 / 能量路由）对照**；
5. **去能量错觉门**：严禁默认以像素方差/梯度/AC 能量作为分流器唯一信号，必须正面对比“能量/方差路由”与“错漏类型路由”在强干扰背景纹理（扫描网纹、密集条纹表格线）上的命中差异。

### Phase 3：增量完整查新与路线级裁决（`W3-Novelty-Scout` `sol` → `W3-Judge-Redteam` `astra`）
1. **`W3-Novelty-Scout`（`sol`）**：继承既有台账，仅补候选特有组合（2023–2026-12）的完整近邻查重。
2. **`W3-Judge-Redteam`（`astra`，独立干净上下文）**：执行 Stage A（Novelty `≥L3` 冲 `L4` + Falsifiability + Scope Gate + 5 道硬墙）、按 `Method` 公式 **`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`** 打分（单列 `T` 与 `R` 备注，另评 `ICCV-27 Venue Fit`），给路线级裁决；全灭时至多授权 `W2` 重构 1 轮，否则直接终止。

### Phase 4：低 GPU·h Pilot + Scaling 设计 → 撰写导读 → 独立终审（`W4` `sol` → 主进程写导读 → `A4` `astra` 终审）
1. **`W4-Exp-And-Scale-Designer`（`sol`，仅存活时启动）**：设计 `../../designs/03-EXPERIMENTS-AND-SCALING.md`——
   - **Tier-P（低 GPU·h 一刀证伪 Pilot，1–2×80GB，目标 `≤ 15–30 GPU·h`）**：① 先在自然高分文档配出“孤立细笔画”与“相邻多目标/行列归属”两类题，做免路由器的固定块 Oracle 交叉反转检验（验证动作空间本身值不值钱）；② 过关后跑轻量分流器 + 同训四臂最小原型（等时缩图 / 能量路由 / 单一动作 / 解耦双动作）；
   - **Tier-S（4–8×A100/H100 80GB 完整 Scaling 方案）**：拆清「小 GPU·h 主力完整主表（Qwen2.5-VL-7B / Qwen3-VL-8B，1M–2M 像素）」与「Scaling 扩展表（32B 模型 + 4M 超高分 + 多架构泛化 + 真机 B1/B8 TTFT）」两套明确预算；若源码插点/显存/TTFT 推翻假设，退回 `W3-Judge` 定向复议。
2. **主进程起草 `../../literature/READABLE-GUIDE.md`（`astra`）**：1.5–2 页平实中文，附统一 **「后 Fourier 4 路横向 PK 卡」**（含处置、拥挤度、新颖性、`N/S/P/C→V`、`T/R`、**主力 GPU·h 估算**、**Tier-P 证伪 GPU·h**、**Tier-S Scaling GPU·h**、最硬对手与相对赢面）。
3. **`A4-Final-Audit`（`astra`，独立干净上下文）**：在导读完成后终审全部文档、TTFT 与 GPU·h 账本、公平对照与导读真实性；主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）
1. **结局 A · Phase 0 红灯**：主进程将最接近完整工作交 `W1` 优先深核，自主收敛或提前产出终止版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体替代机制时主进程授权 `W2` 至多重构 1 轮并复评；否则跳过 `W4`，产出终止版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给路线首选 → `W4` 核查 Tier-P 低算力探针与 Tier-S Scaling 可行性（若推翻假设由 `W3-Judge` 复议）→ 主进程起草 `../../literature/READABLE-GUIDE.md` → `A4` 终审定稿。**终审定稿即全部完成，直接交付最终路线结论。**
