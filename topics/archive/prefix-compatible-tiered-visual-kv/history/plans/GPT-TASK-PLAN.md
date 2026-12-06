# 独立研究任务书（后 Fourier 路 3 / 4）：16K–128K 长视觉上下文的极低字节持久化分层缓存与 Prefix-Cache 兼容按问尾部精读

> **给执行主进程（GPT Orchestrator）的独立运行约定**：本任务**独立连续运行 Phase 0–4（已获连续执行授权）**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式（`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`），不引入段间人工选题暂停。主进程握有本路线内最终处置权（`推进` / `暂缓` / `终止`）。
> **核心定位与松绑声明**：本路线正式**放弃往固定 GDN 递归状态塞入频带读回的死胡同**，直接承接 [路线 2 V2 导读](../../../fourier-hybrid-linear-backbone/literature/READABLE-GUIDE-V2.md) 算出的硬核显存账本（Qwen3.5-9B/27B 在 128K 视觉上下文下的 Full KV 高达 **4–8 GiB/请求**，纯 Full-Attn 8B/32B 更高；而 128 页显式摘要目录表仅占 **0.141 MiB**）、[路线 1 V2 导读](../../../../candidates/fourier-any-budget-native-res/literature/READABLE-GUIDE-V2.md) 的**严格尾部零重算 KV 追加协议**，以及 [总版图方向 4](../../../../../knowledge/landscapes/2026-vtc-landscape.md) 的长上下文 Prefix-Cache 持久化缓存命题。本路线主打**免训 / 极低 GPU·h 轻校准主力方案 + 16K→128K / 7B→32B / 高并发完整 Scaling 规划**，非常适合小 GPU·h 条件下的高壁垒系统–算法联合突破。

---

## 0. 全局硬约束、资产复用边界与低 GPU·h + Scaling 双档原则

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 限定 **Tier 1（增量文献、显存/带宽系统建模与方法架构）+ Tier 2（极低算力真机账本先导与多卡长上下文 Scaling 协议、静态资产核查）**；严禁安装依赖、下载权重或启动 GPU 运行；未实跑命令标 `unverified`，显存/带宽/GPU·h 估测标 `estimate` 并写明计算依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` 及 `topics/` 下其他课题目录**严格只读，绝不改动**。
   - 严格标注 `primary-paper / secondary-relay / workspace-inference / estimate / local-measurement`；摘要仅作初筛，严禁冒充全文证据。
2. **只读复用资产与“禁回头路”黑名单**：
   - **直接只读复用（严禁重扫）**：
     - [路线 2 V2 导读](../../../fourier-hybrid-linear-backbone/literature/READABLE-GUIDE-V2.md) 与 [V2 方法裁决](../../../fourier-hybrid-linear-backbone/literature/02-SCALE-METHODS-AND-VERDICT-V2.md) 已核的三宿主五档 KV 账本（Qwen3.5-9B / 27B / 35B-A3B，1K–128K）、`0.141 MiB` 显式表底线，以及近邻 *DeltaS*、*HOLA*、*FlashCache*、*FreshMem*、*AdaCodec*、*SPECTRA-Flash*、*TACT-KV*；
     - [路线 1 V2 增量表](../../../../candidates/fourier-any-budget-native-res/literature/01-V2-DELTA-LANDSCAPE-V2.md) 已核多页与缓存强对手：*QV-PIC*（`2608.12121v1`，离线编译 72/120 DPI 视觉 KV 按问升档）、*Doc-V*\*（ACL 2026）、*Doc-REFRAG*（EMNLP 2026）、*LensVLM*（NeurIPS 2026）、*VisCo*（ACM MM 2026）、*SGLang RadixAttention*、*PKR+IVE*（`2606.26631v2`）；
     - [方向 1 归档裁决](../../../coarse-to-fine-feature-expansion/IDEAS.md) 已核 *Editable Video Context v2*（`2611.18718v2`）、*ShelfKV*（`2611.23769v1`）、*PatchKV*（`2609.26219v1`）；
     - `MLLM/`（只读）方向卡 `Q1.md` / `Q3.md` / `Q4.md` 与 *InfoFlow KV*（ICML 2026）、*ReToken*（NeurIPS 2026）。
   - **永久禁入黑名单**：
     1. 禁止把场景降回常规单图 576-token 多轮复用（已被大盘陷阱 2 证伪：单图 KV 仅 ~32 MB，系统开销反超直读）；必须严格锚定 **16K–128K 视觉 token（50–128 页长文档 / 多图集 / 高并发服务）**；
     2. 禁止试图把精确视觉索引强塞进 GDN/Mamba 固定递归态（已被路 2 V2 的 `0.141 MiB` 显式表与 64 槽哈希冲突彻底判死）；
     3. 禁止使用前置问题剪枝（如在层 0 破坏共享前缀，直接击穿 Prefix Caching）；
     4. 禁止在离线预计算全量高分 KV 却隐瞒冷启动编解码、主机内存占用或 CPU→GPU PCIe 搬运耗时；
     5. 禁止跨多轮混入前轮检索或历史答案的间接泄露（严守 `Q1`/`Q3` 隔离协议）。
3. **低 GPU·h 优先 + 完整 Scaling 双档设计原则（用户明确偏好）**：
   - **主力方案（Low-GPU·h First）**：本路线天然最契合**小 GPU·h 偏好**——优先追求 **Training-free / Calibration-only（0–5 GPU·h）或极轻量低秩/投影适配（≤ 10–30 GPU·h）** 即可在现成开源长上下文模型（Qwen3-VL-8B、Qwen3.5-9B）上直接部署运行的持久化缓存与尾部精读协议。
   - **两级验证分档**：
     - **Tier-P（极低算力一刀证伪 Pilot，1–2×80GB，`≤ 5–15 GPU·h`）**：在真实 50–128 页多轮异问文档基准（如 MMLongBench-Doc / 多轮配对异问切分）上，严格封顶单请求 HBM（如 128–256 MiB），正面实测“极低字节共享持久化前缀 + 按问局部尾部精读”与「0.141 MiB 显式缩图目录 + 原图局部裁块重编」「*QV-PIC* 式多档预编译 KV」「纯 KV 压缩（如低位宽/低秩）」在**冷启动 `N=1` 与热多轮 `N=3,5,10`** 下的准确率与真实端到端墙钟（含 PCIe）；若在全部轮次均输给“显式缩图目录 + 局部裁块”，当场止损。
     - **Tier-S（4–8×A100/H100 80GB 完整 Scaling 蓝图）**：系统扩展至 **上下文长度（16K → 32K → 64K → 128K）、模型规模与架构族（纯 Full-Attn Qwen3-VL-8B/32B + 3:1 混合 Qwen3.5-9B/27B）与高并发吞吐（Batch 1 → 8 → 32 在固定 GPU HBM 下的有效 QPS 与首尾轮延迟）**。
4. **核心探索切口与与其他 3 路的正交边界**：
   - **本路聚焦**：16K–128K 长视觉上下文、多轮异问与高并发场景下的**持久化分层视觉 KV 缓存架构 + 兼容 Prefix Caching 的几何一致尾部按需物化/精读**（同时覆盖纯 Full-Attn 与 GDN+Full 混合架构）。
   - **与其他 3 路正交分工**：不做单图 ViT 浅层地址/内容解耦早压（路 1），不做长视频 DiT 生成（路 2），不做大规模多预算 GRPO/自蒸馏全局稀疏后训练（路 4）。
   - **建议重点推演的 2–3 个候选切口**：
     - `C1` **三层严格分层存储 + 零失效 Prefix-Cache 尾部精读**：L0（<1 MiB 亚兆级显式多尺度页/块摘要表，永驻 HBM 用于极速跨页定位）+ L1（极低字节常驻共享前缀 KV：经跨头低秩/量化压缩且严格问题无关，原生兼容 RadixAttention 多轮零重算复用）+ L2（主机内存/轻量压缩原图或浅层特征池，仅在首轮/某轮问题出现局部证据歧义时，**不重算整页、不破坏 L1 前缀 KV**，仅按需物化少量局部高清块作为临时后缀追加，答完即释放临时后缀 KV，HBM 始终硬封顶）。
     - `C2` **跨架构统一的尾部局部回读几何一致性（M-RoPE / 跨页锚点保持）**：正面解决 *InfoFlow KV* 指出的分块 RoPE 几何错位与 *Editable Video Context v2* 暴露的原位改写 vs 尾部追加冲突——研究无需重算旧后缀 KV 即可让模型把尾部追加的局部高清块准确绑定到 L1 共享前缀中对应页码与二维坐标的极简机制（零训练或极轻校准）。
     - `C3` **冷启动免全页高分编码的“低清常驻 + 局部惰性高分物化”**：彻底避开路 1 V2“冷启动先跑 50 页高分 ViT”的死穴与 *QV-PIC*“离线预编译多档全层 KV”的存储/搬运重担，正面测出 `N=1`（首次上传新 PDF）到 `N=10`（多轮异问）的全周期摊销赢面。
5. **并发、单写者与模型分派**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（上限 ≤ 3）；子代理不再派发下级代理；主进程统一写盘。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、路线处置与起草 `../../literature/READABLE-GUIDE.md` | 串行主控 | **`gpt-6.2-astra (high)`** | 只读继承路 1/2 V2 资产与 `Q1/Q3/Q4` 边界、Phase 0 防扎堆快检、文档总装，握有红灯处置、至多 1 轮重构授权、是否启动 `W4` 与最终「推进/暂缓/终止」定论权 |
| `W1-LongCtx-VisualKV` | Phase 1（增量扫长视觉 KV 压缩、Prefix-Cache 复用、多页文档 RAG 缓存系统） | 与 `W1-System-Primitives` 并行 | `gpt-6.2-sol (high)` | 深核 *QV-PIC / InfoFlow KV / ReToken / SPECTRA-Flash / ShelfKV / Doc-V\* / Doc-REFRAG* 并在 2024–2026-12 增量查漏（上限 ≤20 篇） |
| `W1-System-Primitives` | Phase 1（跨界检索长文本分层 KV 卸载、RadixAttention 视觉适配、RoPE 重绑/位置锚定原语） | 与 `W1-LongCtx` 并行 | `gpt-6.2-sol (high)` | 补齐 CacheGen / CacheBlend / vLLM EPD / 跨头低秩 KV 压缩与无重算几何绑定原语（上限 ≤12 篇） |
| `A1-Fact-Audit` | Phase 1 审核（核查 *QV-PIC / InfoFlow KV / SPECTRA* 字节账本、PCIe 搬运与 RoPE 口径） | 独立干净上下文 | `gpt-6.2-sol (high)` | 严查隐瞒 metadata 字节、离线预处理时间与历史答案泄露问题 |
| **`W2-Method-Architect`** | Phase 2（16K–128K HBM/PCIe/TTFT 全账本、5 道硬墙推演、起草 1–2 个低 GPU·h `L4` 潜力 `Method`） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：设计免训/轻校准即可运行的持久化分层缓存+严格尾部局部精读方案，正面压过 *QV-PIC* 与显式表+裁块基线 |
| `W3-Novelty-Scout` | Phase 3a（继承路 1/2 V2 + 本路 `W1` 台账，仅补候选特有组合的增量查重） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准排查 2023–2026-12 Prefix-Cache 兼容分层视觉 KV + 按问尾部局部精读完整对手 |
| **`W3-Judge-Redteam`** | Phase 3b（完整 Δ 裁决、5 道硬墙审查、Scope Gate、Method 评分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：严查相对“显式目录+局部原图裁块”“*QV-PIC*”与“纯 KV 压缩”的实测总账赢面；全灭时至多授权重构 1 轮 |
| `W4-Exp-And-Scale-Designer` | Phase 4a（核查极低算力 Tier-P 实测账本 + 4–8 卡 128K/32B/高并发 Tier-S Scaling 设计） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 核实 Qwen3-VL / Qwen3.5 与 SGLang/vLLM 缓存钩子、多轮无泄露评测切分、HBM/PCIe 实测协议；若不可行退回 `W3-Judge` 复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部文档、字节/PCIe/摊销账本与导读真实性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：终审冷热启动拐点、metadata 全口径字节、混合架构 vs 全注意力架构分开核算与导读结论 |

---

## 1. 目标交付物清单（全部落盘于 `topics/archive/prefix-compatible-tiered-visual-kv/`）

| 文件 | 阶段 / 负责人 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS.md` | 立项建档，全程更新 | 路 1/2 V2 继承账本与禁入黑名单、Phase 0 防扎堆快检结果、审核纠错链与最终恢复点 |
| `../../literature/01-LANDSCAPE-AND-PRIMITIVES.md` | Phase 1（主进程合并） | 顶部 1 页核心摘要 + ① 长视觉 KV 压缩与多页缓存系统增量台账（≤20 篇）+ ② 分层缓存/RadixAttention/RoPE 重绑系统原语库（≤12 篇） |
| `../../literature/02-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟裁决表」+ **16K–128K 全口径资源账本（HBM 含 metadata + Host RAM + PCIe 搬运 + N=1..10 轮摊销延迟）** + 5 道硬墙推演 + 1–2 个低 GPU·h 完整 `Method` + 完整近邻 Δ 矩阵、Scope Gate、Method 评分与**路线级裁决** |
| `03-EXPERIMENTS-AND-SCALING.md` | Phase 4a（仅存活时产出） | **两级验证与 Scaling 设计**：① **Tier-P（1–2×80GB，≤5–15 GPU·h）**：50–128 页多轮异问无泄露切分 + 硬封顶 256 MiB HBM 下的真机冷热对比探针；② **Tier-S（4–8×A100/H100 80GB）**：16K→128K 长度缩放、Qwen3-VL-8B/32B + Qwen3.5-9B/27B 双架构家族、Batch 1→32 高并发吞吐与逐例视觉证据定位表（命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **1.5–2 页高信噪比决策导读**：① 一句话结论与长上下文显存死结；② 大白话讲清三层缓存与零重算尾部精读如何同时压过 *QV-PIC* 和“显式目录+裁块”；③ 免训/极低 GPU·h 主力成本 vs 4–8 卡 128K/高并发 Scaling 成本；④ 顶会适配说明（MLSys/NeurIPS/ICML 强项 + CV 顶会视觉证据补强）；⑤ **统一「后 Fourier 4 路横向 PK 卡」** |

---

## 2. 分阶段任务编排

### Phase 0：只读继承与防扎堆快检（主进程直执，`astra`）
1. 只读复核 [路线 2 V2 导读](../../../fourier-hybrid-linear-backbone/literature/READABLE-GUIDE-V2.md)、[路线 1 V2 导读](../../../../candidates/fourier-any-budget-native-res/literature/READABLE-GUIDE-V2.md)、[总版图方向 4](../../../../../knowledge/landscapes/2026-vtc-landscape.md) 及只读 `MLLM/` 方向卡 `Q1.md` / `Q3.md` / `Q4.md` 与 `wiki/efficiency/Resource-Ledger.md`。
2. **2026-06 至 2026-12 增量防扎堆快检**：重点查“Prefix-Cache 兼容视觉 KV 压缩”“多页文档多轮异问分层缓存”“128K 视觉 KV 卸载与按需局部尾部追加”，更新 `../versions/STATUS.md` 拥挤度分级。

### Phase 1：双路并行调研（2×`sol` 并行 → `A1` `sol` 审核）
- **`W1-LongCtx-VisualKV`（`sol`，上限 ≤20 篇，跳过既有已详核项）**：
  1. 深核 *QV-PIC*、*InfoFlow KV*、*ReToken*、*Doc-V*\*、*Doc-REFRAG*、*VisCo*、*SPECTRA-Flash*、*TACT-KV*、*ShelfKV* 的全口径字节（是否漏算索引/metadata）、冷启动是否预编码全页高分、以及多轮异问时前缀缓存命中率；
  2. 检索 2025–2026-12 面向 50–128 页长文档或高并发 MLLM Serving 的视觉 KV 压缩与缓存新作。
- **`W1-System-Primitives`（`sol`，上限 ≤12 篇）**：
  1. 跨界检索 LLM Serving 中的 Prefix-Cache 分层存储（SGLang RadixAttention / vLLM EPD / LMCache / CacheBlend / CacheGen）在多模态场景下的最新适配与瓶颈；
  2. 检索极低字节视觉 KV 编码（跨头/跨层低秩共享、低位宽非均匀量化、仅保留稀疏锚点 KV）与尾部追加 RoPE 几何绑定原语。
- **`A1-Fact-Audit`（`sol`，独立干净上下文）**：核实字节算术、冷热启动分界、以及纯 Full-Attn vs GDN+Full 混合模型的 KV 公式区分（严禁混用纯 MHA 公式），确认无误后放行 Phase 2。

### Phase 2：全口径系统账本、5 道硬墙与低 GPU·h `Method` 起草（`W2-Method-Architect`，`astra`）
起草 **1–2 个以“免训或极低 GPU·h 轻校准”为主力、具备 `L4` 潜力的完整 `Method`**，须全部过以下 **5 道硬墙**：
1. **反“显式目录 + 原图局部裁块”守门员门**：必须正面回答并量化对比——既然 128 页显式摘要目录仅占 `0.141 MiB`，为什么不能干脆“只在 GPU 留 0.141 MiB 缩略表，每问检索命中 2–4 页再现算高分”？你的持久化 L1 前缀 + 尾部精读必须在**跨页综合理解题（单靠 2–4 页局部裁块答错）**、**多轮异问总延迟（$N=1,3,5,10$）**与**高并发吞吐**上拿出清晰不可替代优势；
2. **全口径显存与搬运透明门（`AGENTS.md §7 #1, #7`）**：单请求 HBM 必须把 L0 目录、L1 压缩 KV、所有量化/低秩 metadata、临时 L2 尾部 KV 峰值全部入账；同时单列 Host RAM 占用、CPU→GPU PCIe 带宽耗时与冷启动首次建库时间；
3. **无历史泄露的多轮异问隔离门（`MLLM Q1/Q3`）**：多轮测试严禁让上一问的答案或上一问取回的高分片段悄悄留在上下文中帮下一问作弊；必须区分「同文档独立异问多轮复用（只共享视觉前缀）」与「连续追问多轮」两类协议；
4. **双架构统一验证门**：明确分别核算并支持 **纯 Full-Attn 长上下文底座（Qwen3-VL-8B/32B）** 与 **3:1 混合线性/全注意力底座（Qwen3.5-9B/27B）**，避免绑定单一脆弱架构假设；
5. **视觉证据可定位门（兼顾 CV/ML 审稿标准）**：不仅报系统延迟与总分，须能逐页/逐区定位在严格 256 MiB HBM 封顶下，哪些跨页小字/图表数值因尾部按需精读被救回，同时统计“错→对”与“对→错”双向计数。

### Phase 3：增量完整查新与路线级裁决（`W3-Novelty-Scout` `sol` → `W3-Judge-Redteam` `astra`）
1. **`W3-Novelty-Scout`（`sol`）**：继承既有台账，仅补候选特有组合（2023–2026-12）的完整近邻查重。
2. **`W3-Judge-Redteam`（`astra`，独立干净上下文）**：执行 Stage A（Novelty `≥L3` 冲 `L4` + Falsifiability + Scope Gate + 5 道硬墙）、按 `Method` 公式 **`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`** 打分（单列 `T` 与 `R` 备注），给路线级裁决；全灭时至多授权 `W2` 重构 1 轮，否则直接终止。

### Phase 4：低算力实测探针 + Scaling 设计 → 撰写导读 → 独立终审（`W4` `sol` → 主进程写导读 → `A4` `astra` 终审）
1. **`W4-Exp-And-Scale-Designer`（`sol`，仅存活时启动）**：设计 `03-EXPERIMENTS-AND-SCALING.md`——
   - **Tier-P（低 GPU·h 一刀证伪，1–2×80GB，≤5–15 GPU·h）**：构造 50–128 页无泄露多轮异问基准切片（含跨页综合题 + 单页细字题），在 256 MiB HBM 硬顶下实测本方法 vs “0.141 MiB 显式表+按问现算” vs “*QV-PIC* 式多档预编译” vs “纯 KV 压缩”的 `N=1,3,5,10` 准确度与墙钟拐点；
   - **Tier-S（4–8×A100/H100 80GB 完整 Scaling 方案）**：覆盖 16K→128K 长度、Qwen3-VL-8B/32B + Qwen3.5-9B/27B 双架构、Batch 1→32 高并发服务 QPS 与冷热混合流量压测；若缓存挂钩/PCIe/RoPE 账翻车，退回 `W3-Judge` 定向复议。
2. **主进程起草 `../../literature/READABLE-GUIDE.md`（`astra`）**：1.5–2 页平实中文，附统一 **「后 Fourier 4 路横向 PK 卡」**。
3. **`A4-Final-Audit`（`astra`，独立干净上下文）**：在导读完成后终审全部文档、全口径字节/PCIe/多轮摊销账本与导读真实性；主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）
1. **结局 A · Phase 0 红灯**：主进程将最接近完整工作交 `W1` 优先深核，自主收敛或提前产出终止版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体替代机制时主进程授权 `W2` 至多重构 1 轮并复评；否则跳过 `W4`，产出终止版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给路线首选 → `W4` 核查 Tier-P 低算力探针与 Tier-S Scaling 可行性（若推翻假设由 `W3-Judge` 复议）→ 主进程起草 `../../literature/READABLE-GUIDE.md` → `A4` 终审定稿。**终审定稿即全部完成，直接交付最终路线结论。**
