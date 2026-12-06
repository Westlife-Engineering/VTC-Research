# 独立研究任务书（后 Fourier 路 4 / 4 · 高撞车预警）：面向物理不可逆块稀疏的端到端视觉稀疏塑形

> **给执行主进程（GPT Orchestrator）的独立运行约定**：本任务**独立连续运行 Phase 0–4（已获连续执行授权）**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式（`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`），不引入段间人工选题暂停。主进程握有本路线内最终处置权（`推进` / `暂缓` / `终止`）。
> **核心定位与高撞车预警声明**：本路线承接 [总版图 T1 方向 2](../../../../../knowledge/landscapes/2026-vtc-landscape.md)（*Sparsity Forcing* 范式），但**前置已发现重大 2026 下半年撞车线索**——[路线 1 V2 增量表](../../../../candidates/fourier-any-budget-native-res/literature/01-V2-DELTA-LANDSCAPE-V2.md) 核出 ***SCOPD***（`2609.34044v1`，稀疏上下文 on-policy 自蒸馏，仅需 `4×L40 × 14 h ≈ 56 L40 GPU·h`，同文对比 EPIC/SFT/GRPO）、***GRIP-VLM***（`2605.13375v1`）、***MARC***（ICLR 2026）、***Rescuing Your Pruning***（`2610.33688v1`），且 *Sparsity Forcing* 正式版附录 Alg.1 已描述 token 级稀疏 prefill 与压缩存储。因此**严禁把本路线做成“LoRA 省钱版 Sparsity Forcing + 驱逐 KV”的 `L2` 工程减配**；本任务必须在 Phase 0/1 先把上述近邻剥干净，正面冲刺**「低 GPU·h 下面向硬件物理不可逆块稀疏/早期驱逐 + 推理期连续可控预算前沿的视觉稀疏塑形新机制」**；若 Phase 0/3 核实缺口已被彻底闭合，**允许干净熔断止损**。

---

## 0. 全局硬约束、资产复用边界与低 GPU·h + Scaling 双档原则

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 限定 **Tier 1（深度撞车审计、训练机制推演与方法设计）+ Tier 2（低算力 Matched-Training 证伪先导与多卡 Scaling 协议、静态资产核查）**；严禁安装依赖、下载权重或启动 GPU 运行；未实跑命令标 `unverified`，显存与 GPU·h 估测标 `estimate` 并写明计算依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` 及 `topics/` 下其他课题目录**严格只读，绝不改动**。
   - 严格标注 `primary-paper / secondary-relay / workspace-inference / estimate / local-measurement`；摘要仅作初筛，严禁冒充全文证据。
2. **只读复用资产与“禁回头路”黑名单**：
   - **直接只读复用（严禁重扫）**：
     - [路线 1 V2 增量表](../../../../candidates/fourier-any-budget-native-res/literature/01-V2-DELTA-LANDSCAPE-V2.md) 已核压缩后训练近邻：*Sparsity Forcing*（ICLR 2026，883 A100·h，24.7% token 保 OCRBench 847 vs 845，§3.2 保全量 KV，附录 Alg.1 稀疏 prefill）、*SCOPD*（`2609.34044v1`，~56 L40·h）、*EPIC*（NeurIPS 2025，~97.6 A100·h）、*GRIP-VLM*（`2605.13375v1`）、*MARC*（ICLR 2026）、*TPRL*（外部逐 token RL 掩码器反面教材）；
     - [路线 3 V2 增量表](../../../../candidates/fourier-channel-space-asymmetric/literature/01-DELTA-LANDSCAPE-V2.md) 与 [EPIC-SYNTHESIS.md](../../../../../knowledge/classic-vtc/EPIC-SYNTHESIS.md) 已核的 *Rescuing Your Pruning*（Table 2 四状态恢复归因：直接剪 65.1 → dense 续训再剪 72.5 → 带剪续训 87.5）、*RUTA*（`2608.04132v1`）、*LLaVolta*、*Matryoshka*。
   - **永久禁入黑名单**：
     1. 禁止走 *TPRL* 式“用外部 RL 策略网络预测 576+ 维逐 token 二值掩码”的笨重范式（已被大盘陷阱 4 证伪）；
     2. 禁止仅把 *Sparsity Forcing* 从全参换成 LoRA 或把解码稀疏换成物理驱逐却讲不出相对 *SCOPD* + *Rescuing* + *Sparsity Forcing Alg.1* 的实质新机制（必判 `L2` 撞车）；
     3. 禁止不设“同初始化、同数据暴露、同算力”的 Matched-Training 对照（严防把指令/推理数据红利伪装成稀疏塑形收益）；
     4. 禁止放任模型通过缩短输出长度（CoT 变短）制造“总耗时下降”的奖励黑客假象（`AGENTS.md §7 #7`）。
3. **低 GPU·h 优先 + 完整 Scaling 双档设计原则（用户明确偏好）**：
   - **主力方案（Low-GPU·h First）**：严格以 ***SCOPD*（~56 L40·h）与 *EPIC*（~97.6 A100·h）为算力上限标杆**，主力单臂训练目标锁在 **`≤ 20–50 A100/H100 GPU·h`**（1–4×80GB，优先低秩/关键注意力层适配或高效 on-policy 自蒸馏/稀疏塑形，绝不碰 883 A100·h 全参重训）。
   - **两级验证分档**：
     - **Tier-P（低算力一刀证伪 Pilot，2–4×80GB，目标 `≤ 20–40 GPU·h`）**：在 Qwen2.5-VL-7B / Qwen3-VL-8B 上固定同一硬件友好的物理不可逆块稀疏算子（真正提前释放 Prefill 与 KV 显存、兼容 FlashAttention）和同一小规模训练预算（如 10k–20k 样本），正面硬刚「同暴露 Dense SFT 后硬剪」「同暴露静态带剪 SFT（*Rescuing* 配方）」「同暴露 *SCOPD* 配方」与「本方法」，重点检验在 **10%–25% 物理块稀疏下的 OCRBench / DocVQA / 通用问答净差** 与 **实际注意力熵/块集中度塑形信号**；若无法稳定拉开与同暴露 *SCOPD* / 带剪 SFT 的差距，当场止损。
     - **Tier-S（4–8×A100/H100 80GB 完整 Scaling 蓝图）**：在主力低 GPU·h 机制通过后，规划 **模型尺度（7B/8B → 32B）、分辨率尺度（常规 → 2M 像素高分文档与多页长上下文）、跨架构（Qwen2.5-VL / Qwen3-VL / InternVL3）与连续预算前沿（10%–50% 单权重弹性切换）** 的完整主表与真机 Prefill/KV/Decode 全链加速评测。
4. **核心探索切口与与其他 3 路的正交边界**：
   - **本路聚焦**：通过**低成本后训练/稀疏塑形（Training-time Sparsity Shaping）**，让 MLLM 自身把视觉信息集中到**硬件原生可物理释放的粗块/早层驱逐边界**内，同时解决 *Sparsity Forcing*（保留全量 KV + 单一静态阈值 $p$ + 883 GPU·h）与 *SCOPD*（依赖测试期既有外部剪枝器，未能重塑硬件友好物理块结构）的共同未解矛盾。
   - **与其他 3 路正交分工**：不改动 ViT 内部架构做双支地址/内容解耦（路 1），不做长视频 DiT 生成（路 2），不做多轮持久化分层 KV 缓存与主机卸载系统（路 3）。
   - **建议重点深挖的 2–3 个高杠杆机制切口（仅在 Phase 0/1 确认未被覆盖时推进）**：
     - `C1` **物理不可逆块稀疏的梯度可导/On-Policy 联合塑形（Block-Coherent Sparsity Shaping）**：散点 token 驱逐即使在 *Sparsity Forcing* Alg.1 里也面临块内碎片化、不友好 FlashAttention 块内核以及 2×2/窗口空间破碎（撕裂 OCR 连续字行）；将塑形目标直接对齐**连续硬件块（如 16/32/64-token 空间连续块或层间单调块驱逐）**，迫使 LLM 浅层在物理丢弃发生前把关键跨块语义汇总进少量连续锚块，实现真机 Prefill + KV + Decode 三重同步收益与零 OCR 塌缩。
     - `C2` **单权重连续预算前沿的硬件感知稀疏塑形（Hardware-Budget-Conditioned Shaping）**：*Sparsity Forcing* 推理只用单一固定 $p=0.975$ 阈值，无法按需切换确定物理延迟/显存档位；探索在极低 GPU·h 下用确定物理块保留率 $r \in \{10\%, 20\%, 35\%, 50\%\}$ 的多预算联合塑形（结合 on-policy 自蒸馏降低 GRPO 方差与算力），让单一 LoRA 权重在任意目标物理预算下均逼近对应专训上限。
     - `C3` **“LoRA 能否真正训尖 MLLM 注意力熵”的底层机制突破**：先回答一个极关键且可能推翻简单 LoRA 的科学问题——只更新 Q/K/V/O LoRA 能否像全参 *Sparsity Forcing* 一样系统性压低视觉注意力熵并把 OCR 证据集中到少数物理块？若常规 LoRA 容量不足或只学到“降输出长度/偏置”，需要什么精准最小参数集（如仅解冻特定浅层注意力投影或门控）才能以 `<1/15` 算力复现甚至超越全参塑形？
5. **并发、单写者与模型分派**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（上限 ≤ 3）；子代理不再派发下级代理；主进程统一写盘。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、高危撞车门控与起草 `../../literature/READABLE-GUIDE.md` | 串行主控 | **`gpt-6.2-astra (high)`** | Phase 0 严查 *SCOPD/GRIP-VLM/Sparsity Forcing Alg.1* 撞车、文档总装，握有提前熔断红灯权、至多 1 轮重构授权与最终定论权 |
| `W1-SparsePostTrain` | Phase 1（深核 *Sparsity Forcing / SCOPD / EPIC / GRIP-VLM / MARC / Rescuing* 源码与全文细节） | 与 `W1-BlockSparse-Primitives` 并行 | `gpt-6.2-sol (high)` | 逐篇剥清 2024–2026-12 压缩感知后训练、on-policy 稀疏蒸馏与 RL 视觉剪枝的精确边界（上限 ≤20 篇） |
| `W1-BlockSparse-Primitives` | Phase 1（跨界检索硬件原生块稀疏注意力、物理早层 KV 驱逐、低秩注意力熵塑形原语） | 与 `W1-SparsePostTrain` 并行 | `gpt-6.2-sol (high)` | 补齐原生块稀疏内核（NSA/MoBA/Block-Sparse FA）、低方差 on-policy 蒸馏与注意力集中化原语（上限 ≤12 篇） |
| `A1-Fact-Audit` | Phase 1 审核（重点严查 *SCOPD*、*Sparsity Forcing Alg.1* 与 *Rescuing* 的真实边界） | 独立干净上下文 | `gpt-6.2-sol (high)` | 核实是否有新预印本已覆盖“低成本物理块稀疏塑形”，杜绝自欺欺人硬推 |
| **`W2-Method-Architect`** | Phase 2（训练算力账本、5 道硬墙推演、起草 1–2 个与 *SCOPD* 有本质区分的低 GPU·h `Method`） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：构造真正脱离“LoRA 版 Sparsity Forcing”的物理块稀疏塑形原语；若无本质增量则诚实报告 |
| `W3-Novelty-Scout` | Phase 3a（继承路 1 V2 + 本路 `W1` 台账，重点针对候选组合做增量查重） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准排查 2023–2026-12 硬件块稀疏 VLM 后训练、on-policy 块驱逐与 LoRA 注意力塑形近邻 |
| **`W3-Judge-Redteam`** | Phase 3b（完整 Δ 裁决、反撞车与反数据红利门、Scope Gate、Method 评分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：严防被 *SCOPD* + *Rescuing* + *Sparsity Forcing* 夹杀成 `L2`；全灭时至多授权重构 1 轮，不行即果断终止 |
| `W4-Exp-And-Scale-Designer` | Phase 4a（核查低 GPU·h Tier-P Matched 对照 + 4–8 卡 Scaling 主表） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 核实块稀疏内核/FlashAttention 兼容、LoRA/局部解冻显存与 GPU·h、*SCOPD* 同暴露复现边界；若不可行退回 `W3-Judge` 复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部文档、训练算力账本、防奖励黑客协议与导读真实性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：终审 Matched-Training 公平锁、生成长度护栏、真机 Prefill/KV/Decode 拆分与导读结论 |

---

## 1. 目标交付物清单（全部落盘于 `topics/archive/hardware-sparse-forcing-vtc/`）

| 文件 | 阶段 / 负责人 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS.md` | 立项建档，全程更新 | 高撞车预警基线、Phase 0 深度撞车快检结论（含 *SCOPD / GRIP-VLM / Sparsity Forcing Alg.1* 剥离）、审核纠错链与最终恢复点 |
| `../../literature/01-LANDSCAPE-AND-PRIMITIVES.md` | Phase 1（主进程合并） | 顶部 1 页核心摘要 + ① 视觉压缩后训练/RL/自蒸馏完整台账（≤20 篇）+ ② 硬件原生块稀疏与注意力熵塑形原语库（≤12 篇） |
| `../../literature/02-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟裁决表」+ **训练算力与真机 Prefill/KV/Decode 收益双账本** + 5 道硬墙推演 + 1–2 个低 GPU·h 完整 `Method`（或诚实判无解）+ 完整近邻 Δ 矩阵、Scope Gate、Method 评分与**路线级裁决** |
| `03-EXPERIMENTS-AND-SCALING.md` | Phase 4a（仅存活时产出） | **两级验证与 Scaling 设计**：① **Tier-P（2–4×80GB，≤20–40 GPU·h）**：固定物理块稀疏算子 + 10k–20k 样本四臂 Matched-Training（Dense SFT 后剪 / 静态带剪 SFT / *SCOPD* / 本方法）+ 注意力熵与物理块集中度探针；② **Tier-S（4–8×A100/H100 80GB）**：主力低 GPU·h 全表 + 7B/8B→32B、2M 像素高分文档、跨架构（Qwen2.5/3-VL / InternVL3）与 10%–50% 连续预算 Scaling（命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **1.5–2 页高信噪比决策导读**：① 先答最关键问题——面对 *SCOPD* 与 *Sparsity Forcing*，本路是否存活还是果断止损；② 若存活，大白话讲清硬件块稀疏塑形相对 *SCOPD/Rescuing* 的实质增量；③ 低 GPU·h 主力成本 vs 4–8 卡 Scaling 成本；④ 防数据红利与防长度黑客铁律；⑤ **统一「后 Fourier 4 路横向 PK 卡」** |

---

## 2. 分阶段任务编排

### Phase 0：高危撞车深查与防扎堆快检（主进程直执，`astra`）
1. 只读复核 [总版图方向 2](../../../../../knowledge/landscapes/2026-vtc-landscape.md)、[路线 1 V2 增量表](../../../../candidates/fourier-any-budget-native-res/literature/01-V2-DELTA-LANDSCAPE-V2.md) 中关于 *Sparsity Forcing / SCOPD / EPIC / GRIP-VLM / MARC* 的记录，以及 [EPIC-SYNTHESIS.md](../../../../../knowledge/classic-vtc/EPIC-SYNTHESIS.md) 中 *Rescuing Your Pruning* Table 2 归因表。
2. **高强度防扎堆快检（2026-05 至 2026-12）**：重点查“on-policy self-distillation visual token pruning”“block-sparse VLM post-training”“GRPO / RL physical KV eviction MLLM”“LoRA attention sparsity forcing”；若发现完整覆盖则直接在 `../versions/STATUS.md` 标红灯并按结局 A 处置，绝不强行凑题。

### Phase 1：双路并行调研（2×`sol` 并行 → `A1` `sol` 审核）
- **`W1-SparsePostTrain`（`sol`，上限 ≤20 篇）**：
  1. 精读一手正文：*SCOPD*（`2609.34044v1` 全算法、训练开销与底层剪枝器假设）、*Sparsity Forcing*（正版 §3.2 vs 附录 Alg.1 物理驱逐边界与 883 GPU·h 来源）、*GRIP-VLM*、*EPIC*、*Rescuing Your Pruning*、*RUTA*；
  2. 补查 2025–2026-12 最新 RL/自蒸馏压缩感知后训练 VLM 论文，建立完整的「训练开销 × 物理释放程度（Prefill/KV/Decode）× OCR 保持 × 推理预算弹性」四维矩阵。
- **`W1-BlockSparse-Primitives`（`sol`，上限 ≤12 篇）**：
  1. 跨界检索 LLM/VLM 中的原生块稀疏训练与硬件内核（如 *NSA / MoBA / Block-Sparse FlashAttention / FlexAttention*），核清块粒度（16/32/64）在 A100/H100 上的真机提速门槛；
  2. 检索低秩适配（LoRA / DoRA / 局部层解冻）能否重塑注意力分布/稀疏性的理论与实证研究，及防止 RL 缩短输出长度黑客的约束方法。
- **`A1-Fact-Audit`（`sol`，独立干净上下文）**：严核 *SCOPD* 与 *Sparsity Forcing Alg.1* 是否已经封死主要增量空间，核验所有 GPU·h 与真机加速口径后放行 Phase 2。

### Phase 2：双账本、5 道硬墙与低 GPU·h `Method` 起草（`W2-Method-Architect`，`astra`）
起草 **1–2 个真正与 *SCOPD / Rescuing / Sparsity Forcing* 拉开代差的低 GPU·h `Method`**（若无本质增量，诚实判无解），须全部过以下 **5 道硬墙**：
1. **反 *SCOPD* / *Sparsity Forcing* 撞车门**：必须明示删掉黑话后相对 *SCOPD*（56 L40·h on-policy 自蒸馏）、*Rescuing*（压缩感知 SFT）和 *Sparsity Forcing*（多预算 GRPO + Alg.1）的核心机制差值，并写出**在相同训练预算、相同底层物理块稀疏算子下**两者的可证伪分歧预测；
2. **真机物理释放三账门（Prefill + KV HBM + Decode）**：严禁保留 100% Full KV；必须实现真正的物理块驱逐或硬件原生块稀疏，在 FlashAttention/FlexAttention 下拆出真实 Prefill、Decode 延迟与峰值 KV 显存，并验证 10%–25% 保留率下 OCRBench/DocVQA 无明显塌缩；
3. **小 GPU·h 预算红线门**：主力单臂训练算力必须明确控制在 **`≤ 20–50 A100/H100 GPU·h`**（给出 token 吞吐、步数、batch、rollout 数与梯度更新量估算依据），并从机制上解释为何低秩/局部层适配足以（或如何改造以）重塑注意力集中度；
4. **反数据红利与反长度黑客门（`AGENTS.md §7 #4, #7`）**：强制设计四状态 Matched-Training 归因对照（原始模型硬剪 / 同暴露 Dense 续训后剪 / 同暴露静态带剪 SFT / 同暴露 *SCOPD* / 本方法），并在所有对比中同步报告**平均生成长度与 token/s**，杜绝靠缩短回答刷总延迟；
5. **高分辨率与连续预算前沿门**：检验单一训练权重能否覆盖 10%–50% 多个确定物理预算档位，且在 1M–2M 像素密集文档上不因块裁剪撕裂连续文字行。

### Phase 3：增量完整查新与路线级裁决（`W3-Novelty-Scout` `sol` → `W3-Judge-Redteam` `astra`）
1. **`W3-Novelty-Scout`（`sol`）**：继承既有台账，仅补候选特有组合（2023–2026-12）的完整近邻查重。
2. **`W3-Judge-Redteam`（`astra`，独立干净上下文）**：执行 Stage A（Novelty `≥L3` 冲 `L4` + Falsifiability + Scope Gate + 5 道硬墙）、按 `Method` 公式 **`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`** 打分（单列 `T` 与 `R` 备注），给路线级裁决；**本路高撞车风险下严禁放水**——若剥离重叠后只剩调参或换 LoRA，果断判 `L2` 淘汰（至多授权重构 1 轮，仍不过直接终止）。

### Phase 4：低 GPU·h Pilot + Scaling 设计 → 撰写导读 → 独立终审（`W4` `sol` → 主进程写导读 → `A4` `astra` 终审）
1. **`W4-Exp-And-Scale-Designer`（`sol`，仅存活时启动）**：设计 `03-EXPERIMENTS-AND-SCALING.md`——
   - **Tier-P（低 GPU·h 一刀证伪，2–4×80GB，≤20–40 GPU·h）**：固定 Qwen2.5-VL-7B/Qwen3-VL-8B 与同一物理块稀疏算子，跑 10k–20k 样本四臂 Matched-Training Pilot，先检验 LoRA/局部解冻能否真正压低注意力熵、把 OCR 证据集中进少数物理块，且稳定击败同暴露 *SCOPD* 与带剪 SFT；
   - **Tier-S（4–8×A100/H100 80GB 完整 Scaling 方案）**：拆清「小 GPU·h 主力完整主表（≤50 GPU·h/臂）」与「Scaling 扩展表（32B 模型 + 2M 像素高分文档 + InternVL3 跨架构 + 10%–50% 连续前沿）」两档预算；若算力超标或内核不支持，退回 `W3-Judge` 定向复议。
2. **主进程起草 `../../literature/READABLE-GUIDE.md`（`astra`）**：1.5–2 页平实中文，附统一 **「后 Fourier 4 路横向 PK 卡」**。
3. **`A4-Final-Audit`（`astra`，独立干净上下文）**：在导读完成后终审全部文档、反撞车论证、Matched-Training 公平锁、防长度黑客协议与导读真实性；主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）
1. **结局 A · Phase 0 红灯**：主进程将最接近完整工作交 `W1` 优先深核，自主收敛或提前产出终止版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体替代机制时主进程授权 `W2` 至多重构 1 轮并复评；否则跳过 `W4`，产出终止版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给路线首选 → `W4` 核查 Tier-P 低算力探针与 Tier-S Scaling 可行性（若推翻假设由 `W3-Judge` 复议）→ 主进程起草 `../../literature/READABLE-GUIDE.md` → `A4` 终审定稿。**终审定稿即全部完成，直接交付最终路线结论。**
