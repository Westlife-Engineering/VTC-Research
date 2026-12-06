# 独立研究任务书（后 Fourier 路 2 / 4）：基于「边际纠错路由」的全局–局部双速长视频生成

> **给执行主进程（GPT Orchestrator）的独立运行约定**：本任务**独立连续运行 Phase 0–4（已获连续执行授权）**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式（`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`），不引入段间人工选题暂停。主进程握有本路线内最终处置权（`推进` / `暂缓` / `终止`）。
> **核心定位与松绑声明**：本路线正式**彻底剥离固定时间 DCT、块内整数循环平移与共动频谱包袱**，直接升维 [路线 4 V2 导读](../../../fourier-unified-gen-understanding/literature/READABLE-GUIDE-V2.md) 终审逼出来的核心金矿——**「边际纠错路由（Marginal-Error-Reduction Routing）」**。在长视频 DiT（如 Wan2.2-5B，27K–53K 时空 token）中，现有稀疏/剪枝方法几乎全部按“信号能量 / 光流运动幅度”分配全局算力，却把昂贵全局槽浪费在了“高能量但局部物理规律简单”的匀速平移背景上，漏掉了低能量但强全局依赖的招牌文字、多主体交互与遮挡重现。本任务留在**原生时空 latent 空间**构建「低清预演 + 轻量局部时空精修头 + 边际纠错路由的稀疏全局 DiT」双速引擎，坚持**低 GPU·h 优先（先单卡极低算力证伪，主力方案走轻适配/免破坏原生 DiT 分布）+ 4–8 卡完整 Scaling 规划**。

---

## 0. 全局硬约束、资产复用边界与低 GPU·h + Scaling 双档原则

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 限定 **Tier 1（增量文献、机制推演与方法架构）+ Tier 2（极低算力一刀证伪探针与多卡 Scaling 协议、静态资产核查）**；严禁安装依赖、下载权重或启动 GPU 运行；未实跑命令标 `unverified`，显存与 GPU·h 估测标 `estimate` 并写明计算依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` 及 `topics/` 下其他课题目录**严格只读，绝不改动**。
   - 严格标注 `primary-paper / secondary-relay / workspace-inference / estimate / local-measurement`；摘要仅作初筛，严禁冒充全文证据。
2. **只读复用资产与“禁回头路”黑名单**：
   - **直接只读复用（严禁重扫）**：
     - [路线 4 V2 增量文献表](../../../fourier-unified-gen-understanding/literature/01-DELTA-LANDSCAPE-V2.md) 已核长视频与高分对手：*GRACE*（`2610.10524v1`，480p81 帧 851.5→75.8 s，VBench 83.93→85.81）、*VSA2*（`2609.32882v1`，720p 95% 稀疏整机 4.62×）、*Veda*（ICML 2026）、*SANA-Video*（ICLR 2026）、*Scale-DiT*、*Pyramid Flow*、*DFM*、*WF-VAE*、*LC-VAE*（`2604.16479v1`，证明按能量 Top-50% 重合固定低频 98% 且重建反差）、*FreqFormer*（`2604.22808v1`）、*WaiT*、*VideoDiffCR*、*TeaCache* / *TaylorSeer*；
     - 路 4 V2 已核的 Wan2.2-5B（1280×704×121 帧 = 27,280 槽；10s = 53,680 槽）、Wan2.1-1.3B 与 VBench 资产定位。
   - **永久禁入黑名单**：
     1. 禁止再做任何“时间 DCT / Haar / 块内整数循环平移”（已被 $1.2\times 10^{-15}$ 空间等价与跨块环绕伪影证伪）；
     2. 禁止破坏预训练 DiT 的原生 latent 分布去从头重训新频谱空间（避免百卡/高 GPU·h 灾难）；
     3. 禁止在离线用“真高清片降采样预演”冒充“推理时真实生成的低清预演”（必须正面面对预演分布偏移与预演/路由/局部补全的全部墙钟开销）；
     4. 禁止把“高运动/高光流/高特征能量”当作路由目标（必须正面击败它）。
3. **低 GPU·h 优先 + 完整 Scaling 双档设计原则（用户明确偏好）**：
   - **主力方案（Low-GPU·h First）**：坚决避开路 4 V2 四臂仅优化步就高达 `89–267 GPU·h` 且须重写 5B 变长训练链的沉重负担——探索**冻结大 DiT 主体（或仅极轻 LoRA/原生 3D RoPE 兼容短序列打包 + 30–50M 极轻局部时空精修头 + 极轻路由器）**的低 GPU·h 路径，力争主力训练控制在 **`≤ 30–80 A100/H100 GPU·h`**（优先寻找能直接复用原 DiT 权重或极少步适配的原生稀疏机制）。
   - **两级验证分档**：
     - **Tier-P（极低算力一刀证伪 Pilot，1×80GB，`2–12 GPU·h` 即可见分晓）**：**无需先动 5B 大主干！** 仅单卡训 30–50M 轻量局部时空精修头（输入低清预演 latent 恢复高清 latent），在含“横移复杂背景 + 细字招牌 + 多主体交互 + 遮挡重现”的评测集上画出**局部头真实失败热力图（Local Failure Map）**，直接测其与“光流/高频能量 Top-25%”的错位度，以及**更换不同能力局部头后最优分配是否发生系统性反转**；若高度重合或无反转，当场止损，零大主干算力浪费。
     - **Tier-S（4–8×A100/H100 80GB 完整 Scaling 蓝图）**：在 Tier-P 确立清晰错位与低清真实预演可行后，规划 **480p→720p、5s (27K)→10s (53K)、1.3B→5B/14B** 的完整双速生成 Scaling 主表、与 *VSA2/GRACE/TeaCache* 的正面及正交叠加评测和精确 GPU·h 账本。
4. **核心探索切口与与其他 3 路的正交边界**：
   - **本路聚焦**：生成端长视频 DiT 的**「边际纠错路由（相对便宜局部头的反事实增益定价）」+ 原生潜空间全局–局部双速解耦**。
   - **跨模态后备开关（防路 2 被重型视频基建锁死）**：若 Phase 2/3 核查发现 5B 长视频生成端即便去频域后在低 GPU·h 预算内仍被 *GRACE*/*VSA2* 或预演失真锁死，**明确授权 Phase 3 唯一一次重构可切换为「以“更换便宜分支→分配反转”为核心的跨任务/理解+轻生成通用边际纠错路由法则」**（但必须与路 1 的“地址 vs 内容动作空间”保持严格正交，路 2 只攻路由定价目标函数本身）。
   - **建议重点推演的 2–3 个候选切口**：
     - `C1` **原生潜空间双速生成（Global-Local Dual-Speed DiT）**：低清预演（轻量模型或少步低分流）→ 边际纠错路由器（仅看低清预演与文本）选出 ~20–25% 局部精修头必画崩的时空块 → 以**原生 latent + 原生 3D RoPE 子集**送入大 DiT 全程跑短序列去噪（不破坏预训练分布、兼容 FlashAttention）→ 轻量局部时空精修头以“低清预演 + 大 DiT 精修锚点块”为条件一次性补齐其余 ~75–80% 区域。
     - `C2` **反事实局部能力感知监督（Capability-Aware Marginal Gain Target）**：用冻结的轻量局部头直接离线生成全片局部恢复误差与关键语义/字形/身份漂移图，定义每个时空块的边际纠错收益 $\Delta E = \mathcal{L}(\text{local\_only}) - \mathcal{L}(\text{global\_anchor})$；**独有强预测**：把局部头从弱卷积头换成强局部运动补偿头后，路由器在**同一输入视频**上自动收回平移背景的全局槽、转投低能字形与遮挡边界。
     - `C3` **无训练/极轻适配原生主干接入路径**：重点考察预训练 Wan2.2 / Wan2.1 DiT 对“原生 3D RoPE 非均匀保留子集（仅 ~25% 活跃时空块）”的零样本/极轻 LoRA 适配能力，对比全参微调，尽量压低主力 GPU·h。
5. **并发、单写者与模型分派**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（上限 ≤ 3）；子代理不再派发下级代理；主进程统一写盘。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、路线处置与起草 `../../literature/READABLE-GUIDE.md` | 串行主控 | **`gpt-6.2-astra (high)`** | 只读继承路 4 V2 资产、Phase 0 防扎堆快检、文档总装，握有红灯处置、至多 1 轮重构授权、是否启动 `W4` 与最终「推进/暂缓/终止」定论权 |
| `W1-VideoDiT-DualSpeed` | Phase 1（增量扫长视频 DiT 粗细双速、块稀疏路由、原生非均匀 3D RoPE 子集去噪对手） | 与 `W1-MarginalRouting` 并行 | `gpt-6.2-sol (high)` | 补齐 2024–2026-12 长视频粗细精修、*GRACE/VSA2/Scale-DiT/Veda* 深核与低算力视频稀疏适配（上限 ≤20 篇，跳过路 4 V2 已详核项） |
| `W1-MarginalRouting-Primitives` | Phase 1（跨界检索边际增益路由、Speculative/Cascade 生成路由、轻量时空精修头原语） | 与 `W1-VideoDiT` 并行 | `gpt-6.2-sol (high)` | 补齐 LLM/视觉/视频中的 Speculative/Deferral/Marginal-Gain Routing 与局部条件精修架构（上限 ≤12 篇） |
| `A1-Fact-Audit` | Phase 1 审核（核查 *GRACE/VSA2/SANA-Video* 真实整机秒数、训练算力与指标边界） | 独立干净上下文 | `gpt-6.2-sol (high)` | 严查对手加速比是否含 VAE/文本编码/预演、核对视频画质与文字/遮挡指标盲区 |
| **`W2-Method-Architect`** | Phase 2（整机加速算账、5 道硬墙推演、起草 1–2 个低 GPU·h `L4` 潜力完整 `Method`） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：设计原生潜空间双速生成与“换局部头→分配反转”机制，正面硬刚预演失真与 *GRACE/VSA2* |
| `W3-Novelty-Scout` | Phase 3a（继承路 4 V2 + 本路 `W1` 台账，仅补候选特有组合的增量查重） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准排查 2023–2026-12 视频双速精修、局部误差路由与反事实计算分配完整近邻 |
| **`W3-Judge-Redteam`** | Phase 3b（完整 Δ 裁决、整机加速与预演失真门、Scope Gate、Method 评分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：严查相对光流/能量/单错误率路由的独有预测、低清真实预演闭环与低 GPU·h 可行性；全灭时至多授权重构 1 轮 |
| `W4-Exp-And-Scale-Designer` | Phase 4a（核查两级验证：单卡 2–12 GPU·h 局部失败图探针 + 4–8 卡 Scaling 主表） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 核实 Wan2.2/Wan2.1 官方源码短序列 3D RoPE 改动面、显存、整机延迟分解与低 GPU·h/Scaling 双账本；若不可行退回 `W3-Judge` 复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部文档、整机加速账本、预演边界与导读真实性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：终审整机时延分解（预演+路由+大主干+局部补全+VAE）、GPU·h 真实性与导读结论 |

---

## 1. 目标交付物清单（全部落盘于 `topics/candidates/marginal-error-routed-video-dit/`）

| 文件 | 阶段 / 负责人 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS.md` | 立项建档，全程更新 | 路 4 V2 继承与禁入黑名单、Phase 0 防扎堆快检结果、审核纠错链与最终恢复点 |
| `../../literature/01-LANDSCAPE-AND-PRIMITIVES.md` | Phase 1（主进程合并） | 顶部 1 页核心摘要 + ① 长视频双速/稀疏 DiT 增量台账（≤20 篇）+ ② 边际纠错/级联路由与轻量局部精修原语库（≤12 篇） |
| `../../literature/02-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟裁决表」+ **720p 5s/10s 整机时间分解账本（含预演/路由/主干/补全/VAE）** + 5 道硬墙推演 + 1–2 个完整 `Method` + 完整近邻 Δ 矩阵、Scope Gate、Method 评分与**路线级裁决** |
| `../../designs/03-EXPERIMENTS-AND-SCALING.md` | Phase 4a（仅存活时产出） | **两级验证与 Scaling 设计**：① **Tier-P（1×80GB，2–12 GPU·h）**：单卡轻量局部头失败热力图 vs 光流/能量错位检验 + 换局部头反转实验；② **Tier-S（4–8×A100/H100 80GB）**：低 GPU·h 主力双速适配表 + 480p→720p、5s→10s、1.3B→5B/14B Scaling 与 TeaCache 正交叠加评测（命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **1.5–2 页高信噪比决策导读**：① 脱离 Fourier 后本路是否真正翻盘；② 大白话讲清“局部头会画崩≠高能量/高光流”与换局部头反转预测；③ 相对 *GRACE/VSA2/Pyramid Flow* 的低算力赢面与整机真实提速；④ 单卡探针、低 GPU·h 主力与 4–8 卡 Scaling 三档成本；⑤ **统一「后 Fourier 4 路横向 PK 卡」** |

---

## 2. 分阶段任务编排

### Phase 0：只读继承与防扎堆快检（主进程直执，`astra`）
1. 只读复核 [路线 4 V2 导读](../../../fourier-unified-gen-understanding/literature/READABLE-GUIDE-V2.md)、[路线 4 V2 增量表](../../../fourier-unified-gen-understanding/literature/01-DELTA-LANDSCAPE-V2.md) 与 [路线 4 V2 方法裁决](../../../fourier-unified-gen-understanding/literature/02-SCALE-METHODS-AND-VERDICT-V2.md) 中关于“边际纠错收益路由”的推导与改判条件。
2. **2026-06 至 2026-12 增量防扎堆快检**：重点查“长视频 DiT 粗到细双速生成”“局部精修+稀疏全局 DiT”“反事实/边际误差路由视频扩散”，更新 `../versions/STATUS.md` 拥挤度分级。

### Phase 1：双路并行调研（2×`sol` 并行 → `A1` `sol` 审核）
- **`W1-VideoDiT-DualSpeed`（`sol`，上限 ≤20 篇，跳过路 4 V2 已详核项）**：
  1. 深核 *GRACE*、*VSA2*、*Scale-DiT*、*Veda*、*VideoDiffCR* 的真实训练算力（GPU·h）、是否依赖重型全参/定制稀疏核，以及在细字招牌、多主体交互、遮挡重现上的已知短板；
  2. 检索 2024–2026-12 原生视频 DiT 粗到细生成（低清草稿→局部高清精修、Video Super-Resolution + Diffusion 混合、非均匀 token 子集 3D RoPE 推理）。
- **`W1-MarginalRouting-Primitives`（`sol`，上限 ≤12 篇）**：
  1. 跨界检索 Learning-to-Defer / Speculative Cascading / Counterfactual Compute Allocation（相对便宜模型边际收益路由）；
  2. 检索极轻量时空局部条件精修网络（3D 局部窗口注意力 / 局部流匹配精修头，30–50M 参数、单卡可快速训练）。
- **`A1-Fact-Audit`（`sol`，独立干净上下文）**：核实对手整机加速是否包含预演/VAE/后处理，复核训练算力口径后放行 Phase 2。

### Phase 2：整机时间账本、5 道硬墙与低 GPU·h `Method` 起草（`W2-Method-Architect`，`astra`）
起草 **1–2 个低 GPU·h 可起步、具 `L4` 潜力的完整 `Method`**，须全部过以下 **5 道硬墙**：
1. **「换便宜分支→分配反转」独有预测门**：明确区分“边际纠错增益路由”与“预测输入能量 / 光流 / 绝对错误率路由”，给出可定量检验的跨局部头能力反转预测；
2. **真实低清生成预演闭环门（严禁离线作弊）**：明确区分“真高清片降采样预演（仅限 Tier-P 物理探针）”与“推理期真实生成的低清预演（部署与 Tier-S 必测）”，正面给出对抗预演几何/语义失真的设计（例如稀疏全局 DiT 不仅精修细节，还能在低清预演结构偏航处接管重建）；
3. **整机端到端加速门（`AGENTS.md §7 #7`）**：完整拆账 `低清预演 + 边际路由器 + 稀疏大 DiT（20–25% 槽）+ 局部精修头补全 + VAE 解码 + 文本编码` 全链时间，核算在 720p 5s/10s 下是否具备清晰整机加速（目标 `≥ 2.0×`，并明示与 TeaCache/少步蒸馏正交叠加边界）；
4. **低 GPU·h 原生主干友好门**：严禁撕裂原生预训练 DiT 分布；优先设计冻结大主干或极轻 LoRA + 短序列原生 3D RoPE 兼容方案，给出相对 *GRACE/VSA2/SANA-Video* 的**训练算力门槛优势**，并配齐**同数据/同步数/同 25% 预算的「能量路由 / 光流路由 / 均匀抽样 / 误差路由」四臂对照**；
5. **指标防刷分门**：不只看 VBench 均分（易被大面积平滑背景稀释），强制引入**细字招牌保持、遮挡前后身份一致、多主体相对交互**专项分桶指标与正负翻转统计。

### Phase 3：增量完整查新与路线级裁决（`W3-Novelty-Scout` `sol` → `W3-Judge-Redteam` `astra`）
1. **`W3-Novelty-Scout`（`sol`）**：继承既有台账，仅补候选特有组合（2023–2026-12）的完整近邻查重。
2. **`W3-Judge-Redteam`（`astra`，独立干净上下文）**：执行 Stage A（Novelty `≥L3` 冲 `L4` + Falsifiability + Scope Gate + 5 道硬墙）、按 `Method` 公式 **`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`** 打分（单列 `T` 与 `R` 备注），给路线级裁决；全灭时至多授权 `W2` 重构 1 轮（允许按 §0.4 跨模态后备开关转向通用边际纠错路由法则），否则直接终止。

### Phase 4：单卡探针 + Scaling 设计 → 撰写导读 → 独立终审（`W4` `sol` → 主进程写导读 → `A4` `astra` 终审）
1. **`W4-Exp-And-Scale-Designer`（`sol`，仅存活时启动）**：设计 `../../designs/03-EXPERIMENTS-AND-SCALING.md`——
   - **Tier-P（极低算力一刀证伪，1×80GB，2–12 GPU·h）**：单卡训练 2 个不同能力的轻量局部时空精修头（30–50M），测局部头失败热力图与光流/高频能量热力图的重合度及换局部头后的排序反转；验证通过才放行大主干；
   - **Tier-S（4–8×A100/H100 80GB 主力低算力表 + Scaling 扩展表）**：分列「主力轻量适配（目标 ≤30–80 GPU·h，480p/720p 5s，含真实低清预演全链测速）」与「Scaling 扩展（720p 10s / 53K token、1.3B→5B/14B、叠加 TeaCache/少步蒸馏）」两档预算与资产清单；若短序列 3D RoPE 或显存/时延账翻车，退回 `W3-Judge` 定向复议。
2. **主进程起草 `../../literature/READABLE-GUIDE.md`（`astra`）**：1.5–2 页平实中文，附统一 **「后 Fourier 4 路横向 PK 卡」**。
3. **`A4-Final-Audit`（`astra`，独立干净上下文）**：在导读完成后终审全部文档、整机时延分解、预演边界与导读真实性；主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）
1. **结局 A · Phase 0 红灯**：主进程将最接近完整工作交 `W1` 优先深核，自主收敛或提前产出终止版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体替代机制时主进程授权 `W2` 至多重构 1 轮并复评；否则跳过 `W4`，产出终止版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给路线首选 → `W4` 核查 Tier-P 单卡探针与 Tier-S Scaling 可行性（若推翻假设由 `W3-Judge` 复议）→ 主进程起草 `../../literature/READABLE-GUIDE.md` → `A4` 终审定稿。**终审定稿即全部完成，直接交付最终路线结论。**
