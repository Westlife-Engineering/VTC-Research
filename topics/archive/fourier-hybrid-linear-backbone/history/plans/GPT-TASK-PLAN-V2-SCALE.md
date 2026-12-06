# V2 增量探索任务书（路 2 / 4 · Scaling 版）：长上下文相变与训练态解耦——9B–35B 混合线性/MLA 骨干上的频域异构压缩与状态抗冲刷

> **给执行主进程（GPT Orchestrator）的独立增量运行约定**：本任务是 [V1 任务书](GPT-TASK-PLAN.md) 的**高格局 Scaling 增量版**，**独立连续运行 Phase 0–4（已获连续执行授权）**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式，不引入段间人工选题暂停。主进程握有本路线内最终处置权（`推进` / `暂缓` / `终止`）。
> **核心增量定位**：V1 被判「暂缓」，根本原因是被锁死在 **2B/4B + 单图 1,024 槽 + 绝对冻结 + 共享序列**——该尺度下 Full KV 仅 10.5 MiB 足以兜底（正面撞上 *δ-Vision* 反证），GDN 未出现长程饱和，频域退化为“块均值 + 图末 4 秩补丁”。本轮**正式放宽至 4–8×A100/H100（80GB）训练/架构微调 + 16K–128K 长视觉上下文（多页文档/多图/长视频）+ 9B–35B+ 大尺度开源混合/MLA 宿主**，在 Full KV 暴涨至 2–4+ GiB 被迫压缩的**真实相变区**里，复活并升维 `H1/H2/H3`，冲刺 **`L3+ / L4` 顶会主文方法**。
> **严禁覆写 V1**：保留 V1 全部 6 份文件只读不动，V2 所有增量产出统一使用 `*-V2.md` 独立命名，最终交付 2 页可读导读 `../../literature/READABLE-GUIDE-V2.md`。

---

## 0. 全局硬约束、V1 复用边界与 V2 放宽清单

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 限定 **Tier 1（增量文献、大宿主配置核查与方法架构）+ Tier 2（多卡规模实验协议与静态资产核查）**；严禁安装依赖、下载权重或启动 GPU 运行；未实跑命令标 `unverified`，显存/GPU·h 估测标 `estimate` 并写明依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` 及其他路线目录**严格只读**；本目录 V1 档案（`../versions/STATUS-V1.md`、`01`–`03`、`../../literature/READABLE-GUIDE.md`、`GPT-TASK-PLAN.md`）**只读复用，绝不覆写**。
   - 证据标签与正交状态纪律同 V1；摘要仅作初筛，严禁冒充全文证据。
2. **V1 资产强制复用与“禁回头路”黑名单**：
   - **直接继承，严禁重扫**：V1 已核的 Transformers v5.3.0 `modeling_qwen3_5.py`（SHA `aad13b87...`）核心符号、Qwen3.5-2B/4B 账本、12+ 篇混合/频域近邻（*CAR*、*δ-Vision*、*V-CoLA*、*InfiniteVL*、*DTP*、*HEED*、*TimeViper*、*Reroute*、*IA-DeltaNet*、*HLA-WM*、*Stiefel Tucker*、*SDG*、*AlphaEdit*、*WriteSAE*）及 `../versions/STATUS-V1.md` 全部 10 条已验纠错链。
   - **V2 永久禁入黑名单**：① 禁止再做「2B/4B + 单图短上下文 + 冻结图末低秩快照回写」变体；② 禁止拿单一局部 DC（块均值）冒充 Fourier/频域独有优势。
3. **V2 明确放宽的 5 项边界**：
   - **宿主规模与真实 config 核查**：升级锁定 **9B–35B+ 开源混合线性/MLA VLM**（优先实查官方 HF `config.json` 与固定 revision：`Qwen3.5-9B`、`Qwen3.5-27B`、`Qwen3.5-35B-A3B`、`InfiniteVL-LongSFT`、`DeepSeek-VL2-Small/Main` 及 2026 下半年新开源混合 VLM）；2B/4B 仅降格为代码调试沙盒。
   - **上下文与任务主战场**：强制上移至 **16K–128K 长视觉上下文**（数十页高分文档 *MMLongBench-Doc*、多图跨页检索、长视频流式理解 *Video-MME / LVBench / MLVU / LongVideoBench*），让 Full KV 与 GDN 状态饱和同时进入真实相变区；单图高分 OCR/定位仅作防退化护栏。
   - **算力与训练自由度**：放宽至 **4–8×A100/H100（80GB）**，允许轻中量训练/微调（LoRA、GDN 键投影与 $(\alpha_t, \beta_t)$ 衰减/写入门控微调、轻量跨层频域路由器、多预算弹性 SFT/蒸馏；明确数十至数百 GPU·h 现实预算，禁止千卡重训基座）。
   - **彻底复活 `H1 / H2 / H3`**：解除 V1“两类层必须共享同一短序列”的紧箍咒，全面放开真异构层非对称频域路由与 MLA/Full KV 频域协同。
   - **与其他 3 路严格正交分工**：本路专攻**“混合线性/GDN/SSM/MLA 异构架构 × 16K–128K 长上下文相变”**。
4. **重点探索的 4 个 V2 高格局切口（允许合并聚焦为 1–2 个最强主方法，不凑数）**：
   - `S1` **真·异构层非对称频域路由（复活升维 `H1`）**：75% GDN 层（$O(1)$ 固定态显存）吃高覆盖的 2D/3D-DCT 低频全局骨架流，完整承接 50 页文档/数百帧视频的连续脉络；25% Full-Attention 层（100% 线性增长 KV 显存大头）**彻底砍掉低频冗余 KV**，仅按频域高通残差/谱熵动态保留全上下文极稀疏的高频细节（小字、表格、小目标、跨帧突变）并带原生 M-RoPE——**两类层频带严格互补，彻底消灭 *δ-Vision* 悖论**。
   - `S2` **时空正交频域写入 × 抗冲刷门控微调（复活升维 `H2`）**：在多卡训练态下将时空 2D/3D-DCT（或 HiPPO-Fourier 历史基）与 GDN 的键投影、慢衰减通道（$\alpha\to 1$）及写入门 $\beta_t$ 对齐，用正交化正则将跨页/跨帧低频骨架锁进抗覆写子空间，抑制冗余背景对固定矩阵的冲刷。
   - `S3` **混合骨干二维频域弹性训练（GDN 带宽 × Full 高频 KV 保留率）**：利用正交频谱嵌套性做多预算联合 SFT/轻蒸馏，让单套混合模型权重按上下文长度/显存上限平滑切换工作点。
   - `S4` **解耦位置的正交频域 Full-KV / MLA 压缩 + GDN 状态引导按需解压（复活 `H3`）**：面向长上下文 Full 层或 DeepSeek-VL2 MLA 宿主，以时空+通道正交基压缩视觉 KV，并利用 GDN 累积状态与当前 query 的交互充当块级索引门（类比 QSA），仅按需解压关键页/帧高频系数。
5. **并发、单写者与模型分派**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（上限 ≤ 3）；子代理不再派发下级代理；主进程统一写盘。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、路线处置与起草 `../../literature/READABLE-GUIDE-V2.md` | 串行主控 | **`gpt-6.2-astra (high)`** | V1 继承、增量防扎堆快检、文档总装，握有红灯处置、至多 1 轮重构授权、是否启动 `W4` 与最终「推进/暂缓/终止」定论权 |
| `W1-V2-Hybrid-Scale-Hosts` | Phase 1（增量扫训练型线性状态扩容、9B–35B 开源混合/MLA 宿主 `config.json` 实核、16K–128K 长视觉压缩强基线） | 与 `W1-V2-Spectral` 并行 | `gpt-6.2-sol (high)` | 补齐 *Titans/TTT/DeltaProduct/MOHAWK/LoLCATs*、大宿主 config 与长视频/多页对手（上限 ≤25 篇，跳过 V1 已有） |
| `W1-V2-Spectral-KV-MLA` | Phase 1（跨界长视频/KV 频域核心对手、GQA→MLA 正交低秩迁移、跨层状态索引原语） | 与 `W1-V2-Hybrid` 并行 | `gpt-6.2-sol (high)` | 补齐 *FreshMem/TACT-KV/WaveZip/Fre-Res/AttentionPack/TransMLA/QSA* 与频域 SSM 原语（上限 ≤12 篇） |
| `A1-Fact-Audit` | Phase 1 审核（聚焦 9B–35B 官方 config 真实性、显存相变算术与完整对手边界） | 独立干净上下文 | `gpt-6.2-sol (high)` | 严查 MoE/Dense 变体的真实 KV 头数与 GDN 态大小，防止按参数量盲目外推 |
| **`W2-Method-Architect`** | Phase 2（1K–128K 五档真实账本、5 道新硬墙推演、起草 1–3 个 `L4` 潜力完整 `Method`） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：基于大宿主真实 config 设计不破坏 chunkwise 并行与 M-RoPE 的频域异构架构 |
| `W3-Novelty-Scout` | Phase 3a（继承 V1 + V2 `W1` 台账，仅补候选特有组合的增量完整近邻） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准增量查重，重点排查 2025–2026-12 混合长上下文训练/异构路由/MLA 频域对手 |
| **`W3-Judge-Redteam`** | Phase 3b（完整方法 Δ 裁决、反伪频域/反训练红利门、Scope Gate、Method 评分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：严防局部 DC 冒充频域、严查 *δ-Vision* 悖论是否真正消除，给出路线首选或止损依据 |
| `W4-Scale-Exp-Designer` | Phase 4a（核查两级多卡验证设计：Tier-P 16K–32K Scaling 探针 + Tier-S 4–8 卡 9B–35B 主实验） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 核实 chunked GDN 兼容实现、多卡显存/GPU·h 估算与长上下文评测协议；若不可行退回 `W3-Judge` 复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部 V2 文档、真实硬件账本与导读真实性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：终审 1K–128K 算账、chunkwise 并行可行性、公平对照锁与导读结论 |

---

## 1. V2 目标交付物清单（全部独立落盘于 `topics/archive/fourier-hybrid-linear-backbone/`）

| 文件 | 阶段 / 负责人 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS-V2.md` | Phase 0 建档，全程更新 | V1 继承摘要、V2 增量防扎堆快检结果、大宿主 config 核查记录、审核纠错链与最终恢复点 |
| `01-V2-DELTA-LANDSCAPE.md` | Phase 1（主进程合并） | 顶部 1 页增量摘要 + ① 9B–35B 开源混合/MLA 宿主实核表 + 训练型线性状态/长视觉压缩增量台账（≤25 篇）+ ② 频域 KV/视频/MLA 跨界原语库（≤12 篇） |
| `02-V2-SCALE-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟 V2 裁决表」+ **目标大宿主 1K/16K/32K/64K/128K 五档相变账本** + 5 道新硬墙推演 + 1–3 个完整 `Method` + 完整近邻 Δ 矩阵、Scope Gate、Method 评分与**路线级裁决** |
| `03-V2-SCALE-EXPERIMENTS.md` | Phase 4a（仅存活时产出） | **两级多卡验证设计**：Tier-P（1–2×80GB，16K–32K 长文档/合成探针验证 Full 受限时频域 GDN 不可替代性）+ Tier-S（4–8×A100/H100，9B–35B 训练与 16K–128K 主实验矩阵、同训练空间对照与固定资产，命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE-V2.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **2 页高信噪比决策导读**：① 放宽到长上下文+多卡训练后为何翻转 V1「暂缓」结论（或为何仍止损）；② 首选 Method 大白话解读与相变算账；③ 相对 *CAR*/*δ-Vision*/*InfiniteVL*/*IA-DeltaNet*/*FreshMem* 的真正赢面；④ Tier-P/S 算力账本；⑤ 统一 **V2 四路横向 PK 卡** |

---

## 2. 分阶段增量任务编排

### Phase 0：继承 V1 档案 + 增量防扎堆快检（主进程直执，`astra`）
1. 只读复核本目录 V1 `../versions/STATUS-V1.md`、`../../literature/02-METHODS-AND-VERDICT.md`、`../../literature/READABLE-GUIDE.md`，以及本工作区 `topics/projects/fourier-backbone-landscape/literature/reading-guide.md`（提取 V1 遗漏的 *FreshMem*/*TACT-KV*/*WaveZip*/*Fre-Res*/*AttentionPack*/*RDTok* 线索）。
2. **2026-06 至 2026-12 增量防扎堆快检**：重点查长上下文混合/MLA 视觉压缩与训练型状态抗冲刷（`Gated DeltaNet / hybrid linear attention / MLA × long video / multi-page / training / routing / frequency / orthogonal`），在 `../versions/STATUS-V2.md` 标出拥挤度分级。

### Phase 1：双路增量调研（2×`sol` 并行 → `A1` `sol` 审核）
- **`W1-V2-Hybrid-Scale-Hosts`（`sol`，上限 ≤25 篇，跳过 V1 已收）**：
  1. **实核 9B–35B+ 开源混合/MLA 宿主**：读取官方 HF `config.json` 与固定 revision（`Qwen3.5-9B / 27B / 35B-A3B`、`InfiniteVL-LongSFT`、`DeepSeek-VL2-Small / Main` 等），逐项登记层比、GDN/Full/MLA 维度、KV 头数、原生上下文长度与权重大小；
  2. **训练型线性状态扩容与抗遗忘**：*Titans*、*TTT / LaCT*、*DeltaProduct*、*MOHAWK / LoLCATs / MambaInLlama* 等；
  3. **16K–128K 长视频/多页文档视觉压缩强对手**：*LongVU*、*Video-XL*、*StreamingVLM*、*ReKV*、*InfiniPot-V* 及 2026 年在 MMLongBench-Doc / Video-MME / LVBench / MLVU 上的标杆方法。
- **`W1-V2-Spectral-KV-MLA`（`sol`，上限 ≤12 篇，跳过 V1 已收）**：
  1. **本地已查但 V1 未跨入路 2 的频域对手**：*FreshMem*（NeurIPS 2026）、*TACT-KV*（NeurIPS 2026）、*WaveZip*、*Fre-Res*、*AttentionPack*（CVPR 2026）、*RDTok*、*FlashCache*（CVPR 2026）；
  2. **MLA 与跨层索引原语**：*TransMLA / MHA2MLA*、Decoupled RoPE 频域低秩兼容、`MLLM` 已有记录的 *Qwen3.8-Next QSA* 与 *DeepSeek-V4.1 Shared KV* 跨层索引机制（只读参考，一手核验）。
- **`A1-Fact-Audit`（`sol`，独立干净上下文）**：核实大宿主 `config.json` 每一项维度与字节常数、核实长上下文训练对手边界，缺陷记入 `../versions/STATUS-V2.md` 修正后放行 Phase 2。

### Phase 2：相变账本、5 道新硬墙与完整 `Method` 起草（`W2-Method-Architect`，`astra`）
- 基于实核大宿主 config 起草 **1–3 个真正高上限的完整 `Method`（允许仅交 1 个最强方案或诚实判无解）**，须全部过以下 **5 道新硬墙**：
  1. **1K→128K 真实相变账本 + *δ-Vision* 内置对照**：重算目标 9B–35B 宿主在 `1K / 16K / 32K / 64K / 128K` 下 Full KV 显存、GDN 固定态显存与两类层 Prefill FLOPs 占比；核心工况必须处于 **Full KV 被迫压缩/滑窗、无法全量兜底**的长上下文区，且内置 GDN 回退对照与 Full 截断对照证明双层缺一不可；
  2. **彻底封死“伪频域”与“训练红利冒充算子收益”**：严禁单一块均值标榜频域；按 `AGENTS.md §7 #4` 强制配齐**同初始化、等数据、同步数、同可训参数量**的纯空间对照（空间池化/空间剪枝 + 同套 LoRA/门控微调）；
  3. **学术多卡现实训练预算红线**：明确可训练参数量、数据规模（如 100k–500k）与 A100/H100 GPU·h 估测（`estimate`），严禁千卡预训练；
  4. **Chunkwise Parallel Scan + M-RoPE + 全链端到端延迟**：验证方案绝不破坏 GDN `chunk_gated_delta_rule` 并行分块（禁止 $O(N)$ 串行逐步 Python 循环），写清异构层序列长度不同时 M-RoPE 语义坐标与 `cache_position` 对齐规则，并拆账 `ViT + 频域变换 + GDN + Full` 四段耗时；
  5. **正面超越强对手的独有预测**：相对 *CAR*、*IA-DeltaNet*、*InfiniteVL*、*FreshMem*、*TACT-KV* 写出在 16K–128K 上可证伪的不同预测。

### Phase 3：增量完整查新与路线级裁决（`W3-Novelty-Scout` `sol` → `W3-Judge-Redteam` `astra`）
1. **`W3-Novelty-Scout`（`sol`）**：继承 V1 + V2 `W1` 台账，仅补 Phase 2 候选特有组合的增量完整查重（2023–2026-12）。
2. **`W3-Judge-Redteam`（`astra`，独立干净上下文）**：执行 Stage A（Novelty `≥L3` + Falsifiability + Scope Gate + 反伪频域/反训练红利核查）、按 `Method` 公式 **`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`** 打分（冲 `P ≥ 4`，单列 `T` 与 `R` 备注），并必交**路线级裁决**（全灭时至多授权 `W2` 重构 1 轮，否则直接终止）。

### Phase 4：两级多卡验证设计 → 撰写 V2 导读 → 独立终审（`W4` `sol` → 主进程写导读 → `A4` `astra` 终审）
1. **`W4-Scale-Exp-Designer`（`sol`，仅存活时启动）**：设计 `03-V2-SCALE-EXPERIMENTS.md`——① **Tier-P（1–2×80GB，16K–32K 长文档/长视频探针）**：先在 2B/4B 或 9B 上验证 Full 受限时频域 GDN 抗冲刷/异构分工的信号存在性；② **Tier-S（4–8×A100/H100，9B–35B 训练与 16K–128K 主实验矩阵）**；若 chunked kernel 不可实现或显存账本崩塌，退回 `W3-Judge` 定向复议。
2. **主进程起草 `../../literature/READABLE-GUIDE-V2.md`（`astra`）**：2 页平实中文，讲清 Scaling 相变如何改写路 2 命运（或为何仍应止损），附统一 **V2 四路横向 PK 卡**。
3. **`A4-Final-Audit`（`astra`，独立干净上下文）**：终审 `../../literature/READABLE-GUIDE-V2.md` 及全部 V2 文档、大宿主显存/FLOPs 常数与 chunked 并行逻辑；主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）
1. **结局 A · Phase 0 红灯**：主进程将最接近完整工作交 `W1` 优先深核，自主收敛或提前产出终止版 `../../literature/READABLE-GUIDE-V2.md` 经 `A4` 终审交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体替代机制时主进程授权 `W2` 至多重构 1 轮并复评；否则跳过 `W4`，产出终止版 `../../literature/READABLE-GUIDE-V2.md` 经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给路线首选 → `W4` 核查两级多卡验证可行性（若推翻假设由 `W3-Judge` 复议）→ 主进程起草 `../../literature/READABLE-GUIDE-V2.md` → `A4` 终审定稿。**终审定稿即全部完成，直接交付最终路线结论。**
