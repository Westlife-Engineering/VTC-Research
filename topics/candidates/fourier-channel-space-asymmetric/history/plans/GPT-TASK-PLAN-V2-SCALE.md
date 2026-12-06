# V2 增量探索任务书（路 3 / 4 · Scaling 版）：高分辨率与端到端架构化——ViT 内部 Octave 双频早压、可学习频域–通道解耦与 DeepStack 三维非对称路由

> **给执行主进程（GPT Orchestrator）的独立增量运行约定**：本任务是 [V1 任务书](GPT-TASK-PLAN.md) 的**高格局 Scaling 增量版**，**独立连续运行 Phase 0–4（已获连续执行授权）**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式，不引入段间人工选题暂停。主进程握有本路线内最终处置权（`推进` / `暂缓` / `终止`）。
> **核心增量定位**：V1 虽拿到四路最高分（`L3, V=3.30, P=3`），但因受限于“24G 单卡 + 冻结 LLaVA 336² 末层”，被迫收窄为“末层 3×3 块离线二阶矩 PCA 打包 + 硬塞 64 维地址码”，既不省 ViT 计算，又陷在与 *Braco* Fig.3b 随机基/普通空间打包的贴身缠斗中，还主动放弃了 ViT 内 Octave 早压与 D3 跨层 DeepStack。本轮**正式放宽至 4–8×A100/H100（80GB）端到端/ViT 改造训练 + 1M–4M 像素原生动态高分辨率（Qwen2.5/3-VL 7B–32B）**，保留 Fourier / 正交频域主干，把“通道–空间非对称”推向 **`L4` 级架构原语与高分 TTFT+OCR 双赢主文**。
> **严禁覆写 V1**：保留 V1 全部 6 份文件只读不动，V2 所有增量产出统一使用 `*-V2.md` 独立命名，最终交付 2 页可读导读 `../../literature/READABLE-GUIDE-V2.md`。

---

## 0. 全局硬约束、V1 复用边界与 V2 放宽清单

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 限定 **Tier 1（增量文献、高分缩放律与架构设计）+ Tier 2（多卡高分实验协议与静态资产核查）**；严禁安装依赖、下载权重或启动 GPU 运行；未实跑命令标 `unverified`，显存/GPU·h 估测标 `estimate` 并写明依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` 及其他路线目录**严格只读**；本目录 V1 档案（`../versions/STATUS-V1.md`、`01`–`03`、`../../literature/READABLE-GUIDE.md`、`GPT-TASK-PLAN.md`）**只读复用，绝不覆写**。
   - 证据标签与正交状态纪律同 V1；摘要仅作初筛，严禁冒充全文证据。
2. **V1 资产强制复用与“禁回头路”黑名单**：
   - **直接继承，严禁重扫**：V1 已核的 20 篇 VLM 近邻与 12 篇经典原语（*Fourier v3*、*Braco v2* 含 Fig.3a/b 诊断、*DocPedia*、*Carry v2*、*PARCEL*、*WAT*、*Tretter–Bouman 1995*、*PADL+*、*TACT-KV*、*Foveated* Table 1 缩图反杀、*OctConv*、*Wave-ViT*），以及 Qwen3-VL `v4.57.3`（`47b0e478...`）源码接口与 `lmms-eval` 数据资产。
   - **V2 永久禁入黑名单**：将 V1 的“冻结末层 3×3 离线 PCA + 64 维地址码打包”封存为「V1 冻结基线」，**严禁仅在 V1 旧壳上套 LoRA 或放大 batch 凑数**；严禁继续以 336² 短英文词框 CTC 作为核心立项依据。
3. **V2 明确放宽的 5 项边界**：
   - **算力与训练自由度**：升级至 **4–8×A100/H100（80GB）**，允许微调或改造 **ViT 中后层、端到端可学习正交通道基/Projector/Tokenizer 及 LLM（LoRA 或匹配全参）**，支持单权重多预算/跨分辨率联合训练。
   - **主战场底座与高分 Scaling**：主战场切换为 **Qwen2.5-VL-7B / Qwen3-VL-8B 原生动态高分辨率（1M–4M 像素密集文档与高分图 + 多页文档）**，架构须天然可扩展至 **32B 规模**；LLaVA-1.5-7B 仅保留作历史对齐次级对照。
   - **正式解封 3 项高上限设计**：① ViT 内部 Octave/双频通道早压；② 端到端可微正交基与连续/可微频带路由（废除手写 64 维地址税）；③ 复活 `D3` 跨层 DeepStack 异构频带注入与可变粒度独立寻址高频分裂。
   - **与其他 3 路严格正交分工**：本路专攻**“通道–空间非对称表征原语 + ViT 内部 Octave 早压 + 跨层 DeepStack 异构频带”**；不涉足纯系数流前缀 KV 蒸馏/GRPO（路 1）、不做 GDN 混合架构（路 2）、不做图像生成/DiT（路 4）。
4. **重点探索的 4 个 V2 高格局切口（允许聚焦合并为 1–2 个最强主方法，不凑数）**：
   - `S1` **ViT 中后层「Spectral-Octave 双频通道早压」**：在预训练高分 ViT 中层引入轻量可微正交通道旋转 $Q\in O(D)$（Cayley/Householder，近恒等初始化）+ 2D-DCT/Haar，将通道劈为「高秩低频语义主组（立即缩网格 4×–9×，大砍 ViT 后半段 $O(N^2)$）」与「极低秩高频细节支组（如 $D/8$–$D/4$，轻量局部窗口注意力保笔画与边界）」，出口拼为短粗主槽 + 稀疏高频可寻址槽——**同一原语同时打穿 1M–4M 像素 ViT 阿姆达尔墙与 LLM Prefill/KV**。
   - `S2` **端到端「可学习正交频域–通道解耦 Tokenizer + 二维弹性 Matryoshka Projector」**：废除离线二阶矩与 64 维地址税，在 DocVQA/OCR/Grounding/通用 VQA 联合损失下主动把方向性笔画主轴写进正交频带子空间，并沿“空间频率 × 通道秩”双向嵌套，单权重通吃多档预算与 1M→4M 跨分辨率外推——**正面反杀 *Braco* Fig.3b 的冻结随机基反证**。
   - `S3` **三维「网络深度 × 空间频率 × 通道秩」非对称路由直连 Qwen3-VL DeepStack（复活 `D3`）**：深层主入口（贯穿 LLM 32–64 层）只传极粗低频高秩语义槽；浅/中层 DeepStack 旁路仅传高通/带通频带 + 极低通道秩细节（不背负深层全宽 KV），在 7B–32B 上省算随深度线性放大。
   - `S4` **2K–4K / 多页文档的「非均匀频带率失真分配 + 独立可寻址高频分裂」**：打破 V1“每 3×3 块僵硬 1 行”导致的同格定位塌缩，留白区极粗覆盖、密集文字/多目标区允许按频带能量分裂出独立可寻址的低秩高频槽（配精确 M-RoPE / *PPE*）。
5. **并发、单写者与模型分派**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（上限 ≤ 3）；子代理不再派发下级代理；主进程统一写盘。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、路线处置与起草 `../../literature/READABLE-GUIDE-V2.md` | 串行主控 | **`gpt-6.2-astra (high)`** | V1 继承、增量防扎堆快检、文档总装，握有红灯处置、至多 1 轮重构授权、是否启动 `W4` 与最终「推进/暂缓/终止」定论权 |
| `W1-V2-HighRes-InViT` | Phase 1（增量扫训练型 ViT 频域/早压、高分/多页文档压缩对手、多层 DeepStack/融合接口） | 与 `W1-V2-LearnedTC` 并行 | `gpt-6.2-sol (high)` | 补齐 *FastVLM/LLaVA-Mini/LLaVA-UHD/DenseConnector/MMFuser/HiRED/HR-Bench* 等（上限 ≤25 篇，跳过 V1 已有） |
| `W1-V2-LearnedTC-Scale` | Phase 1（可微正交层 Cayley/Householder、神经率失真特征压缩 FCM、高分×token 缩放律） | 与 `W1-V2-HighRes` 并行 | `gpt-6.2-sol (high)` | 补齐可学习正交变换、神经通道熵编码与 MLLM 高分缩放律原语（上限 ≤12 篇，跳过 V1 已有） |
| `A1-Fact-Audit` | Phase 1 审核（聚焦 ViT 早压真实 TTFT 账本、DeepStack 隐藏预算陷阱与完整近邻） | 独立干净上下文 | `gpt-6.2-sol (high)` | 严查 *DeepStack* 类多层方案是否隐瞒分层有效 token 数、核实高分 TTFT 实测口径 |
| **`W2-Method-Architect`** | Phase 2（1M/2M/4M 全链阿姆达尔账本、5 道硬墙推演、起草 1–3 个 `L4` 潜力完整 `Method`） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：设计端到端 ViT 早压 / 可微频域–通道架构，正面回应随机基、整图缩小与定位寻址三重挑战 |
| `W3-Novelty-Scout` | Phase 3a（继承 V1 + V2 `W1` 台账，仅补候选特有组合的增量完整近邻） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准增量查重，重点排查 2024–2026-12 ViT 频域早压、高分文档压缩与多层视觉融合完整对手 |
| **`W3-Judge-Redteam`** | Phase 3b（完整方法 Δ 裁决、三项杀手对照门、Scope Gate、Method 评分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：严审相对随机基、普通空间打包与整图缩小的独有预测，给出冲刺 `L4 / P≥4` 的路线裁决 |
| `W4-Scale-Exp-Designer` | Phase 4a（核查两级多卡验证设计：Tier-P 1M–2M 高分 Pilot + Tier-S 4–8 卡完整主表） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 核实高分 ViT 改造/训练显存、FlashAttention 兼容、GPU·h 与 Matched-Training 对照；若不可行退回 `W3-Judge` 复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部 V2 文档、高分 TTFT 账本与导读真实性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：终审全链 FLOPs/TTFT 拆账、跨层有效预算透明度、训练公平锁与导读结论 |

---

## 1. V2 目标交付物清单（全部独立落盘于 `topics/candidates/fourier-channel-space-asymmetric/`）

| 文件 | 阶段 / 负责人 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS-V2.md` | Phase 0 建档，全程更新 | V1 继承摘要、V2 增量防扎堆快检结果、审核纠错链与最终恢复点 |
| `01-V2-DELTA-LANDSCAPE.md` | Phase 1（主进程合并） | 顶部 1 页增量摘要 + ① ViT 早压/高分文档/多层融合增量台账（≤25 篇）+ ② 可微正交层/神经特征编码/高分缩放律原语库（≤12 篇） |
| `02-V2-SCALE-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟 V2 裁决表」+ **1M/2M/4M 像素全链 TTFT 阿姆达尔账本** + 5 道新硬墙推演 + 1–3 个完整 `Method` + 完整近邻 Δ 矩阵、Scope Gate、Method 评分与**路线级裁决** |
| `03-V2-SCALE-EXPERIMENTS.md` | Phase 4a（仅存活时产出） | **两级多卡验证设计**：Tier-P（1–4×80GB，1–2 天 Qwen2.5/3-VL 1M–2M 像素 DocVQA/OCR/定位 Matched Pilot，正面硬刚同训随机基/整图缩小/空间打包）+ Tier-S（4–8×A100/H100 完整主表、7B→32B 缩放与真机 TTFT 评测，命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE-V2.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **2 页高信噪比决策导读**：① 相对 V1（`V=3.30` 末层打包）放宽后的实质天花板跃升与最终结论；② 首选 Method 大白话解读（如何打赢随机基、整图缩小与 ViT 阿姆达尔墙）；③ 4–8 卡真实 GPU·h 账本与 Tier-P 决定性对照；⑤ 统一 **V2 四路横向 PK 卡** |

---

## 2. 分阶段增量任务编排

### Phase 0：继承 V1 档案 + 增量防扎堆快检（主进程直执，`astra`）
1. 只读复核本目录 V1 `../versions/STATUS-V1.md`、`../../literature/02-METHODS-AND-VERDICT.md`、`../../literature/READABLE-GUIDE.md`，以及只读参考 `MLLM/wiki/papers/vision/representation/FastVLM.md`、`2026-vtc-landscape.md` 方向 6（1M+ 像素 ViT 块级早压阿姆达尔实证）。
2. **2026-06 至 2026-12 增量防扎堆快检**：重点查训练型 ViT 频域/Octave 早压、高分 MLLM 多层频带融合与可微正交特征压缩，在 `../versions/STATUS-V2.md` 标出拥挤度分级。

### Phase 1：双路增量调研（2×`sol` 并行 → `A1` `sol` 审核）
- **`W1-V2-HighRes-InViT`（`sol`，上限 ≤25 篇，跳过 V1 已收）**：
  1. **训练型频域 ViT 与高分 ViT 早压**：*FastVLM*、*LLaVA-Mini*、*GFNet / AFNO / SpectFormer*、*ToMe / EViT / DynamicViT* 的 MLLM 高分训练适配版及 2025–2026 原生分辨率早压新作；
  2. **多层视觉融合 / DeepStack 生态**：*DenseConnector*、*MMFuser*、*Eagle / Cambrian-1*、*LLaVA-UHD*、*TextMonkey / Vary / DeepSeek-OCR* 及 2025–2026 针对 Qwen2.5/3-VL Merger/DeepStack 改造的新作；
  3. **1M–4M 高分与多页文档 VTC 专项对手**：*HiRED*、*PyramidDrop*、*MustDrop*、*DyCoke*、*ZoomEye / V\** 及 *MMLongBench-Doc / OmniDocBench / HR-Bench* 上的强基线。
- **`W1-V2-LearnedTC-Scale`（`sol`，上限 ≤12 篇，跳过 V1 已收）**：
  1. **可微正交层与神经率失真特征压缩**：Cayley/Householder 正交参数化、*Feature Coding for Machines (FCM)* 面向 MLLM 通道特征压缩、可微 Top-k/软率失真路由；
  2. **高分辨率 × Token 预算 × 模型规模缩放律**：2024–2026 关于高分 ViT vs LLM 算力配比与压缩缩放律的实证研究。
- **`A1-Fact-Audit`（`sol`，独立干净上下文）**：核实高分早压真实 TTFT、多层视觉注入隐藏 token 数口径、以及 2026 下半年新对手的一手页码，缺陷记入 `../versions/STATUS-V2.md` 修正后放行 Phase 2。

### Phase 2：高分全链账本、5 道硬墙与完整 `Method` 起草（`W2-Method-Architect`，`astra`）
- 起草 **1–3 个真正高上限的完整 `Method`（允许仅交 1 个最强方案或诚实判无解）**，须全部过以下 **5 道新硬墙**：
  1. **正面回应 *Braco* Fig.3b + 三项杀手级同训对照**：每个候选必须写出相对以下三臂的**可证伪独有预测**——① 同训练配方的**随机正交空间基替换 DCT/Haar**；② 同参数/同算力的**无频域空间打包/重采样**（Pixel-Shuffle+MLP / *TokenPacker*）；③ 同等视觉 token 预算的**直接整图下采样（Image Resize）**（防重演 *Foveated* Table 1 反杀）；
  2. **1M / 2M / 4M 像素全链 TTFT 阿姆达尔账本**：分项核算 `ViT 前向 + 频域变换/路由 + Merger/Projector + LLM Prefill（含 DeepStack 多层）+ Decode` 的 FLOPs 与延迟（区分 7B–8B 与 32B）；若不在 ViT 内省算，须正面论证为何不会在 2M–4M 像素卡死在 ViT 墙上；
  3. **物理序列 $K'$、跨层有效预算与块内定位透明度**：若使用跨层 DeepStack 注入，必须分别披露入口层 $K_0$ 与各注入层 $K_l$ 的真实有效预算（严禁隐藏总特征数）；并正面解决同块多目标/密集排字的寻址退化问题；
  4. **严格剥离“训练红利”与“算子红利”**：强制区分 **Matched-Training 归因表**（同初始化、同数据、同步数、同可训模块）与 **System-Level 主表**，覆盖高分文档 OCR、细粒度定位与通用/幻觉护栏，并记录生成长度；
  5. **FlashAttention 兼容与硬件规整性**：若在 ViT 中层分流通道，须保证高低频两支均为规整张量、兼容 FlashAttention/SDPA，绝不靠低效动态散点索引导致理论省 FLOPs、实测更慢。

### Phase 3：增量完整查新与路线级裁决（`W3-Novelty-Scout` `sol` → `W3-Judge-Redteam` `astra`）
1. **`W3-Novelty-Scout`（`sol`）**：继承 V1 + V2 `W1` 台账，仅补 Phase 2 候选特有组合的增量完整查重（2023–2026-12）。
2. **`W3-Judge-Redteam`（`astra`，独立干净上下文）**：执行 Stage A（Novelty `≥L3` 冲 `L4` + Falsifiability + Scope Gate + 三项杀手对照预测审核）、按 `Method` 公式 **`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`** 打分（目标冲 `P ≥ 4`，单列 `T` 与 `R` 备注），并必交**路线级裁决**（全灭时至多授权 `W2` 重构 1 轮，否则直接终止）。

### Phase 4：两级多卡验证设计 → 撰写 V2 导读 → 独立终审（`W4` `sol` → 主进程写导读 → `A4` `astra` 终审）
1. **`W4-Scale-Exp-Designer`（`sol`，仅存活时启动）**：设计 `03-V2-SCALE-EXPERIMENTS.md`——① **Tier-P（1–4×80GB，1–2 天决定性高分 Pilot）**：直接在 Qwen2.5/3-VL 真实 1M–2M 像素 DocVQA/OCRBench/RefCOCO 切片上做 Matched 轻适配，正面硬刚同训随机基、整图缩小与空间打包；② **Tier-S（4–8×A100/H100，完整主表与 7B→32B、1M→4M 缩放验证）**；若显存/延迟或实现路径不成立，退回 `W3-Judge` 定向复议。
2. **主进程起草 `../../literature/READABLE-GUIDE-V2.md`（`astra`）**：2 页平实中文，对比 V1 与 V2 的跃升、讲透为何这次能打赢随机基与整图缩小，附统一 **V2 四路横向 PK 卡**。
3. **`A4-Final-Audit`（`astra`，独立干净上下文）**：终审 `../../literature/READABLE-GUIDE-V2.md` 及全部 V2 文档、1M–4M 全链账本与跨层预算透明度；主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）
1. **结局 A · Phase 0 红灯**：主进程将最接近完整工作交 `W1` 优先深核，自主收敛或提前产出终止版 `../../literature/READABLE-GUIDE-V2.md` 经 `A4` 终审交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体替代机制时主进程授权 `W2` 至多重构 1 轮并复评；否则跳过 `W4`，产出终止版 `../../literature/READABLE-GUIDE-V2.md` 经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给路线首选 → `W4` 核查两级多卡验证可行性（若推翻假设由 `W3-Judge` 复议）→ 主进程起草 `../../literature/READABLE-GUIDE-V2.md` → `A4` 终审定稿。**终审定稿即全部完成，直接交付最终路线结论。**
