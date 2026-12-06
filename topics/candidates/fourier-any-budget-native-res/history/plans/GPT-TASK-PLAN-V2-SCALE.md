# V2 增量探索任务书（路 1 / 4 · Scaling 版）：放宽单卡与冻结限制——原生频谱流直读、零重算渐进 KV 与压缩感知后训练

> **给执行主进程（GPT Orchestrator）的独立增量运行约定**：本任务是 [V1 任务书](GPT-TASK-PLAN.md) 的**高格局 Scaling 增量版**，**独立连续运行 Phase 0–4（已获连续执行授权）**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式，不引入段间人工选题暂停。主进程握有本路线内最终处置权（`推进` / `暂缓` / `终止`）。
> **核心增量定位**：V1 因被“冻结宿主 + 24G 零训练探针 + 必须 iDCT 还原成空间槽 + 3B 单图 576 槽”锁死，退化成了“形变 + QR 不规则低通重采样”并被同形变 Lanczos 逼平（`Conditional L3, V=3.15, C=2`）。本轮**正式解除单卡与冻结限制（升级至学术主流 4–8×A100/H100 80GB 训练/后训练算力，放宽至 7B–32B 宿主、多页文档/长上下文与 ViT-LLM 联合改造）**，但**保留 Fourier / 正交频域主干**，冲刺与空间重采样严格不可等价的 **`L3+ / L4` 顶会主文方法**。
> **严禁覆写 V1**：保留 V1 全部 6 份文件只读不动，V2 所有增量产出统一使用 `*-V2.md` 独立命名，并在最终交付面向研究者的 2 页可读导读 `../../literature/READABLE-GUIDE-V2.md`。

---

## 0. 全局硬约束、V1 复用边界与 V2 放宽清单

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 限定 **Tier 1（增量文献、跨界原语与方法架构）+ Tier 2（多卡规模实验协议与静态资产核查）**；严禁安装依赖、下载权重或启动 GPU 运行；未实跑命令标 `unverified`，显存/GPU·h 估测标 `estimate` 并写明依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` 及同工作区其他路线目录**严格只读**；本目录 V1 档案（`../versions/STATUS-V1.md`、`01`–`03`、`../../literature/READABLE-GUIDE.md`、`GPT-TASK-PLAN.md`）**只读复用，绝不覆写**。
   - 证据标签（`primary-paper` / `secondary-relay` / `workspace-inference` / `estimate`）与正交状态纪律同 V1；摘要仅作初筛，严禁冒充全文证据。
2. **V1 资产强制复用与“禁回头路”黑名单**：
   - **直接继承，严禁重扫**：V1 `../../literature/01-LANDSCAPE-AND-PRIMITIVES.md` 已核的 17 篇冻结单图基线与 12 篇经典形变/变换原语、`../versions/STATUS-V1.md` 全部 6 条 `verified` 纠错（Fourier Qwen 全参 600k×2、Braco 55.2/68 A100 GPU·h、M³ Eq.3.2 曝光口径、VisionSelector/DiFiT 冻结单权重能力等），以及 `../../designs/03-FIRST-PROBES.md` 已固定的 Qwen2.5-VL / Qwen3-VL DeepStack 源码符号。
   - **V2 永久禁入黑名单**：严禁再提出任何「冻结宿主 + merger 后小格 iDCT 还原 + 质数槽 QR 拼接」类变体；严禁把时间浪费在硬凑质数 $K$（如 $K=23$）的空间网格上。
3. **V2 明确放宽的 5 项边界（相对 V1 全面扩容）**：
   - **算力与训练自由度**：放宽至 **4–8×A100/H100（80GB）**，允许数十至数百 GPU·h 级的联合微调/后训练（开放 ViT 中后层或 Adapter + Merger + LLM 全参/高秩 LoRA + 渐进自蒸馏 / GRPO 压缩感知后训练；仍禁止百卡从头预训练 7B+ 基座）。
   - **表示形态自由度**：**允许彻底抛弃小格 iDCT 还原**，让 MLLM 通过训练直接消费**严格前缀嵌套的正交频率系数流 / 多频带混合流**。
   - **模型与任务 Scaling**：主战场升级为 **Qwen2.5-VL-7B/32B 与 Qwen3-VL-8B/32B**（3B 仅作跨规模 Scaling 曲线的左端点）；任务覆盖 **高分密集单图（DocVQA / OCRBench / InfoVQA / RefCOCO）+ 多页文档/多图长上下文（MP-DocVQA / MMLongBench-Doc / SlideVQA / MuirBench）+ 长 CoT 输出**。
   - **与其他 3 路严格正交分工**：本路专攻**“前缀嵌套原生频谱系数流 + 零重算渐进 KV + 自蒸馏/GRPO 后训练 + 多页率失真解锁 + 跨模型规模缩放”**；不涉足 GDN 混合线性骨干（路 2）、不做 ViT 内 Octave 通道劈裂与块内通道秩打包（路 3）、不做视觉生成/DiT（路 4）。
4. **重点探索的 4 个 V2 高格局切口（允许聚焦合并为 1–2 个最强主方法，不凑数）**：
   - `S1` **真前缀嵌套「原生频谱系数流」端到端适配 + 零重算渐进 KV**：彻底告别小格 iDCT，让 MLLM 按因果嵌套顺序（低频→中频→高频）直接解码 2D-DCT/Wavelet 系数流——预算从 $K_1$ 扩到 $K_2$ 时前 $K_1$ 个视觉 KV 100% 冻结零重算，仅增量 prefill 新增高频系数；天然支持任意整数 $K$ 与测试时按需扩频（Test-Time Spectral Scaling）。
   - `S2` **渐进频谱自蒸馏 + 压缩感知 GRPO 后训练**：以同权重全频谱作在线教师做多预算一致性蒸馏（缓解极低槽与中高槽梯度冲突），并探索用 GRPO（正确率 × 频谱前缀长度联合奖励）让模型自主决定何时停在低频、何时拉取高频。
   - `S3` **高分多页文档 / 多图长上下文的「跨页渐进正交频谱缓存与率失真解锁」**：面对 20–100 页高分 PDF（10k–100k 原始槽），全量页面以极低频前缀（4–16 槽/页）常驻保全局目录与跨页布局，再按问题/熵/率失真能量对命中关键页零重算增量解锁中高频正交带。
   - `S4` **跨 3B → 7B/8B → 32B 的「频谱直读涌现缩放律」与 ViT–DeepStack 分层协同**：检验大参数量 LLM 经后训练后直接解码正交系数流是否出现相对空间重采样的能力跃迁，以及原生分辨率下 ViT 前端/Qwen3 DeepStack 频带分级注入的联合收益。
5. **并发、单写者与模型分派（沿用已验证的高效配置）**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（上限 ≤ 3）；子代理不再派发下级代理；主进程统一写盘。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、路线处置与起草 `../../literature/READABLE-GUIDE-V2.md` | 串行主控 | **`gpt-6.2-astra (high)`** | V1 继承、增量防扎堆快检、文档总装，握有红灯处置、至多 1 轮重构授权、是否启动 `W4` 与最终「推进/暂缓/终止」定论权 |
| `W1-V2-Training-And-RL` | Phase 1（增量扫 RL/GRPO 压缩后训练、渐进蒸馏、因果/嵌套视觉 Tokenizer、多页文档压缩） | 与 `W1-V2-Scaling` 并行 | `gpt-6.2-sol (high)` | 补齐 V1 缺失的训练型/RL/蒸馏/多页强对手（上限 ≤25 篇，跳过 V1 已有） |
| `W1-V2-Scaling-And-Arch` | Phase 1（ViT 内/DeepStack 分层压缩、多模态压缩 Scaling Laws、渐进前缀 KV 跨界原语） | 与 `W1-V2-Training` 并行 | `gpt-6.2-sol (high)` | 补齐跨架构/缩放律/前缀 KV 原语（上限 ≤12 篇，跳过 V1 已有） |
| `A1-Fact-Audit` | Phase 1 审核（聚焦训练口径、RL rollout 成本与完整撞车证据） | 独立干净上下文 | `gpt-6.2-sol (high)` | 重点核查 *Sparsity Forcing*、*EPIC*、*FlexTok/TiTok*、*LensVLM* 等最新训练型对手是否已覆盖核心机制 |
| **`W2-Method-Architect`** | Phase 2（锁定训练型改造基线、反空间等价硬墙推演、起草 1–3 个 `L4` 潜力完整 `Method`） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：设计严格不可被 Lanczos/原生缩图等价复现的频谱流/多页/后训练方法，给出精确张量、位置与多卡算力账 |
| `W3-Novelty-Scout` | Phase 3a（继承 V1 + V2 `W1` 台账，仅补候选特有组合的增量完整近邻） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准增量查重，重点排查 2025–2026-12 RL/蒸馏/频域/渐进 Tokenizer 完整对手 |
| **`W3-Judge-Redteam`** | Phase 3b（完整方法 Δ 裁决、反空间等价门、Scope Gate、Method 评分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：执行“反空间重采样等价”一票否决，严查训练红利剥离，给出路线首选或全线止损依据 |
| `W4-Scale-Exp-Designer` | Phase 4a（核查首选方案的两级多卡验证设计：Tier-P 小时级 Pilot + Tier-S 4–8 卡主实验） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 核实多卡训练框架、7B/32B 显存与 GPU·h 估算、等曝光/等算力强对照；若不可行退回 `W3-Judge` 复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部 V2 文档、公平对照锁与导读真实性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：在主进程写完 `../../literature/READABLE-GUIDE-V2.md` 后终审全套 V2 证据链与结论 |

---

## 1. V2 目标交付物清单（全部独立落盘于 `topics/candidates/fourier-any-budget-native-res/`）

| 文件 | 阶段 / 负责人 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS-V2.md` | Phase 0 建档，全程更新 | V1 继承摘要、V2 增量防扎堆快检结果、审核纠错链与最终恢复点 |
| `01-V2-DELTA-LANDSCAPE.md` | Phase 1（主进程合并） | 顶部 1 页增量版图摘要 + ① 训练型/RL/蒸馏/多页长上下文 VTC 增量台账（≤25 篇）+ ② 缩放律与前缀 KV/渐进 Tokenizer 原语库（≤12 篇） |
| `02-V2-SCALE-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟 V2 裁决表」+ 6 道新硬墙推演（反空间等价、等算力/等曝光锁、前缀 KV 折损等）+ 1–3 个完整 `Method` 方案 + 完整近邻 Δ 矩阵、Scope Gate、Method 评分与**路线级裁决** |
| `03-V2-SCALE-EXPERIMENTS.md` | Phase 4a（仅存活时产出） | **两级多卡验证设计**：Tier-P（1–2×80GB 数小时决定性 Pilot，如 7B 频谱直读+零重算渐进 KV 或 50 页文档增量解锁）+ Tier-S（4–8×A100/H100 天级完整主实验、跨 3B/7B/32B 缩放矩阵、等算力对照与固定代码/数据资产，命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE-V2.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **2 页高信噪比决策导读**：① 相对 V1 放宽限制后打开了什么新天花板与最终结论（`推进/暂缓/终止`）；② 首选 Method 大白话解读（为何不再被 Lanczos 逼平）；③ 相对 *Sparsity Forcing* / *Braco* / *M³* / *EPIC* 的真正赢面；④ 4–8 卡真实 GPU·h 账本与 Tier-P 决定性实验；⑤ 统一 **V2 四路横向 PK 卡** |

---

## 2. 分阶段增量任务编排

### Phase 0：继承 V1 档案 + 增量防扎堆快检（主进程直执，`astra`）
1. 只读复核本目录 `../versions/STATUS-V1.md`、`../../literature/02-METHODS-AND-VERDICT.md`、`../../literature/READABLE-GUIDE.md`，在 `../versions/STATUS-V2.md` 固化“已继承项”与“V2 禁入黑名单”。
2. **2026-06 至 2026-12 增量防扎堆快检**：重点检索训练型/RL/多页频域前缀压缩方向（`Sparsity Forcing / GRPO / progressive distillation / FlexTok / causal DCT visual token / multi-page progressive visual KV`），标出拥挤度分级（红灯则交 `W1` 优先深核最接近完整工作，自主收敛或走终止闭环）。

### Phase 1：双路增量调研（2×`sol` 并行 → `A1` `sol` 审核）
- **`W1-V2-Training-And-RL`（`sol`，上限 ≤25 篇，跳过 V1 已收）**：
  1. **RL / GRPO 压缩后训练**：深核 *Sparsity Forcing*（ICLR 2026）、*MARC / C-GRPO*、*AdaptVision*、*TPRL* 及 2026 下半年新作（记录真实 GPU·h、rollout 成本、是否真省 Prefill/KV）；
  2. **渐进自蒸馏与嵌套视觉 Tokenizer**：深核 *EPIC*（NeurIPS 2025）、*HieraTok*、*FlexTok / TiTok*、*FA-VAE*、*ViQ* 等可变长/嵌套 1D/频域视觉 Tokenizer；
  3. **多页文档/多图长上下文压缩**：深核 *LensVLM*、*Stateful Visual Encoders*、*UniPruneBench*、*FreshMem*（迁移至多页视角）及 2026 年在 MP-DocVQA / MMLongBench-Doc / SlideVQA 上的强基线。
- **`W1-V2-Scaling-And-Arch`（`sol`，上限 ≤12 篇，跳过 V1 已收）**：
  1. **ViT 内部/分层压缩**：*LLaVA-UHD v3*、*HIVE*、*HiDrop*、*FastVLM*、*Frequency-Aware Token Reduction*（NeurIPS 2025）；
  2. **视觉压缩 Scaling Laws 与测试时预算扩展**：3B–72B 跨模型规模视觉 token 压缩缩放律、Test-Time Budget Forcing 原语；
  3. **前缀复用 KV / 增量 Prefill 原语**：保证追加新频带时不破坏已缓存前缀 KV 与 M-RoPE 的架构/位置机制。
- **`A1-Fact-Audit`（`sol`，独立干净上下文）**：核实关键训练型新对手（尤其是 *Sparsity Forcing*、*EPIC*、*FlexTok*）的真实训练开销、发表状态与一手页码，确认是否存在单篇等价覆盖。

### Phase 2：方法重构与 6 道硬墙推演（`W2-Method-Architect`，`astra`）
- 基于 `01-V2-DELTA-LANDSCAPE.md` 起草 **1–3 个真正高上限的完整 `Method`（允许仅交 1 个最强方案或诚实判无解）**，须全部过以下 **6 道硬墙**：
  1. **反空间重采样等价硬墙**：必须在至少一项核心机理（真前缀零重算渐进 KV、ViT+LLM 全链路省算、多页长上下文高频按需解锁、或 7B–32B 频谱直读涌现）上与“同训练配方的原生降像素缩图 / Lanczos / M³ 空间池化”**严格不可等价**；
  2. **等算力/等数据公平锁（`AGENTS.md §7 #4`）**：明确设计同初始化、同数据流、同总训练 FLOPs 与 GPU·h 的三重强对照（同配方空间缩图/池化、随机正交基替换 DCT 正面回应 *Braco* Fig.3、外部训练强对手 *Sparsity Forcing* / *Braco* / *EPIC*）；
  3. **RL/蒸馏收益剥离锁**：若含 GRPO 或自蒸馏，强制设计“同 GRPO/同蒸馏 + 空间基线”对照，不把 RL 本身涨点错归给 Fourier；
  4. **渐进前缀 KV 三态折损锁**：若主打零重算渐进 KV，必须同时评估低频直答、旧 KV 冻结+高频增量追加、全量重算 $K_2$ 三者的质量与延迟差，并保留 V1 双专训折损对照；
  5. **全链路端到端账本（`AGENTS.md §7 #7`）**：覆盖 `ViT + 变换/路由 + Prefill + Decode（含长 CoT）+ 峰值显存`，正面与“同训练原生降像素缩图”比 Pareto 曲线；
  6. **分任务防掩盖锁（`AGENTS.md §7 #8`）**：硬性分列密集读字（DocVQA/OCRBench/TextVQA）、精确定位（RefCOCO）、多页长上下文（MMLongBench-Doc/MP-DocVQA）与通用 VQA。

### Phase 3：增量完整查新、反等价门禁与路线级裁决（`W3-Novelty-Scout` `sol` → `W3-Judge-Redteam` `astra`）
1. **`W3-Novelty-Scout`（`sol`）**：继承 V1 + V2 `W1` 台账，仅补 Phase 2 成形候选特有的机制组合查重（2023–2026-12）。
2. **`W3-Judge-Redteam`（`astra`，独立干净上下文）**：
   - 执行 Stage A 四门：**Novelty (`≥L3`，冲 `L4`) + Falsifiability + Scope Gate + 反空间重采样等价门**；
   - 按 `Method` 公式 **`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`** 打分（目标冲 `P ≥ 4`；`T` 按多卡学术验证口径单列、`R` 作备注），必交**路线级裁决**（首选方案、为何超越 V1 及训练对手，或全线止损依据）；
   - 全灭/退化时仅在存在本路具体替代机制下由主进程授权 `W2` **至多重构 1 轮**，否则直接走终止结局。

### Phase 4：两级多卡验证设计 → 撰写 V2 导读 → 独立终审（`W4` `sol` → 主进程写导读 → `A4` `astra` 终审）
1. **`W4-Scale-Exp-Designer`（`sol`，仅存活时启动）**：设计 `03-V2-SCALE-EXPERIMENTS.md`——① **Tier-P（1–2×80GB，数小时至 1 天决定性 Pilot）**：用 50k–150k 指令切片在 Qwen2.5/3-VL-7B/8B 上一刀验证核心不可替代性（如前缀频谱直读+零重算 KV vs 同训空间池化 vs 随机正交基）；② **Tier-S（4–8×A100/H100，天级完整主实验）**：涵盖 3B→7B/8B→32B 缩放矩阵、多页文档长上下文与真实 GPU·h/显存 `estimate`；若发现训练开销失控或核心对照不成立，退回 `W3-Judge` 定向复议。
2. **主进程起草 `../../literature/READABLE-GUIDE-V2.md`（`astra`）**：2 页平实中文，正面对比 V1 vs V2 格局跃升，附统一 **V2 四路横向 PK 卡**（最终结论、拥挤度、新颖档位、`V/P` 分、4–8 卡 GPU·h 估测、相对非频域强对手的不可替代性）。
3. **`A4-Final-Audit`（`astra`，独立干净上下文）**：终审 `../../literature/READABLE-GUIDE-V2.md` 及全部 V2 底层文档，严查训练公平锁、反空间等价性与证据边界；主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）
1. **结局 A · Phase 0 红灯**：主进程将最接近完整工作交 `W1` 优先深核，自主收敛或提前产出终止版 `../../literature/READABLE-GUIDE-V2.md` 经 `A4` 终审交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体替代机制时主进程授权 `W2` 至多重构 1 轮并复评；否则跳过 `W4`，产出终止版 `../../literature/READABLE-GUIDE-V2.md` 经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给路线首选 → `W4` 核查两级多卡验证可行性（若推翻假设由 `W3-Judge` 复议）→ 主进程起草 `../../literature/READABLE-GUIDE-V2.md` → `A4` 终审定稿。**终审定稿即全部完成，直接交付最终路线结论。**
