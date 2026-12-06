# 并发探索任务书（路 1 / 4）：嵌套正交基泛化——单权重任意预算与原生动态分辨率 Fourier–Qwen 统一接口

> **给执行主进程（GPT Orchestrator）的独立运行约定**：本任务**独立运行**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式，**不引入该工作流的段间人工选题暂停**。**Phase 0–4 已获连续执行授权**：主进程拥有本路线内的自主处置权（推进、收敛、至多 1 轮重构或提前终止），全程自主闭环并交付最终路线结论（`推进` / `暂缓` / `终止`）。
> **研究定位与可读性要求**：本课题承接 [fourier-backbone-landscape](../../../../projects/fourier-backbone-landscape/literature/reading-guide.md) 的 Fourier/2D-DCT 主干资产，目标是利用 2D-DCT 天然的**嵌套正交前缀结构**，彻底解决现有单图 Fourier 家族“逐预算全参重训 + 非方图/原生 Qwen 接口失配 + 读字退化”三大部署死穴，构建简洁通用的 **Any-Budget & Native-Resolution Transform Tokenizer**。底层台账可详尽以便查证，但**必须交付 2–3 分钟可读决策导读 `../../literature/READABLE-GUIDE.md`**；严禁退化为纯归因诊断。

---

## 0. 全局硬约束与工作边界

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 严格限定在 **Tier 1（文献、跨界原语与方法设计）+ Tier 2（静态资产与先导探针规划）**。
   - **严禁**安装环境、下载权重/数据集或运行 GPU 训练/推理命令；所有未实跑命令标 `unverified`，显存与耗时标 `estimate` 并说明估算依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` **严格只读**；已有参考目录 `topics/projects/fourier-backbone-landscape/`、`topics/archive/freq-spatial-hybrid-vtc/` **只读复用**，不得修改。
   - 本课题所有产出统一写入：`c:\Users\ZENGZX\Desktop\VTC Research\topics\fourier-any-budget-native-res\`。
2. **证据与溯源纪律**：
   - 正交标注资产状态：`Literature`（`unread`/`screened`/`partial`/`read`）、`Code`（`unchecked`/`docs-browsed`/`core-path-verified`）、`Resources`（`unchecked`/`requirements-listed`/`blocked`）、`Execution`（本轮恒为 `not-run`）。
   - 关键主张与数字逐条标注来源：`primary-paper`、`secondary-relay`、`workspace-inference`、`estimate`。**摘要与搜索片段仅用于初筛，严禁冒充全文证据。**
   - 同一工作的 arXiv 与顶会正式版合并去重，明确区分 *已录用/已发表*、*预印本*、*在审*。
3. **本课题核心研究问题与物理硬墙防线**：
   - **主改造 SOTA Baseline**：*Fourier Compressor*（ECCV 2026，LLaVA 逐预算单训 36/64/144/256、Qwen2.5-VL 需全开 ViT+Merger+LLM 训 600k 且固定轴比）与 *Braco*（NeurIPS 2026，仅支持方格且逐档全参重训 ~55 A100 GPU·h/档）；最终对手包含 *Matryoshka (M³)*、*MQT-LLaVA*、*FMVR*、*TokenPacker*、*QueCC*、*VisionZip*。
   - **核心泛化切口**：正交 2D-DCT 的低频截断天然是严格嵌套子空间（$r_1\times r_1 \subset r_2\times r_2$，类似 JPEG 渐进编码与 Matryoshka 表示），理论上不应为每个预算档重训整套 LLM，也不应被死锁在固定方格上。重点探索：
     - `A1` **单权重弹性任意预算（Progressive / Any-Budget）频域表示**：一个轻适配权重（冻结 LLM 主干或仅轻量 LoRA/Projector）在推理时无缝支持 16–256（或任意保留率）连续/多档预算切换；
     - `A2` **原生动态分辨率与现代多维位置接口（Qwen2.5-VL / Qwen3-VL）**：非方形任意 $(H, W)$ 的自适应长宽比截断、幅值重标定（$\sqrt{K/L}$）、原图支撑中心 2D M-RoPE 对齐与 Qwen3 DeepStack 多层视觉注入同步；
     - `A3` **弹性预算下的细粒度/OCR 补偿**：在极低到中高预算的连续谱上，以统一低开销机制平衡全局布局与可读小字。
   - **必须正面解决的物理与协议硬墙**：
     1. **训练曝光与公平对照红墙（`AGENTS.md §7 #4`）**：多预算联合训练若在单 epoch 内对每图算多尺度损失，会隐式放大数据曝光；设计方案须显式区分“单权重弹性接口增益”与“多尺度训练暴露增益”；
     2. **单权重弹性折损边界**：明确回答单权重多预算相对“逐档专训（如 Braco/Fourier）”是否存在明显精度天花板折损（尤其在极低 9–36 槽 vs 中高 144 槽之间的梯度冲突）；
     3. **原生 Qwen 接口真实性**：必须把非方图取整、2×2 Merger 后布局、M-RoPE 与 DeepStack 支路的张量对齐写到精确维度与位置公式。
4. **并发、单写者与精准模型分派（不鲁莽上 Astra）**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（总上限 ≤ 3）；子代理不得再派发下级代理；主进程统一写盘。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 选用理由与核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、路线处置与起草 `../../literature/READABLE-GUIDE.md` | 串行主控 | **`gpt-6.2-astra (high)`** | 种子复用、防扎堆快检、文档总装，并握有红灯处置、是否授权 1 轮重构、是否启动 `W4` 与最终「推进/暂缓/终止」定论权 |
| `W1-VTC-AnyBudget-Native` | Phase 1（多预算弹性 VTC、原生动态分辨率 Qwen 压缩与轻适配近邻） | 与 `W1-CrossDomain` 并行 | `gpt-6.2-sol (high)` | 回答“别人已做到哪”，高吞吐检索、去重与一手页码建表 |
| `W1-CrossDomain-Progressive` | Phase 1（渐进正交编码、Matryoshka 表示、连续 RoPE/非方图插值原语） | 与 `W1-VTC` 并行 | `gpt-6.2-sol (high)` | 回答“有哪些跨领域机制值得借”，提取渐进变换与弹性训练原语 |
| `A1-Fact-Audit` | Phase 1 审核（聚焦会改变方向判断的关键证据） | 独立干净上下文 | `gpt-6.2-sol (high)` | 重点核查现有方法是否已实现单权重多预算+原生 Qwen 频域接口、核验训练成本口径 |
| **`W2-Method-Architect`** | Phase 2（锁定改造对象、硬墙推演、起草 1–4 个完整 `Method` 或诚实判无解） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：弹性频域架构设计 + 非方图 M-RoPE/DeepStack 与多尺度优化冲突推演 |
| `W3-Novelty-Scout` | Phase 3a（继承 `W1` 台账，仅补候选特有的机制组合与完整近邻） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准增量查重，避免重复搜 `W1` 已有文献 |
| **`W3-Judge-Redteam`** | Phase 3b（完整方法 Δ 裁决、Scope Gate、新公式打分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：冷酷防换皮且防错削成窄诊断；逐候选评分后给出路线首选或全线止损依据 |
| `W4-Probe-And-Assets` | Phase 4a（核查首选方案能否用最小区分性探针验证 + 静态资产） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 静态可行性与 24G 分钟级先导探针测算；若推翻可行性假设，退回 `W3-Judge` 定向复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部文档、路线结论与依据一致性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：在主进程写完 `../../literature/READABLE-GUIDE.md` 后终审导读结论、逻辑自洽性与证据边界 |

> 若当前运行环境无法按名指定子代理模型，须在 `../versions/STATUS-V1.md` 如实登记实际模型，严禁静默降级。

---

## 1. 目标交付物清单（全部落盘于 `topics/candidates/fourier-any-budget-native-res/`）

| 文件 | 负责人 / 阶段 | 核心内容与可读性要求 |
| --- | --- | --- |
| `../versions/STATUS-V1.md` | Phase 0 建档，全程更新 | 阶段恢复点、种子资产映射、**近 6 个月防扎堆快检结果**、审核纠错链（`原判断 → 证据 → 修订 → 状态`） |
| `../../literature/01-LANDSCAPE-AND-PRIMITIVES.md` | Phase 1（主进程合并） | 顶部 1 页可读版图摘要 + ① 弹性预算/原生分辨率/轻适配 VTC 台账（≤20 篇）+ ② 跨领域渐进编码与连续坐标原语库（≤12 篇） |
| `../../literature/02-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟裁决表」+ 主改造 baseline 与痛点证据 + 物理/训练硬墙排查表 + 1–4 个完整 `Method` 方案（或无解论证）+ 完整近邻 Δ 矩阵、Scope Gate、新版 `Method` 评分（`V` 含 `P`、`R` 作备注）与**路线级裁决** |
| `../../designs/03-FIRST-PROBES.md` | Phase 4a（仅存活时产出） | 路线首选方案（及必要备选）的**单卡 24G 分钟级区分性探针**与可行性判断、40–80G 轻适配扩展路径、固定仓库 commit / 权重资产清单（命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **专门给研究者读的 2–3 分钟决策指南**：① 路线最终结论（`推进` / `暂缓` / `终止`）与拥挤度；② 路线首选的完整 Method（大白话讲清原理、改造环节、跨界思想与硬墙解法，或终止依据）；③ 最大对手与赢面；④ 单卡首日探针；⑤ 供 4 路横向 PK 的标准打分卡 |

---

## 2. 分阶段任务编排与执行细则

### Phase 0：只读种子摸底 + 近 6 个月防扎堆快检（主进程直执，`astra`）

1. **复用本地已核事实**：只读读取：
   - `topics/projects/fourier-backbone-landscape/literature/reading-guide.md`、`SYNTHESIS.md` 与 `04-REPRO-PLAYBOOK.md`（提取 *Fourier* 7 组官方权重含 Qwen2.5-VL-3B-0.67 的全参微调配方、*Braco* 逐档重训成本、*FMVR* 与 *Fre-Res* 线索）；
   - `topics/archive/freq-spatial-hybrid-vtc/literature/LITERATURE.md`（提取源码级 $\sqrt{L/K}$ 幅值膨胀、Qwen2.5 `update_grid_thw_inplace` 与 Qwen3 DeepStack `CAR` 接口事实）；
   - `c:\Users\ZENGZX\Desktop\MLLM\maintenance\research\2026-11-24-compression-placement-adaptation.md`（提取 *Matryoshka* 多预算训练数据暴露审计结论，严格只读）。
2. **近 6 个月（2026-06 至 2026-12）arXiv + 顶会防扎堆快检**：
   - 检索 `("visual token" OR "VLM" OR "MLLM") AND ("any-budget" OR "matryoshka" OR "elastic" OR "progressive") AND (DCT OR Fourier OR frequency OR "Qwen2.5-VL" OR "Qwen3-VL")` 及 `("frequency" OR "DCT") AND ("M-RoPE" OR "dynamic resolution" OR "DeepStack")`；
   - 在 `../versions/STATUS-V1.md` 标出拥挤度分级（绿/黄/红灯）。若亮红灯，主进程将最接近完整工作交 `W1` 优先深核，自主收敛或提前走终止闭环。

---

### Phase 1：双路并行调研——弹性/原生分辨率 VTC vs 跨界渐进原语库（2×`sol` 并行 → `A1` `sol` 审核）

#### `W1-VTC-AnyBudget-Native`（`gpt-6.2-sol (high)`）
- **职责**：扫描 2024–2026 顶会 + 2026 下半年 arXiv 中做**单权重多预算（Elastic/Matryoshka/Progressive）**、**原生动态分辨率（Qwen2/2.5/3-VL）压缩接口**及**冻结主干轻适配频域/变换压缩**的代表作（上限 **20 篇**，如 *M³*、*MQT-LLaVA*、*FMVR*、*Fre-Res*、*Projector Is All You Train*、*CAPT*、*CAR*、*ViCO* 等及最新预印本）。
- **重点核查维度**：更新了哪些模块与训练总 GPU·h；单权重多预算是否掉分；如何处理非方形高宽比与 M-RoPE / DeepStack；TextVQA / DocVQA / OCRBench / RefCOCO 保留率。

#### `W1-CrossDomain-Progressive`（`gpt-6.2-sol (high)`）
- **职责**：跳出 VTC 小圈子，检索**渐进正交变换、嵌套表示学习与连续位置接口**的成熟原语（上限 **12 篇**）：
  1. **渐进变换与嵌套前缀**：JPEG 渐进光谱选择/逐次逼近、Matryoshka Representation Learning（NeurIPS 2022）及多尺度防梯度冲突调度；
  2. **非方形与连续坐标接口**：NaViT / FlexiViT 的可变分辨率与补丁插值、连续 2D 坐标/NTK/YaRN RoPE 缩放与频域支撑中心编码；
  3. **轻适配与特征校准原语**：AdaLN / FiLM 预算条件调制（告诉冻结/轻适配模型当前处于哪个截断档位 $K$）、低秩跨预算 Adapter。

#### `A1-Fact-Audit`（`gpt-6.2-sol (high)`，独立干净上下文）
- **聚焦会改变方向判断的关键证据**：重点核实 *FMVR*、*Fre-Res* 及近期预印本是否已解决“单权重弹性 Fourier + 原生 Qwen M-RoPE”；核实训练成本与多预算数据暴露口径；缺陷入 `../versions/STATUS-V1.md` 纠错链并由主进程修正后放行 Phase 2。

---

### Phase 2：主改造对象锁定、硬墙推演与完整 `Method` 起草（`W2-Method-Architect`，`astra`）

- **职责**：单人综合架构设计（不按 A1/A2/A3 凑数），严禁写纯诊断或补丁堆砌。
- **必完成 3 项硬任务**：
  1. **锁定改造对象与痛点锚点**：以 *Fourier Compressor* / *Braco* 为主改造对象，锚定其逐档全参重训成本、Qwen2.5/3-VL 动态分辨率适配缺口与读字退化（`primary-paper`）；单列最终对手（*M³* / *FMVR* / *TokenPacker* / *VisionZip*）。
  2. **物理与训练硬墙推演表**：精确给出非方形 $(H, W) \to (r_h, r_w)$ 的长宽比保持截断、幅值校准、M-RoPE / DeepStack 同步映射公式，以及如何用单套轻适配权重缓解极低与中高预算间的优化冲突（并写清等数据曝光对照方案）。
  3. **起草 1–4 个独立、简洁、具备主文体量的 `Method` 候选（允许仅交 1 个最强方案或诚实判无解）**：写清一句话核心原语、跨界思想、拟推动的「预算弹性 × 质量 × 训练成本」工作点、相对简单替代（如单权重 AvgPool / 逐档 Fourier / 免训校准）的不同预测，以及先导与轻适配路径。

---

### Phase 3：增量完整查新、新 Skill 评分与路线级裁决（`W3-Novelty-Scout` `sol` → `W3-Judge-Redteam` `astra`）

1. **`W3-Novelty-Scout`（`gpt-6.2-sol (high)`）**：继承 `W1` 台账，仅针对 Phase 2 成形候选特有的机制组合做增量查重（2023–2026-12），优先补齐最接近完整方法的一手定位（排除未实证网页提案与异设定远亲）。
2. **`W3-Judge-Redteam`（`gpt-6.2-astra (high)`，独立干净上下文）**：复用新版 `SKILL.md` §6–§7 判据：
   - 完整 CPW Δ 对照表 + 三项硬裁决 + **Stage A（Novelty `≥L3` + Falsifiability + Scope Gate）**；
   - 诊断降级与全灭处置：若全部淘汰/降级，写清依据并判断是否存在本路内的具体替代机制供主进程授权 `W2` **至多重构 1 轮**，否则直接走终止结局、跳过 `W4`；
   - 通过项按 **`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`** 打分（单列 `T` 与 `R` 备注，守 `N≥3, S≥3, P≥3`），并必交**路线级裁决**（首选哪个、为何胜出，或为何暂缓/终止）。

---

### Phase 4：先导探针可行性核查 → 撰写导读 → 独立终审（`W4` `sol` → 主进程写导读 → `A4` `astra` 终审）

1. **`W4-Probe-And-Assets`（`gpt-6.2-sol (high)`，仅存活时启动）**：
   - 核查路线首选方案能否在**单卡 24 GB、分钟级**完成最小区分性探针（如：在原生冻结 Qwen2.5-VL-3B/7B 与官方 *Fourier-Qwen2.5-VL-3B-0.67* 上，零训练扫多档非方形截断比 × 开关 $\sqrt{K/L}$ 校准 × 原图 M-RoPE 对齐，对照 AvgPool，在 TextVQA/DocVQA/GQA 小切片上测出相变曲线；全部命令标 `unverified`、显存耗时标 `estimate`）；
   - 列出 **Tier-M（40–80 GB）单权重轻适配（Projector/LoRA）验证方案**与 **Tier-L（多卡）完整对打方案**；
   - 若 `W4` 推翻可行性假设，退回 **`W3-Judge` 定向复议**后再进导读撰写。
2. **主进程起草完整 `../../literature/READABLE-GUIDE.md`（`gpt-6.2-astra (high)`）**：1.5–2 页平实中文，含最终结论（`推进/暂缓/终止`）、首选方法大白话解读（或终止依据）、最大对手与赢面、单卡首日探针，以及**统一 4 路横向对比卡**。
3. **`A4-Final-Audit`（`gpt-6.2-astra (high)`，独立干净上下文，位于导读之后）**：终审 `../../literature/READABLE-GUIDE.md` 及全部底层依据（`01`–`03`、`../versions/STATUS-V1.md`），核查逻辑、接口公式、评分与证据边界；主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）

1. **结局 A · Phase 0 红灯（近 6 个月直接近邻 >8 篇）**：主进程将最接近完整工作交 `W1` 优先深核；确认高度覆盖后自主收敛至剩余差异，或直接产出「终止本路」版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体且在本路内的替代机制时，主进程授权 `W2` **至多重构 1 轮**并由 `W3` 复评；否则直接跳过 `W4`，产出「终止本路」版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给出路线首选 → `W4` 核查最小区分探针可行性（若推翻假设由 `W3-Judge` 复议）→ 主进程起草完整 `../../literature/READABLE-GUIDE.md` → `A4` 终审全部产物与导读 → 主进程修正定稿。**终审定稿即全部完成，直接交付最终路线结论。**
