# 并发探索任务书（路 3 / 4）：打破全通道等带宽假设——通道–空间非对称频域视觉压缩

> **给执行主进程（GPT Orchestrator）的独立运行约定**：本任务**独立运行**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式，**不引入该工作流的段间人工选题暂停**。**Phase 0–4 已获连续执行授权**：主进程拥有本路线内的自主处置权（推进、收敛、至多 1 轮重构或提前终止），全程自主闭环并交付最终路线结论（`推进` / `暂缓` / `终止`）。
> **研究定位与可读性要求**：本课题承接 [fourier-backbone-landscape](../../../../projects/fourier-backbone-landscape/literature/reading-guide.md) 的 Fourier/2D-DCT 主干资产，目标是把“是否所有 ViT 通道都适合全图 Fourier 压缩”向上泛化为**通用视觉表示原语（Channel–Space Asymmetric Spectral Compression）**。底层台账可详尽以便后续查证，但**必须交付面向研究者的 2–3 分钟可读决策导读 `../../literature/READABLE-GUIDE.md`**；严禁把方法课题削成无独立价值的微观归因诊断。

---

## 0. 全局硬约束与工作边界

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 严格限定在 **Tier 1（文献、跨界原语与方法设计）+ Tier 2（静态资产与先导探针规划）**。
   - **严禁**安装环境、下载权重/数据集或运行 GPU 训练/推理命令；所有未实跑命令统一标 `unverified`，显存与耗时标 `estimate` 并说明估算依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` **严格只读**；已有参考目录 `topics/projects/fourier-backbone-landscape/`、`topics/archive/freq-spatial-hybrid-vtc/` **只读复用**，不得修改。
   - 本课题所有产出统一写入：`c:\Users\ZENGZX\Desktop\VTC Research\topics\fourier-channel-space-asymmetric\`。
2. **证据与溯源纪律**：
   - 正交标注资产状态：`Literature`（`unread`/`screened`/`partial`/`read`）、`Code`（`unchecked`/`docs-browsed`/`core-path-verified`）、`Resources`（`unchecked`/`requirements-listed`/`blocked`）、`Execution`（本轮恒为 `not-run`）。
   - 关键主张与数字逐条标注来源：`primary-paper`（PDF 原页/表/图/公式）、`secondary-relay`（转述）、`workspace-inference`（推演）、`estimate`（估算）。**摘要与搜索片段仅用于初筛，严禁冒充全文证据。**
   - 同一工作的 arXiv 与顶会正式版合并去重，明确区分 *已录用/已发表*、*预印本*、*在审*。
3. **本课题核心研究问题与物理硬墙防线**：
   - **主改造 SOTA Baseline**：*Fourier Compressor*（ECCV 2026，全通道统一 2D-DCT 低通）与 *Braco*（NeurIPS 2026，低频主干 + 全通道稀疏空间池化）；最终对手包含 *TokenPacker*、*QueCC*、*VisionZip*、*Bifocal*、*ApET*。
   - **待打破的默认假设**：现有 VTC 默认特征张量 $X \in \mathbb{R}^{H \times W \times D}$ 中所有 $D$ 个通道共享同一空间分辨率或同一频域截断窗（Isotropic Channel Bandwidth），导致低通截断一刀切糊掉 OCR/细粒度边缘，同时浪费通道轴的大量低秩冗余。
   - **重点探索的 3 个泛化方向（不限于此，允许在 Phase 1–2 补充更优原语）**：
     - `D1` **Octave / Sub-band 通道频带分流**：将 $D$ 维通道按频谱特性拆分为低频语义组（极小 2D-DCT 粗格）与高频细节组（高空间分辨率/稀疏高频点 + 低通道秩），经分组投影或异构 token 槽输入 LLM（乃至前移至 ViT 中后层早压）。
     - `D2` **3D 空间–通道联合正交压缩**：将 $(H, W, D)$ 联合视为三维视觉张量（如 2D 空间 DCT + 通道 PCA/DCT/分组秩分配），用通道维省下的冗余换取高频空间保真度。
     - `D3` **跨层/多尺度通道频带分工**：结合浅/中/深 ViT 层的频率语义分化（直接对接 LLaVA 多层特征与 Qwen3-VL DeepStack 多层视觉注入）。
   - **必须正面解决的物理硬墙**：凡涉及“不同通道用不同空间压缩率”，**必须显式证明输出如何形成合法且真实缩短的 LLM 输入序列 $K' \ll L$，以及空间坐标/M-RoPE 如何对齐**——严禁产出“拼回规整 $K \times D$ 矩阵导致序列长度根本没缩短”的伪方案。
4. **并发、单写者与精准模型分派（不鲁莽上 Astra）**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（总上限 ≤ 3）；子代理不得再派发下级代理。
   - 每个最终 Markdown 仅由**主进程 Orchestrator** 统一写盘。
   - **按任务性质选模型**：文献广搜、PDF 建表、静态资产核查与事实查漏子代理一律用 **`gpt-6.2-sol (high)`**；主进程统筹决策与 **3 个高推理刀刃子代理**（架构设计与物理硬墙推演、完整方法查新裁决与防窄化打分、独立逻辑终审）启用 **`gpt-6.2-astra (high)`**。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 选用理由与核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、路线处置与起草 `../../literature/READABLE-GUIDE.md` | 串行主控 | **`gpt-6.2-astra (high)`** | 种子复用、防扎堆快检、文档总装，并握有红灯处置、是否授权 1 轮重构、是否启动 `W4` 与最终「推进/暂缓/终止」定论权 |
| `W1-VTC-Channel-Freq` | Phase 1（VTC 通道/多尺度/频域近邻扫描） | 与 `W1-CrossDomain` 并行 | `gpt-6.2-sol (high)` | 回答“别人已做到哪”，高吞吐检索、去重与一手页码建表 |
| `W1-CrossDomain-Primitives` | Phase 1（跨界经典视觉/信号处理原语检索） | 与 `W1-VTC` 并行 | `gpt-6.2-sol (high)` | 回答“有哪些跨领域机制值得借”，提取 Octave/Sub-band/3D-DCT/通道分解公式 |
| `A1-Fact-Audit` | Phase 1 审核（聚焦会改变方向判断的关键证据） | 独立干净上下文 | `gpt-6.2-sol (high)` | 重点核查最接近方法是否已实现同类接口、序列长度口径与检索防漏 |
| **`W2-Method-Architect`** | Phase 2（锁定改造对象、硬墙推演、起草 1–4 个完整 `Method` 或诚实判无解） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：跨界原语综合 + 张量维度/RoPE/算力物理硬墙验算（不凑数，允许仅交 1 个最强方案或判无解） |
| `W3-Novelty-Scout` | Phase 3a（继承 `W1` 台账，仅补候选特有的机制组合与完整近邻） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准增量查重，避免重复搜 `W1` 已有文献 |
| **`W3-Judge-Redteam`** | Phase 3b（完整方法 Δ 裁决、Scope Gate、新公式打分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：冷酷防换皮且防错削成窄诊断；逐候选评分后给出路线首选或全线止损依据 |
| `W4-Probe-And-Assets` | Phase 4a（核查首选方案能否用最小区分性探针验证 + 静态资产） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 静态可行性与 24G 分钟级先导探针测算；若推翻可行性假设，退回 `W3-Judge` 定向复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部文档、路线结论与依据一致性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：在主进程写完 `../../literature/READABLE-GUIDE.md` 后终审导读结论、逻辑自洽性与证据边界 |

> 若当前运行环境无法按名指定子代理模型，须在 `../versions/STATUS-V1.md` 如实登记实际模型，严禁静默降级。

---

## 1. 目标交付物清单（全部落盘于 `topics/candidates/fourier-channel-space-asymmetric/`）

| 文件 | 负责人 / 阶段 | 核心内容与可读性要求 |
| --- | --- | --- |
| `../versions/STATUS-V1.md` | Phase 0 建档，全程更新 | 阶段恢复点、种子资产映射、**近 6 个月防扎堆快检结果**、审核纠错链（`原判断 → 证据 → 修订 → 状态`） |
| `../../literature/01-LANDSCAPE-AND-PRIMITIVES.md` | Phase 1（主进程合并） | 顶部 1 页可读版图摘要 + ① VTC 通道/频域/异构接口近邻台账（≤20 篇）+ ② 跨领域可借原语工具箱（Octave、Sub-band、3D 变换、通道低秩、Grouped Projector 等，≤12 篇） |
| `../../literature/02-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟裁决表」+ 主改造 baseline 与痛点证据 + 物理硬墙排查表 + 1–4 个完整 `Method` 方案（或无解论证）+ 完整近邻 Δ 矩阵、Scope Gate、新版 `Method` 评分（`V` 含 `P`、`R` 作备注）与**路线级裁决** |
| `../../designs/03-FIRST-PROBES.md` | Phase 4a（仅存活时产出） | 路线首选方案（及必要备选）的**单卡 24G 分钟级区分性探针**与可行性判断、40–80G 轻适配扩展路径、固定仓库 commit / 权重资产清单（命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **专门给研究者读的 2–3 分钟决策指南**：① 路线最终结论（`推进` / `暂缓` / `终止`）与拥挤度；② 路线首选的完整 Method（大白话讲清原理、改造环节、跨界思想与物理硬墙解法，或终止依据）；③ 最大对手与赢面；④ 单卡首日探针；⑤ 供 4 路横向 PK 的标准打分卡 |

---

## 2. 分阶段任务编排与执行细则

### Phase 0：只读种子摸底 + 近 6 个月防扎堆快检（主进程直执，`astra`）

1. **复用本地已核事实（零重复造轮子）**：只读读取：
   - `topics/projects/fourier-backbone-landscape/literature/reading-guide.md` 与 `01-FOURIER-LANDSCAPE.md`（提取 *Fourier Compressor*、*Braco*、*RDTok*、*TACT-KV*、*Frequency-Aware Token Reduction*、*FMVR*、*Fre-Res* 的既有结论与痛点）；
   - `topics/archive/freq-spatial-hybrid-vtc/literature/LITERATURE.md`（提取已踩过的 F3 通道打包 $K \times D$ 约束与 Qwen3 DeepStack 接口事实）；
   - `c:\Users\ZENGZX\Desktop\MLLM\wiki\efficiency\Compression-Information-and-Utilization.md`（查看遗留的“通道频率预算”假说背景，严格只读）。
2. **近 6 个月（2026-06 至 2026-12）arXiv + 顶会防扎堆快检**：
   - 用 4–5 组朴素关键词检索 `("visual token" OR "VLM" OR "MLLM") AND ("channel-wise frequency" OR "octave" OR "sub-band" OR "channel splitting" OR "3D DCT" OR "spatial-channel compression" OR "asymmetric bandwidth")`；
   - 在 `../versions/STATUS-V1.md` 给出**拥挤度分级**：`绿灯（<3 篇直接近邻）` / `黄灯（3–8 篇邻近但角度不同）` / `红灯（>8 篇直接近邻）`。**论文篇数只决定核查优先级**：若为红灯，主进程不暂停等人工，而是把最接近的完整工作交 `W1` 优先深核——确认已被高度覆盖后自主收敛至剩余差异，或直接提前交付「终止本路」版导读（经 `A4` 终审）。

---

### Phase 1：双路并行调研——VTC 现状 vs 跨领域经典原语库（2×`sol` 并行 → `A1` `sol` 审核）

#### `W1-VTC-Channel-Freq`（`gpt-6.2-sol (high)`）
- **职责**：全面扫描 2024–2026 顶会 + 2026 下半年 arXiv 中，在 MLLM/VLM 里碰过**通道维度压缩、通道频带分化、多尺度/多层视觉特征路由、非对称投影接口**的论文（上限 **20 篇**，去重并合并版本；若 Phase 0 亮红灯，优先深核最接近的完整工作）。
- **重点核查维度**：
  1. 是否只压空间 $L$、还是同时动了通道 $D$ 或多层特征（如 *RDTok* 通道 PCA、*TACT-KV* 三轴 DCT、*PADL* 特征维字典、*TokenPacker* 多层粗细交叉、*DeepStack* 多层注入）？
  2. 动了通道维后，**具体怎么把压缩表示送进 LLM**（省的是 KV 字节、ViT 算力、还是真正缩短 LLM token 序列长度 $K$）？
  3. 在 LLaVA-1.5 / Qwen2.5-VL / Qwen3-VL 上的实测收益（尤其是 TextVQA / DocVQA / OCRBench / RefCOCO）与真实训练/推理成本。

#### `W1-CrossDomain-Primitives`（`gpt-6.2-sol (high)`）
- **职责**：**主动跳出 VTC 小圈子**，系统检索 CV 主干网络、信号处理/图像编码与 Transformer 架构中，最适合解决“通道–空间频域异质性”的成熟思想（上限 **12 篇**，优先经典高引与 2024–2026 现代 ViT/DiT 移植版）。
- **必查 4 类原语簇**：
  1. **通道频带分流（Frequency-Split Channels）**：*Octave Convolution*（ICCV 2019）及其在 ViT/MLLM 的现代变体（如高/低频通道双路径、低频低分辨交互）；
  2. **多尺度小波/子带分解（Sub-band / Wavelet / JPEG Chroma-style Subsampling）**：类比图像编码里的色度下采样（亮度保留全分辨率、色度 4:2:0 下采样）迁移到 ViT 语义通道 vs 细节通道；
  3. **3D 联合正交变换与率失真分配**：空间 2D-DCT × 通道正交变换（KLT/PCA/1D-DCT）、水位（water-filling）比特/槽位分配；
  4. **ViT 通道频谱异质性的现成实证 + 非对称接口原语**：证明 ViT 通道确实分化为低频/高频/冗余通道的实证论文，以及 Grouped Projector / Multi-Head Cross-Scale Adapter / Matryoshka Channel Slicing 等接口设计。

#### `A1-Fact-Audit`（`gpt-6.2-sol (high)`，独立干净上下文）
- **聚焦会改变方向判断的关键证据**：优先深核最接近的完整方法是否已经实现了同类通道–空间接口、核实是否把“只省 KV 字节”混写成“缩短 LLM 序列长度”、抽查关键一手 PDF 定位与版本去重；缺陷记入 `../versions/STATUS-V1.md` 纠错链并由主进程修正后放行 Phase 2。

---

### Phase 2：主改造对象锁定、物理硬墙推演与完整 `Method` 起草（`W2-Method-Architect`，`astra`）

- **职责**：基于 `../../literature/01-LANDSCAPE-AND-PRIMITIVES.md` 进行单人综合架构设计（不按 D1/D2/D3 强行凑数），严禁写纯诊断题或堆砌补丁。
- **必完成 3 项硬任务**：
  1. **锁定改造对象与痛点锚点**：明确以 *Fourier Compressor*（及 *Braco* 混合范式）为主改造对象，列出其在 TextVQA/DocVQA/OCRBench、逐档重训或 Qwen 动态分辨率下的具体痛点与数据定位（`primary-paper`）；单列最终对手（*TokenPacker* / *VisionZip* / *Bifocal* / *ApET*）。
  2. **物理与工程硬墙推演表（核心把关）**：逐一给出绕开“不同通道不同空间率拼不回 $K \times D$”硬墙的可行数学/张量路径，必须精确写出输入张量 $(H, W, D)$ → 压缩表示形态 → 送入 LLM 的实际序列长度 $K'$ 与维度 $D_{\text{llm}}$ → 2D M-RoPE / 1D 位置编码方案 → 真实可省计算（ViT / Projector / LLM Prefill / KV）。
  3. **起草 1–4 个独立、简洁、具备主文体量的 `Method` 候选（允许只交 1 个最强候选，也允许诚实判断现有原语无法构成有价值的方法）**：
     - 每个候选必须写清：**一句话核心原语**（优先“替换/统一”原全通道 DCT 环节）、**借用的跨界思想**、**拟推动的质量–成本工作点与防常规任务回退清单**、**相对简单替代方案（如纯全通道 DCT、AvgPool+残差、纯空间剪枝）的具体不同预测**，以及**训练/适配分档路径**（先导验证不强迫最终方法免训，允许轻量 Grouped Projector / LoRA / 弹性训练）。

---

### Phase 3：增量完整查新、新 Skill 评分与路线级裁决（`W3-Novelty-Scout` `sol` → `W3-Judge-Redteam` `astra`）

1. **`W3-Novelty-Scout`（`gpt-6.2-sol (high)`）**：**继承 `W1` 已有台账**，仅针对 Phase 2 成形候选特有的机制组合做去黑话 `(P, M, E)` 增量检索（2023–2026-12），优先补齐最接近的完整对手及其一手 PDF 定位（明确排除“未实证网页构想”与“不同约束远亲”作为排他撞车）。
2. **`W3-Judge-Redteam`（`gpt-6.2-astra (high)`，独立干净上下文）**：复用新版 `SKILL.md` §6–§7 的判据与公式执行裁决：
   - 填齐 Top-3 完整 CPW `Δ` 对照表，执行三项硬裁决（**不因基础数学工具已有而逐零件误杀，也不因换皮堆砌而放水**）；
   - 执行 **Stage A 三项硬门槛**：Novelty (`≥L3`) + Falsifiability + **Scope Gate（剥离重叠后能否撑起顶会主文而非别人的一张消融表）**；
   - 执行 **诊断降级与全灭处置**：若某候选被完整近邻覆盖后只剩归因问题，降级入「诊断备选」并保留原场景痛点；若全部候选均被淘汰或降级，写清淘汰依据并指出是否存在**具体且仍在本路范围内的替代机制**（由主进程决定是否授权 `W2` **至多重构 1 轮**，否则直接走终止结局、跳过 `W4`）；
   - 对通过门禁的 `Method` 候选按新公式打分：**`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`**，单列 **`T`（先导探针可行性，与最终是否免训解耦）** 与 **`R`（混淆风险备注，不计入主分）**，守住 `N≥3, S≥3, P≥3` 的 Tier 1 护栏；
   - **必交「路线级裁决」**：在逐候选评分之外，明确给出本路线的综合结论——首选哪个候选、为何优于其余候选，或整体为何建议 `暂缓` / `终止`。

---

### Phase 4：先导探针可行性核查 → 撰写导读 → 独立终审（`W4` `sol` → 主进程写导读 → `A4` `astra` 终审）

1. **`W4-Probe-And-Assets`（`gpt-6.2-sol (high)`，仅在有候选存活时启动）**：
   - 针对 `W3-Judge` 选定的路线首选方案（及必要备选），核查其**能否用单卡 24 GB 分钟级最小探针干净区分于简单基线**，并给出静态资产清单：
     - 例如：**零训练通道频谱分化体检**（在 LLaVA-1.5 CLIP-ViT 与 Qwen2.5-VL ViT 上抽 100–200 张含 TextVQA/DocVQA/GQA 图像，量化各通道 2D-DCT 低频能量集中度与通道相关性矩阵）+ 最小原型区分对照（复用 `fourier-backbone-landscape/04-REPRO-PLAYBOOK.md` 已核 commit 与权重，所有命令标 `unverified`、开销标 `estimate`）；
     - 同步列出 **Tier-M（40–80 GB）轻适配方案** 与 **Tier-L（多卡）完整主表对打方案**。
   - **可行性反转回环**：若 `W4` 发现关键实现死锁、或首选方案连最小区分性对照都难以成立，须将反证交回 **`W3-Judge` 定向复议**（修正首选或调整路线结论），再进入导读撰写。
2. **主进程起草完整 `../../literature/READABLE-GUIDE.md`（`gpt-6.2-astra (high)`）**：
   - 严格控制在 **1.5–2 页可读篇幅**，用平实中文写清：① 本路线最终结论（`推进` / `暂缓` / `终止`）与拥挤度分级；② 路线首选的完整 Method（大白话讲清原理、改造 SOTA 哪一环、借了什么跨界思想、怎么绕开 $K \times D$ 物理墙；若为终止结局则写清终止依据与可复用教训）；③ 与最接近完整对手的真正差别；④ 单卡第一天跑什么先导探针能一刀验证前提；⑤ **统一 4 路横向对比卡**（最终结论、拥挤度、新颖档位、Method `V` 分与 `P` 分、单卡起步门槛、找导师要卡的说服力）。
3. **`A4-Final-Audit`（`gpt-6.2-astra (high)`，独立干净上下文，位于导读之后）**：
   - **终审 `../../literature/READABLE-GUIDE.md` 及其底层依据（`01`–`03`、`../versions/STATUS-V1.md`）**：核查路线结论是否被证据严格支撑、张量维度与算力/延迟逻辑是否自洽、新 Skill 评分公式与 Scope Gate 是否执行准确、导读有无夸大或遗漏风险；缺陷记入 `../versions/STATUS-V1.md`，由主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）

1. **结局 A · Phase 0 红灯（近 6 个月直接近邻 >8 篇）**：主进程将最接近的完整工作交 `W1` 优先深核；若确认主构想已被覆盖，自主收敛至剩余差异继续，或直接产出「终止本路」版 `../../literature/READABLE-GUIDE.md` 经 `A4` 终审后交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体且仍在本路范围内的替代机制时，主进程授权 `W2` **至多重构 1 轮**并由 `W3` 复评；若仍无存活或无替代机制，直接跳过 `W4`，由主进程写出「终止本路」版 `../../literature/READABLE-GUIDE.md` 并经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给出路线首选 → `W4` 核查最小区分性探针可行性（若推翻假设则由 `W3-Judge` 定向复议）→ 主进程起草完整 `../../literature/READABLE-GUIDE.md` → `A4` 终审全部产物与导读 → 主进程修正定稿。**终审定稿即本任务全部完成，直接交付最终路线结论，不等待用户回复。**
