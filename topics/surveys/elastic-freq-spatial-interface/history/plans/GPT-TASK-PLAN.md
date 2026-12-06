# 宽域深度调研任务书（并行方向 1 / 3）：中度压缩下的频域–空域弹性配比与异构 Token 接口数据结构

> **给执行主进程（GPT Orchestrator）的定位说明**：这是一份**宽视野、深挖掘、低淘汰偏见的探索式调研任务书**，与并行方向 2（`block-local-freq-spatial-vtc`）和方向 3（`freq-vs-feature-pyramid-vtc`）同时独立运行。**本轮不做过早红队一刀切**——核心目标是把“**固定中等预算下的频域 vs 空域弹性分配**”以及最关键的底层机制“**单个 MLLM 权重如何以清晰的数据结构弹性吞吐变比例的频域与空域异构 Token**”彻底挖透，产出全景设计空间图谱、接口数据结构蓝图、中小尺寸 Qwen-VL 适配分析、工业场景任务分化数据切片，以及 `MLLM` 知识库经典论文入库候选清单。

---

## 0. 全局意图、放宽口径与硬约束

### 0.1 核心研究转向（相对前几轮任务书的重大更新）
1. **不再追求 Braco 式极致压缩，坚持“性能优先 + 实用提速”**：
   - 不以 4–25 tokens（23×–144×）的极限压缩为唯一目标；重点考察**中度/实用压缩区间**（例如保留 20%–60% 视觉 token），优先保证细粒度感知与精密读数相对同配置未压缩基线**尽量无损（或按任务设定容差）**。
   - **序列长度与实测速度分开取证**：每项结果分别登记原始/保留 token 数、计数位置、同配置未压缩基线质量差值，以及速度具体测的是视觉编码、Prefill、TTFT 还是端到端；工业缺陷优先关注固定误报率下召回/AP，仪表优先关注读数绝对误差（MAE）或容差内准确率。原论文无同协议数据时诚实标“无法判定”，Tier 1–2 不以静态估算验收实测提速。
2. **下游场景与数据偏好（工业质检 + 仪表盘读数）**：
   - 优先关注**工业零件视觉检测**（工厂/流水线零件照片、表面微裂纹/划痕/焊点/装配缺陷）与**汽车仪表盘 / 工业仪表盘读数**（指针刻度、液晶小字、指示灯状态）。
   - 同时考察**在轻量路由/打分/适配模块中引入工业数据集训练**的潜力（须按零件类别、工厂产线或仪表型号严格隔离训练与未见测试集），并保持通用 VQA / OCR / 定位基准作为跨领域泛化参照。
3. **底座偏好开放原则（小尺寸 Qwen 优先落地，绝不卡死文献检索！）**：
   - **未来实验/落地偏好**：偏向**中小尺寸 Qwen-VL 系列或更新的轻量千问多模态模型**（如 `Qwen2-VL-2B`、`Qwen2.5-VL-3B/7B`、`Qwen3-VL-2B/4B/8B` 等，暂不做 32B/72B 大规模 Scaling）。
   - **文献检索宽容红线**：**严禁因偏好新小千问而只查跑在 Qwen3-VL 上的新论文！** 无论原论文基于 CLIP、BLIP、Flamingo、LLaVA-1.5/NeXT、InternVL、Cambrian、DeepSeek-VL、Qwen 还是纯 ViT/Transformer，凡对“弹性视觉预算 / 异构视觉 token 数据结构 / 动态频空配比”有启发价值者，**一律平等纳入调研；能解释核心机制但无法直接迁移到小 Qwen 的论文，仍完整保留在全景与精读成果中**；仅在 Phase 3 按具体模型与版本逐项核查向中小尺寸 Qwen-VL（Merger、位置编码、窗口注意力、DeepStack）的迁移映射。
4. **两条路线严格平等对待（核心需求）**：
   - **Track 1A · 异构形态直喂 MLLM**：频域支保持频域系数形态（带正负号、全局支撑、无单点 $(h,w)$ 坐标），空域支保持局部 patch/池化形态，两者以**变比例**（如固定总预算 $K=64$ 时，图 A 用 `32频+32空`，图 B 用 `16频+48空`）直接拼接/交错送入**同一个 LLM**。重点深挖其**数据结构、边界分隔符/类型标识、投影器、混合位置编码（频率 PE × 1D-RoPE / 2D M-RoPE）与单权重多配比训练协议**。
   - **Track 1B · 压缩器内先同构对齐再弹性配比**：频域支先经小网格 iDCT 或统一特征映射回到空间粗网格/同构表示，再与空域细粒 token 组合并随图像/任务弹性分配比例。重点深挖**粗细同构混排接口、任务/问题条件（Query-aware）与图像条件（Image-aware）配比路由、以及相对最佳静态配比的真实增益空间**。
   - **是否免训练暂不锁死**：同时覆盖 `training-free`、仅训轻量接口/路由器、LoRA 轻适配与全参多预算联合训练，清晰分档记录成本即可。

### 0.2 工作层级、双库只读边界与证据纪律（遵循 `VTC Research/AGENTS.md`）
1. **工作层级**：限定 **Tier 1（宽域文献与机制解剖）+ Tier 2（静态源码、接口与工业数据集元数据核查）**。严禁安装依赖、下载权重/大数据集或执行训练/推理命令；未实跑命令统一标 `unverified`，显存/时延估测标 `estimate`。
2. **双库只读红线（防三路并行写冲突）**：
   - `c:\Users\ZENGZX\Desktop\MLLM` **全程严格只读**（可读取索引、主题页与精读笔记做排重和复用，严禁任何写操作）。
   - 本任务须在 Phase 3 读取执行当时的 `c:\Users\ZENGZX\Desktop\MLLM\maintenance\source-registry.json` 与 `wiki/index.md`，按标题、作者、DOI/arXiv 和版本排重后，产出标准化《MLLM 经典论文 Ingest 候选清单》（`../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md`，上限 ≤15 篇、允许少选）。三路全部结束后，由总协调人（用户或指定单写主进程）串行合并三路候选并更新 `topics/README.md`，经授权后在 `MLLM` 侧按 `MLLM/AGENTS.md` 规则统一入库。
   - 本任务所有产出统一写入：`c:\Users\ZENGZX\Desktop\VTC Research\topics\elastic-freq-spatial-interface\`。
3. **证据、逐篇精读与审核收口硬底线**：
   - 严格区分 `primary-paper`（核读原 PDF 页码/章节/公式/表号）、`secondary-relay`、`workspace-inference`、`estimate`。**摘要与搜索片段仅用于初筛浅录，绝不能冒充精读证据**；字段缺失时显式区分 `原文未报`、`本轮未读`、`不适用`。
   - **每篇精读论文最小必含字段**：① 身份与版本（发表状态、arXiv/正式版去重）；② 实际读过的正文与附录范围；③ 核心机制/公式/图与**本路专属字段**（输入张量布局、类型标识/分隔符、位置编码、接口训练方式；工业基准另记标注类型与划分）；④ 最关键结果（原始/保留 token、计数位置、同配置未压缩基线与质量差值、实测速度口径）；⑤ 消融或反例及局限；⑥ 它回答了导师的哪一问。另简要记录本路检索日期、主要渠道、检索词及未覆盖空白项。
   - **审核抽查与收口规则**：核心结论及支撑最终机会的论文 **100% 回核原页**；其余精读论文按年代与子题分层抽查 **≥35%**；若发现同类系统性误读，扩大复查受影响整组，修改后由审稿人定向复核；遇到原文不可得、证据持续冲突或缺乏同协议实测时，直接降级结论并登记未决项，不死循环返工。
   - 正交标注每项资产的 `Literature` / `Code` / `Resources` / `Execution`（本轮恒为 `not-run`）；代码标 `core-path-verified` 必须给出仓库 URL、完整 commit SHA 与具体文件/符号定位。

### 0.3 扩大检索规模的配额参考（上限导向，宽进严核，绝不凑数）
- **三层时间与跨学科全景网**：
  - **Layer 1 · 经典奠基层（2017–2023）**：异构多模态序列数据结构、特殊分隔 token / segment embedding、位置编码解耦（RoPE / 2D-PE / Fourier Features）、弹性网络/嵌套表征与早期视觉接口奠基作（浅录不限，**全文精拆 15–25 篇**）。
  - **Layer 2 · 主流演进层（2024–2025）**：弹性视觉 tokenization（Matryoshka / MQT / FlexiViT / ElasticTok / TiTok 等）、多视觉编码器/多视角/异构特征拼接接口（DeepSeek-VL / Cambrian-1 / Eagle / AnyRes / LLaVA-UHD / TokenPacker / HTC-VLM 等）、双支路与动态配额 VTC（VisionZip / PruMerge / SparseVLM / METEOR 等）（**全文精拆 20–35 篇**）。
  - **Layer 3 · 前沿动态层（2026 顶会 + 2026-01 至 2026-12 最新 arXiv）+ 工业任务分化切片**：最新频域/混合 VTC、动态预算/双支路路由（Braco / CondenseVLM / PromPrune / Foveated / Bifocal / AgilePruner / PruneSID / E-AdaPrune / Sparsity Forcing 等及 2026 新近作）、以及工业零件检测 & 仪表盘 MLLM 任务与数据集（**全文精拆 15–30 篇 + 工业基准 8–15 项**）。
- **总规模参考**：浅录视野池 120–200+ 篇，一手全文精拆 **50–80 篇**（若某子方向真实高质量一手工作不足此数则按实收口，严禁灌水凑数）。

### 0.4 多 Agent 模型分派与强制独立审核
- **并发与单写者**：同一时刻并行子代理 **≤ 3 个**；子代理不可再派发下级代理；所有最终 Markdown 文件由**主进程 Orchestrator** 统一合并写盘。
- **防静默降级**：若运行环境不支持按名指定模型，须在 `../versions/STATUS.md` 如实记录实际模型。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心职责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、Phase 0 & Phase 4 汇总 | 串行主控 | `gpt-6.2-astra (high)` | 种子摸底、排重、文件总装、开放式机会地图与双库候选单收口 |
| `W1-Hetero-Interface` | Phase 1（Track 1A：异构视觉流数据结构、分隔符/Type Emb/混合 PE/弹性单权重训练） | 与另两路并行 | `gpt-6.2-sol (high)` | 横跨 2017–2026 宽搜异构 token 接口、弹性 tokenization 与频率/空间共存机制 |
| `W1-Elastic-Routing` | Phase 1（Track 1B & 配比路由：固定总预算动态分配、任务/问题条件路由与中度压缩前沿） | 与另两路并行 | `gpt-6.2-sol (high)` | 宽搜动态预算/双支路配比、同构粗细混排与中度压缩（20%–60%）质量–速度曲线 |
| `W1-Industrial-TaskSlice` | Phase 1（工业检测 & 仪表盘任务配比需求、多任务工业 VLM 基准与轻训练数据摸底） | 与另两路并行 | `gpt-6.2-sol (high)` | 梳理工业零件质检与汽车/工业仪表盘数据集，重点区分“全局判断 vs 局部精密读数”任务 |
| **`A1-Audit`** | Phase 1 独立审核 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | 抽查 ≥35% 精读论文原 PDF 页码、严查摘要冒充全文与 Track 1A/1B 覆盖均衡性 |
| **`W2-Interface-Architect`** | Phase 2（异构数据结构蓝图 + 1A vs 1B 深度机理对比） | 单路深度推理 | **`gpt-6.2-astra (high)`** | 系统解剖 4 类异构数据结构、M-RoPE 兼容性、单权重多配比训练机制与静态配比上界问题 |
| `W2-Routing-Analyzer` | Phase 2（任务级动态配比策略 + 工业数据训路由器利弊分析） | 与 `W2-Interface` 并行 | `gpt-6.2-sol (high)` | 梳理 Query-aware vs Image-aware 路由信号、路由开销账本与工业域适配防过拟合协议 |
| **`A2-Audit`** | Phase 2 独立审核 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | 核查机理推导有无数学/代码脑补，检查是否错误宣称免训可行或忽略动态路由增益上界 |
| `W3-Qwen-Code-Assets` | Phase 3（中小尺寸 Qwen-VL 接口核查 + 开源弹性接口/路由代码与工业数据集静态核查） | 与 `W3-Classic` 并行 | `gpt-6.2-sol (high)` | 静态核查 Qwen2.5-VL-3B/7B、Qwen3-VL-2B/4B/8B 视觉入口与核心开源仓库 commit/符号 |
| `W3-Classic-Curator` | Phase 3（对照 `MLLM/wiki/index.md` 排重，编制经典论文 Ingest 候选单） | 与 `W3-Qwen` 并行 | `gpt-6.2-sol (high)` | 筛选 8–15 篇高引用/核心概念奠基作，填齐 arXiv/正式 PDF URL、建议 MLLM 归属与查重结果 |
| **`A3-Audit`** | Phase 3 独立审核 | 独立干净上下文 | `gpt-6.2-sol (high)` | 抽验源码 commit/文件路径、数据集许可与拆分边界、以及 MLLM 现有 S001–S055 排重准确性 |
| **`A4-Final-Audit`** | Phase 4 跨文件终审 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | 终审全部报告与导读，确保证据边界诚实、不夸大未实测结论、并保持开放探索视角 |

---

## 1. 目标交付物清单（全部落盘于 `topics/surveys/elastic-freq-spatial-interface/`）

| 文件 | 负责阶段 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS.md` | Phase 0 更新至 Phase 4 | 种子资产清单、三路检索进度、各阶段审核问题与纠错链、最小恢复点 |
| `../../literature/01-ELASTIC-INTERFACE-LANDSCAPE.md` | Phase 1 | 2017–2026 三层全景文献台账（浅录总表 + 50–80 篇一手精拆矩阵），清晰分列 **Track 1A（异构直喂）**、**Track 1B（同构对齐动态配比）** 与 **中度压缩性能区间** |
| `../../literature/02-DATA-STRUCTURES-AND-ROUTING-ANALYSIS.md` | Phase 2 | **核心深度专题**：完整回答“LLM 如何弹性接收变比例频域+空域 token”的 4 类数据结构对比、频率 PE × 1D/2D M-RoPE 共存剖析、单权重多配比训练范式、以及任务级配比增益上界分析 |
| `../../literature/03-QWEN-ADAPTATION-AND-INDUSTRIAL-DATA.md` | Phase 3 | 中小尺寸 Qwen-VL（2B–8B）接口迁移图解、核心开源代码/权重 commit 核查表、以及**工业零件检测 & 仪表盘读数（全局 vs 局部任务分化）数据集底座**与域适配训练防漏协议 |
| `../../designs/04-RESEARCH-OPPORTUNITIES.md` | Phase 4 | **开放式多切口研究机会地图**（不做武断淘汰）：按“Track 1A 异构接口原生突破 / Track 1B 同构高效弹性路由 / 工业多任务轻量域适配”分层给出可检验构想、核心假设与最小判别实验草案（命令标 `unverified`） |
| `../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md` | Phase 3–4 | 已对照 `MLLM/wiki/index.md`（S001–S055）排重的**8–15 篇经典论文 Ingest 推荐清单**（含引用/奠基地位、PDF URL、建议归属目录与主题页），待用户汇总三路后统一授权入库 |
| `../../literature/READABLE-GUIDE.md` | Phase 4 | 2–3 页高信噪比中文导读：用大白话讲透“异构 token 数据结构怎么建、1A vs 1B 各自强在哪、工业场景下弹性配比值不值得做、以及推荐怎么选切口” |

---

## 2. 分阶段任务编排与深度探索清单

### Phase 0：只读种子资产摸底与排重基线（主进程直执）
1. 只读扫描并摘要已有资产，写入 `../versions/STATUS.md` 的 `SEED-INVENTORY`（禁止重复造轮子，但允许以新视角复核）：
   - `c:\Users\ZENGZX\Desktop\MLLM\wiki\index.md`（记录已入库的 `S001–S055`，供 Phase 3 排重）；
   - `c:\Users\ZENGZX\Desktop\MLLM\wiki\papers\efficiency\context-compression\Braco.md`、`MQT-LLaVA.md`、`Matryoshka-Multimodal-Models.md`、`HTC-VLM.md`、`QueCC.md`、`PPE.md`；
   - `c:\Users\ZENGZX\Desktop\VTC Research\topics\freq-spatial-hybrid-vtc\IDEAS.md`（I3 及 CondenseVLM / PromPrune / Foveated / Bifocal 既有核查）；
   - `c:\Users\ZENGZX\Desktop\VTC Research\topics\fourier-any-budget-native-res\01-V2-DELTA-LANDSCAPE-V2.md`（弹性预算前作）；
   - `c:\Users\ZENGZX\Desktop\VTC Research\topics\fourier-backbone-landscape\04-REPRO-PLAYBOOK.md`（已核 Qwen2/2.5/3-VL 接口与资产）。

### Phase 1：三路宽域并行扫描（3×`sol` 并行 → `A1` `astra` 独立审核）

#### `W1-Hetero-Interface`（专攻 Track 1A：异构视觉流数据结构与单权重弹性接口）
- **宽检索语簇（不限 VTC、不限 Qwen）**：
  1. `("special token" OR "modality token" OR "type embedding" OR "separator token" OR "dual projector") AND ("vision-language" OR "multimodal LLM" OR "MLLM") AND ("heterogeneous" OR "multi-encoder" OR "global and local" OR "frequency" OR "hybrid visual tokens")`
  2. `("elastic" OR "Matryoshka" OR "any-length" OR "variable token budget" OR "dynamic token") AND ("visual tokenization" OR "MLLM" OR "VLM") AND ("single checkpoint" OR "prefix" OR "nested")`
  3. `("position encoding" OR "RoPE" OR "M-RoPE" OR "2D-RoPE" OR "Fourier features" OR "coordinate embedding") AND ("hybrid" OR "compressed visual tokens" OR "frequency tokens" OR "multi-view")`
- **必挖核心问题**：
  - 除 Braco（固定顺序拼接 + Polar PE + 逐档重训）外，现有 MLLM 在拼接**异构视觉 token**（如多编码器 CLIP+ConvNeXt/DINOv2、全局缩略图+局部高分裁块、连续特征+离散语义 token、频域+空域）时，具体用了哪些**数据结构**（分隔符 `<sep>`/`<global>`/`<local>`、Segment/Type Embedding、独立 Projector、混合 RoPE/跳过 RoPE、特殊 Attention Mask）？
  - 单模型如何学会兼容**变长度/变比例前缀**（如 MQT-LLaVA、Matryoshka M³、FlexiViT、ElasticTok、Sparsity Forcing 等的训练采样策略与位置编码处理）？

#### `W1-Elastic-Routing`（专攻 Track 1B 与同预算动态配比、中度压缩性能前沿）
- **宽检索语簇**：
  1. `("fixed budget" OR "same token budget" OR "budget allocation" OR "ratio allocation") AND ("global" AND "local" OR "coarse" AND "fine" OR "frequency" AND "spatial") AND ("VLM" OR "MLLM" OR "visual token")`
  2. `("task-adaptive" OR "query-aware" OR "question-guided" OR "input-adaptive") AND ("token compression" OR "token allocation" OR "visual token routing") AND ("OCR" OR "fine-grained" OR "high-resolution")`
  3. `("medium compression" OR "lossless" OR "near-lossless" OR "accuracy-efficiency frontier") AND ("visual token compression" OR "VLM acceleration")`
- **必挖核心问题**：
  - 在**中度压缩区间（保留 20%–60% token）**，各类压缩方法（剪枝、合并、池化、重采样、频域、混合）在细粒度 OCR/定位/计数上的真实表现曲线如何？哪些方法在 50% 保留率下做到几乎无损甚至微涨？
  - 固定总预算 $K$ 下，把 $K$ 拆成 `全局/频域 + 局部/空域` 的动态路由器有哪些机制（边际收益、谱熵、注意力分布、轻量 Gating/Router、RL/Gumbel-Softmax、文本引导预测器）？它们的路由开销（ms）和相对最佳静态配比的真实涨幅是多少？

#### `W1-Industrial-TaskSlice`（专攻工业零件质检 & 汽车/工业仪表盘的任务与数据底座）
- **宽检索语簇**：
  1. `("industrial anomaly detection" OR "industrial defect" OR "visual inspection" OR "manufacturing") AND ("MLLM" OR "VLM" OR "multimodal" OR "benchmark" OR "dataset")`
  2. `("gauge reading" OR "meter reading" OR "dashboard" OR "instrument panel" OR "analog gauge" OR "dial reading") AND ("VLM" OR "MLLM" OR "dataset" OR "benchmark" OR "OCR")`
  3. `("token compression" OR "high-resolution" OR "efficient VLM") AND ("industrial" OR "defect detection" OR "anomaly" OR "inspection")`
- **必挖核心问题**：
  - 系统整理公开可核的**工业零件检测 / 工业异常检测 MLLM 数据集与基准**（如 MMAD、Anomaly-OV / Industrial-VLM 基准、MVTec AD / VisA / Real-IAD 的图文 QA 扩展等——全部须一手核查原文/主页，严禁靠印象编造），以及**汽车/工业指针与数字仪表盘读数数据集**。
  - 按“**全局粗判任务**（如零件类别、整体装配完整性、表盘有无损坏）” vs “**极细局部任务**（如亚毫米划痕定位、焊点缺陷分类、指针精确读数、微小指示灯/数码管读取）”分类建表，评估该领域是否存在天然的**跨任务频/空弹性配比需求**。

### Phase 2：核心数据结构与动态路由深度解剖（`W2-Interface-Architect` ‖ `W2-Routing-Analyzer` → `A2` 审核）
> **核心分治原则**：必须将**“① 同一个模型能不能读懂变比例异构输入”**与**“② 按图/按题动态分配配比到底值不值得”**严格拆开验证，不可混为一谈。

1. **关口 ① · 彻底解答“异构 Token 怎么弹性喂给 LLM”**（写入 `../../literature/02-DATA-STRUCTURES-AND-ROUTING-ANALYSIS.md`）：
   - 强制画出**同一个模型权重在 `32频+32空` 与 `16频+48空`（总预算 $K=64$）两种配置下的实际输入流**，逐项标明投影层、类型标识、位置编码（1D-RoPE 与 Qwen 3D M-RoPE 逐轴定义）、序列分界，以及**分隔符/类型 token 是否占用总预算 $K$**；
   - 对 4 类接口数据结构（A 显式分隔符+Type Emb+双 Projector / B 频率 PE + M-RoPE 自携带坐标系 / C 压缩器内 iDCT 同构化回空间域 / D 混合交叉吸收）逐一给出张量形状、Attention 可见性及单权重多配比训练的梯度流与失败模式；
   - **平等对照 Track 1A 与 Track 1B**：列清楚两者在冻结复用 vs 轻微调、中度压缩精度、工业微缺陷定位精度与实现复杂度上的真实取舍，不做武断站队。
2. **关口 ② · 剖析“固定预算下动态配比”的增益上界与路由器设计**：
   - 接入严格五臂对照评估协议（继承自 `freq-spatial-hybrid-vtc` I3 协议）：**开发集锁定的最佳静态配比**、**同图多问共用一档的事后最优（Image Oracle）**、**逐题事后最优（Query Oracle）**、**可部署路由器**，以及**保持相同边际配比分布的打乱对照**——确保能区分“真的选对了配比”还是“仅靠随机/事后挑答案涨分”；
   - 对比 `Image-only`（跨问可复用 KV） vs `Query-aware`（看图+看问题定配比）的收益与额外耗时，并制定**用工业数据训练轻量配比路由器**的跨零件品类/跨产线隔离协议。

### Phase 3：中小尺寸 Qwen-VL 适配核查 + 静态资产 + MLLM 经典候选单（`W3-Qwen` ‖ `W3-Classic` → `A3` 审核）
1. **`W3-Qwen-Code-Assets`**：
   - 静态核查中小尺寸 Qwen-VL 家族（`Qwen2-VL-2B`、`Qwen2.5-VL-3B/7B`、`Qwen3-VL-2B/4B/8B` 及最新轻量发布，按实际可核官方源码/模型卡为准）的视觉编码器输出、`2×2` Patch Merger、image token 占位符展开、M-RoPE 位置计算以及 Qwen3 DeepStack 多层接口；
   - 核查本方向最关键的 **8–15 个开源代码仓库**（如 Braco、Fourier、MQT、Matryoshka、CondenseVLM、PromPrune、Foveated、Bifocal 及新检出开源代表）和 **关键工业数据集** 的源码路径、许可、规模与单卡（24GB / 40–80GB）可运行性估算。
2. **`W3-Classic-Curator`**：
   - 读取执行当时的 `MLLM/maintenance/source-registry.json` 与 `wiki/index.md`，按标题、作者、DOI/arXiv 和版本排重后，筛选 **≤15 篇（允许少选）最值得纳入 `MLLM` 知识库的经典奠基论文**（例如多模态异构视觉接口、弹性视觉 tokenization、频率/位置编码奠基作等），逐篇填写：论文标题、年份/会议、引用参考与查询日、核心概念贡献、官方/arXiv PDF 链接、建议在 `MLLM` 中的归属目录（遵循 `MLLM/workflows/taxonomy.yaml` 现用词表或注明需扩充方向）与整合主题页。

### Phase 4：开放式研究机会地图与中文导读（主进程总装 → `A4` 终审）
- 产出 `../../designs/04-RESEARCH-OPPORTUNITIES.md` 与 `../../literature/READABLE-GUIDE.md`：
  - 不强行砍成唯一一条窄路，也**不被预设分类框死**——依据 Phase 1–3 真实证据，自由新增、合并、调整或仅保留真正有依据的机会（包括如实报告“某子方向证据尚不足”）。每条机会附核心假设、最强对照对手、以及面向中小尺寸 Qwen-VL 与工业场景的最小单卡判别探针草案（`unverified`）。
  - 经 `A4-Final-Audit` 终审后更新 `../versions/STATUS.md` 完成交付。
