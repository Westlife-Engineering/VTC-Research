# 长程调研与复现准备任务书：Fourier-Backbone VTC 全景、Extra Idea 血统图谱与开源基线作战图

> **给执行主进程（GPT Orchestrator）的定位说明**：这是一份**独立于重型 7 阶段 `vtc-literature-review-and-ideas` 漏斗**的专题长程任务书。**本任务不做过早红队淘汰，也不硬逼选题收窄成极细诊断缝隙**；核心目标是吃透 **Fourier / 频域变换作为视觉 Token 压缩（VTC）骨架**的 2024–2026 顶会全貌、摸清每篇论文相对“纯粹 Fourier”加了什么 Extra Idea 及这些 Idea 从哪些非 Fourier 论文借鉴而来、拆清高频 Baseline 为什么总被打败，并给出面向 **LLaVA 主战（Qwen2.5/3-VL 次列）**的开源复现梯队。

---

## 0. 全局硬约束与工作边界（所有主/子代理必须遵守）

1. **工作层级与只读红线**：
   - 本任务限定在 **Tier 1（文献与方法解剖）+ Tier 2（静态代码/权重/评测核查）**。
   - **严禁**安装依赖、下载模型权重/数据集、执行训练/推理命令或向外部提交；所有未实跑命令统一标 `unverified`，显存/耗时估计标 `estimate` 并说明依据。
   - 兄弟仓库 `c:\Users\ZENGZX\Desktop\MLLM` **严格只读**（可参考检索与核对已有资产，严禁任何写入、移动、删除或 Git 操作）。
   - 本任务所有产出统一写入：`c:\Users\ZENGZX\Desktop\VTC Research\topics\fourier-backbone-landscape\`。
2. **证据与溯源纪律（遵循 `VTC Research/AGENTS.md` §4–§6）**：
   - 正交记录每项资产的状态：`Literature`（`unread`/`screened`/`partial`/`read`）、`Code`（`unchecked`/`docs-browsed`/`core-path-verified`）、`Resources`（`unchecked`/`requirements-listed`/`blocked`）、`Execution`（本轮恒为 `not-run`）。
   - 所有关键主张与数据标注来源类型：`primary-paper`（一手 PDF 原页/表/图/公式）、`secondary-relay`（综述/其他论文转述）、`workspace-inference`（分析推断）、`estimate`（估算）。**摘要与搜索片段仅用于初筛，严禁充当全文方法/实验证据**。
   - 论文版本必须合并去重（同一工作的 arXiv `v1/v2/v3` 与顶会正式版计为 1 个身份，登记精确版本与发表状态：*已录用/已发表* vs *预印本* vs *在审*）。
   - 代码核查严禁注水：只看 README 最多标 `docs-browsed`；标 `core-path-verified` 必须给出完整仓库 URL、固定 commit SHA 及核心实现文件路径与函数/类符号名。
3. **核心锚点定义：什么是“纯粹的 Fourier（Vanilla Fourier Reference, `V0`）”？**
   - 本任务仅从**方法结构**（暂不绑定微调/LoRA 协议）定义 `V0`：
     > **`V0` = 对整张图像的全部视觉通道执行 2D 正交频域变换（如 2D-DCT / FFT）→ 固定低频截断 → 逆变换（iDCT / iFFT）还原粗网格**（以 *Fourier Compressor*, ECCV 2026 的算子路径为典型参照）。
   - 凡是比 `V0` 多出任何结构、选频、分组或外部机制的设计，均视为 **Extra Idea**，强制拆成两类：
     - **$\Delta_{\text{Fourier-internal}}$（频域内部增强）**：例如分块/分窗变换、选择性通道变换、非固定低频矩形的自适应/方向性选频、保留原始频率系数而不做 iDCT、基坐标位置编码、小波/Haar/可学习正交基、正交幅值归一化、3D 时空变换等。
     - **$\Delta_{\text{Cross-paradigm}}$（跨范式交叉机制）**：例如结合空间残差池化（如 *Braco*）、注意力显著度剪枝、Token Merging、DPP 多样性选择、Learnable Resampler / Cross-Attention、动态预算路由器、LLM 层内渐进剪枝等。
4. **范围与底座偏好**：
   - **论文池（核心圈 + 近邻圈双收、分表记录）**：
     - **核心圈（Transform-as-Backbone）**：真正以 Fourier / DCT / DFT / FFT / Wavelet / DWT / Haar / 正交变换作为视觉压缩主干或输出表示的 VTC 论文。
     - **近邻圈（Spectral-as-Signal）**：主干仍为空间 Patch Pruning / Merging / KV 压缩，但利用 FFT / DCT / 小波频带 / 特征谱（SVD/谱熵）作为重要性打分或预算分配信号的 VTC 论文。
     - **时间与会议范围**：主账本覆盖 **2024–2026 六大顶会（NeurIPS / ICLR / ICML / CVPR / ICCV / ECCV）**；近 6 个月高相关 arXiv 预印本单列 **“防撞车预警区”**（不与顶会正式录用混账，但同样参与方法与血统分析）。
     - **排除项**：纯 ViT 图像分类压缩且完全未涉及 VLM / MLLM 多模态接口的工作，仅在确为直接算法源头时作为“上游祖先”引用，不混入 VTC 主表。
   - **底座与硬件偏好**：
     - 复现主战场聚焦 **LLaVA-1.5 / LLaVA-NeXT**（Baseline 最齐全，利于快速对照）；同时把 **Qwen2-VL / Qwen2.5-VL / Qwen3-VL**（原生动态分辨率 + `2×2` Merger + M-RoPE / DeepStack）作为未来工程方向重点建档——**凡涉及微调的论文，必须按 LLaVA 与 Qwen 分底座拆开记录各自的完整微调方式（绝不混写）**。
     - 当前目标硬件**未知**，线 3 必须按三档算力包络分列复现路径：**Tier-S（单卡 24 GB） / Tier-M（单卡 40–80 GB） / Tier-L（多卡）**。
5. **论文数量护栏与筛选口径（上限而非配额，绝不凑数）**：
   - **核心圈（Transform-as-Backbone，2024–2026 六大顶会）**：上限 **100 篇**。若总数 ≤ 100 篇则全量精拆；若超过 100 篇，按 **Citations 从高到低筛选**（须注明引用查询来源与日期；对 2026 刚发表尚无高引用的顶会新文，在筛选时按发表年份分层保护或显式标注，避免因发表晚被绝对引用数误裁）。
   - **近邻圈（Spectral-as-Signal，2024–2026 六大顶会）**：所有命中顶会论文先做 1 行 `screened` 简录保视野，**精选精拆上限 ≤ 15 篇**（优先选机制独特、LLaVA/Qwen 实验完整或有开源代码者，同类换皮合并说明）。
   - **近 6 个月 arXiv 防撞车预警区**：上限 **10–15 篇**（仅收直接以频域/变换为主干或高威胁混合机制的新预印本）。
   - **Phase 2 高频 Baseline 尸检**：**Top 10–15**（按在核心圈 + 近邻圈主表中的真实出现频次排序，另可补 2–3 个血统榜高命中但未进主表前十的源头基线）。
   - **Phase 3 开源复现详核**：**核心圈全部有开源者 + Phase 2 选出的 Top 10–12 优先复现 Baseline**。
6. **子代理模型分配与多 Agent 协作约束**：
   - **并发与单写者**：同一时刻并行活跃子代理不超过 **3 个**；子代理不得自行再派发下级子代理。每个最终交付 Markdown 仅由**主进程（Orchestrator）**统一合并写盘，子代理仅返回结构化结果或写各自临时草稿段。
   - **强制过关审核**：每个实质阶段（Phase 1 / 2 / 3 / 4）结束前，必须由**独立干净上下文的审核子代理**执行抽检，发现的缺陷须形成纠错链（`原判断 → 一手反证定位 → 修正结论 → 复核状态`）写入 `../decisions.md`。
   - **模型分配总表**（仅 Phase 1 / Phase 2 审核及高推理判断工作使用 `gpt-6.2-astra`，其余工作与 Phase 3 / Phase 4 审核均用 `gpt-6.2-sol`）：

| 角色 / 代理名 | 所属阶段 | 指定模型与推理档 |
| --- | --- | --- |
| **主进程 Orchestrator** | Phase 0 & 全程统筹 / Phase 4 总装 | `gpt-6.2-sol (high)` |
| `W1-Core-Transform` ‖ `W1-Neighbor-Spectral` | Phase 1a（扫描 + 12 维 + 分底座微调建表） | `gpt-6.2-sol (high)` |
| `W1-Genealogy-Tracer` | Phase 1b（Extra Idea 血统 + Top-3 邻居命中率） | `gpt-6.2-astra (high)` |
| **`A1-Audit`** | Phase 1 独立审核 | **`gpt-6.2-astra (high)`** |
| `W2-Task-Budget-Matrix` | Phase 2（任务 × 预算热力图） | `gpt-6.2-sol (high)` |
| `W2-Baseline-Autopsy` | Phase 2（高频基线 4 类死因尸检） | `gpt-6.2-astra (high)` |
| **`A2-Audit`** | Phase 2 独立审核 | **`gpt-6.2-astra (high)`** |
| `W3-Fourier-Repos` ‖ `W3-Baseline-Repos-And-Eval` | Phase 3（开源代码/权重/复现梯队） | `gpt-6.2-sol (high)` |
| **`A3-Audit`** | Phase 3 独立审核 | **`gpt-6.2-sol (high)`** |
| **`A4-Final-Audit`** | Phase 4 跨文件一致性终审 | **`gpt-6.2-sol (high)`** |

   - **防静默降级**：若实际运行环境不支持按名指定具体子代理模型，须在 `../decisions.md` 如实写明实际运行的模型，严禁静默降级或假称按表完成异构审核。

---

## 1. 目标交付物清单（全部落盘于 `topics/projects/fourier-backbone-landscape/`）

| 文件 | 负责阶段 | 核心内容 |
| --- | --- | --- |
| `../decisions.md` | Phase 0 建档，全程更新 | 阶段进度、已有只读种子资产清单、各阶段审核问题台账与纠错链、最小恢复点 |
| `../../literature/landscape.md` | Phase 1 | 核心圈（≤100，超限时按 Citations 筛选）+ 近邻圈（全量浅录 + 精拆 ≤15）+ arXiv 预警（≤10–15）的 **12 维 Fourier-VTC 解剖矩阵**、**LLaVA vs Qwen 分底座微调明细表**、一手证据台账及每篇相对 `V0` 的 $\Delta$ 拆解 |
| `../../literature/method-genealogy.md` | Phase 1b | 逐篇 Extra Idea 动机与 **Top-3 邻近（优先非 Fourier）论文溯源表**、**非 Fourier 邻居命中率总榜**、高频借鉴机制聚类与“尚未嫁接到 Fourier 的强机制”清单 |
| `../../literature/tasks-and-baselines.md` | Phase 2 | **任务 × 预算强弱热力图**（强项/回避区/掉分重灾区）、Top 10–15 高频被比 Baseline 的 **4 类死因尸检表**、以及与“Extra Idea 命中率榜”的交叉分析 |
| `../../designs/reproduction-playbook.md` | Phase 3 | 核心/近邻 Fourier 论文与 Top 高频 Baseline 的**开源代码/权重/commit 核查表**、已知实现坑、LLaVA 统一评测对齐方案、按未知硬件分档（24G / 40–80G / 多卡）的优先复现路线 |
| `../../reports/research-synthesis.md` | Phase 4 | 面向研究者决策的精炼总报告（设计空间空档、最高频借鉴源头、基线输赢真相、拿到卡后第 1 天与第 1 周的最小复现闭环） |

---

## 2. 分阶段任务编排、Subagent 分派与专属审核机制

### Phase 0：只读资产种子摸底与建档（主进程直执，不派子代理）

- **主进程动作**：
  1. 只读扫描以下本地既有记录，提取已收录的频域/变换/混合 VTC 论文与代码核查结论，建立 `SEED-INVENTORY` 写入 `../decisions.md`，防止后续子代理重复踩坑或遗漏已知代码差异：
     - `c:\Users\ZENGZX\Desktop\MLLM\maintenance\research\visual-token-compression-research\cards\05-transform-coding\` 及 `06-hybrid\`
     - `c:\Users\ZENGZX\Desktop\MLLM\maintenance\research\2026-11-14-fourier-questions\assets.md`（已锁定 *Fourier Compressor* 与 *Braco* 的 commit、权重、默认配置坑）
     - `c:\Users\ZENGZX\Desktop\VTC Research\classic-vtc\INDEX.md`
     - `c:\Users\ZENGZX\Desktop\VTC Research\topics\freq-spatial-hybrid-vtc\LITERATURE.md`（已有 *Fourier Compressor*, *Braco*, *WaveZip*, *CLSE*, *ST-Pruner*, *SVD-Prune*, *Frequency-Aware Token Reduction* 等一手台账，可作为起点并需按本任务新维度补核）
  2. 锁定 Phase 1 两个并行检索代理的互斥/互补范围与检索词表。

---

### Phase 1：2024–2026 顶会 Fourier-VTC 全景扫描、12 维解剖与 Extra Idea 血统追踪

> 本阶段分 **1a（双路并行扫描与 12 维解剖）→ 1b（Extra Idea 血统与 Top-3 邻居溯源）→ A1（独立审核）**。

#### 子代理 `W1-Core-Transform`（Phase 1a，`gpt-6.2-sol (high)`，与 `W1-Neighbor-Spectral` 并行）
- **职责范围**：覆盖 **核心圈（Transform-as-Backbone）**——2024–2026 六大顶会（NeurIPS/ICLR/ICML/CVPR/ICCV/ECCV，**上限 100 篇；超过则按 Citations 筛选并注明查询日及年份保护**）+ 近 6 个月高相关 arXiv 预警（≤10–15 篇）中，所有以 Fourier / DCT / DFT / FFT / Wavelet / DWT / Haar / 正交基变换作为压缩主干或输出表示的 VTC 论文（含单图、高分切片、多页文档、视频）。
- **检索防漏要求**：**不得仅搜标题含 "Fourier"**，必须组合检索 `("visual token" OR "vision token" OR "multimodal" OR "VLM" OR "MLLM") AND (DCT OR Fourier OR FFT OR DFT OR wavelet OR DWT OR Haar OR "frequency domain" OR "transform coding" OR "orthogonal basis" OR "token parameterization" OR "spectral compression")`，并交叉排查六大顶会录用列表与已读核心论文的 Cited-by / Related Work；同步记录每篇的当前 Citations 计数及检索日期。
- **必交输出（逐篇基于一手 PDF 正文/附录填齐，不得靠摘要脑补）**：
  1. 身份卡片：标题、会议+年份（区分正式录用 vs 预印本）、精确版本号、Citations（及查询日）、合并去重的旧标题/arXiv ID、PDF 页码定位、阅读状态。
  2. **12 维 Fourier-VTC 解剖表**（严格覆盖以下全部 12 项）：
     - **(1) 变换空间粒度**：全图 2D vs 分块/分窗（Block/Window）vs 1D 序列 / 3D 时空？如何处理非方形/动态分辨率？
     - **(2) ViT 通道策略**：全通道统一变换 vs 选择性通道/分组变换 vs 跨通道联合分解？
     - **(3) 混合交叉方法**：是否结合 Pruning / Merging / Sparse Pooling / Resampler / Router 等？**核对正文公式与代码（若开源）是否真解耦**（如是否真对低频重建误差求残差）。
     - **(4) Token Budget 分配与甜点区**：固定 $K$ vs 动态 $K$ vs 频域/空间动态配比？论文主打极低预算（1–36）、中低（37–144）还是温和压缩（>144 或保留率%）？
     - **(5) Compressor 位置与分底座微调范式（重点区分 LLaVA vs Qwen）**：
       - 插入位置：ViT 内 / Pre-projector / Post-projector / Merger 后 / LLM 层内 / KV Cache；
       - **分底座逐列登记**：明确标出该论文是在 **LLaVA（1.5 / NeXT / OneVision）**、**Qwen（Qwen2-VL / Qwen2.5-VL / Qwen3-VL）** 还是其他底座上实验/微调；**同一篇论文若同时做了 LLaVA 和 Qwen，必须分开两行或分栏写清各自如何微调**（例如免训 / 仅训 Compressor / 仅训 Projector 或 Merger / LoRA 含 rank 与作用层 / 全参微调 LLM / 是否解冻 ViT、训练阶段数，以及**是否逐预算单训一个 checkpoint 还是单权重多预算**）。
     - **(6) 训练成本与参数量（按底座分列）**：压缩器可学参数量（`#params`）、LLaVA 与 Qwen 各自的训练数据规模、epochs、实测 GPU·h 与卡型（未报标 `NR`）。
     - **(7) 收益阶段与净开销**：优化 Prefill 还是 Prefill+Decode（KV Cache）？压缩器自身耗时（ms）与端到端实测延迟口径？
     - **(8) 跨问/多轮复用性**：是否 Query-independent？同一图像的压缩特征能否跨多轮不同问题复用？
     - **(9) 输出形态与位置编码**：吐频域系数还是小网格 iDCT 空间图？如何处理 1D-RoPE / Basis PE / 2D M-RoPE / DeepStack？
     - **(10) 选频规则**：固定左上角低频矩形/Zigzag，还是能量/梯度/方向性/任务自适应选频？
     - **(11) 变换基与数值校准**：DCT-II / DFT / Haar / DWT / 可学习正交基？是否显式处理小格逆变换幅值缩放（如 $\sqrt{L/K}$）？
     - **(12) 模态与底座边界**：完整列出实测底座（LLaVA / Qwen / InternVL 等）与模态（单图/多图/文档/视频）。
  3. **相对 `V0` 的 Extra Idea 拆解**：逐条列出该论文所有的 $\Delta_{\text{Fourier-internal}}$ 与 $\Delta_{\text{Cross-paradigm}}$，说明作者宣称的动机。

#### 子代理 `W1-Neighbor-Spectral`（Phase 1a，`gpt-6.2-sol (high)`，与 `W1-Core-Transform` 并行）
- **职责范围**：覆盖 **近邻圈（Spectral-as-Signal）**——2024–2026 六大顶会 + 近期 arXiv 预警中，用 FFT/DCT/小波/特征矩阵谱（SVD、谱熵、频带能量差）来指导空间 Token 剪枝、合并、预算分配或 KV 压缩的 VTC 论文（例如 *CLSE*、*ST-Pruner*、*SVD-Prune*、*PromPrune*、*TACT-KV* 等以及新检出的所有同类）。**所有命中顶会论文均做 1 行 `screened` 浅表登记；精选 ≤ 15 篇代表作做完整 12 维精拆**（含 LLaVA vs Qwen 分底座微调记录）。
- **必交输出**：浅表全名录 + ≤ 15 篇精选代表作的 12 维解剖表（在维度 1/9/10/11 明确标出“频域仅作打分/路由信号，输出仍为空间 patch/KV”）+ 相对 `V0` 的核心差异与 Extra Idea 拆解。

#### 子代理 `W1-Genealogy-Tracer`（Phase 1b，`gpt-6.2-astra (high)`，接收 1a 合并后的论文池）
- **职责范围**：专攻**Extra Idea 血统溯源与非 Fourier 邻居命中率统计**。
- **执行方法**：
  1. 对 Phase 1a 每一篇**非纯粹 `V0`** 的论文，逐一拆出其每个核心 Extra Idea（无论属于 $\Delta_{\text{Fourier-internal}}$ 还是 $\Delta_{\text{Cross-paradigm}}$）。
  2. 回查该论文的 **Introduction / Related Work / Method / References**，并辅以主题检索，为**每个 Extra Idea 锁定 Top-3 最邻近的（优先非 Fourier / 跨范式）祖先或近邻论文**（例如 *Braco* 的空间残差稀疏池化分支，追溯其与 *TokenLearner*、*VisionZip*、*VisionTrim*、*PruMerge* 等的显式引用与机制近邻关系）。
  3. **严格分级标注血统证据（严禁强行攀亲）**：
     - `cited-direct`：原论文在 Method/Related Work 中明确引用并说明借鉴/对照关系（附精确 PDF 页码与章节）；
     - `cited-background`：仅在背景/References 出现，未显式声明该模块源于此；
     - `uncited-mechanistic-neighbor`：原文未引用，但机制功能高度对应（标 `workspace-inference`，并**必须核验发表时间线：邻居论文须早于或同期于目标论文，严禁时间倒置**）。
  4. **全局汇总产出**：
     - **非 Fourier 邻居论文命中率总榜**（按被命中的总次数、其中 `cited-direct` 次数、覆盖的 Fourier 论文清单排序）；
     - **被反复嫁接的机制簇**（例如“显著度+上下文双分支”、“稀疏可学池化”、“谱熵/边际收益动态配额”等）；
     - **低命中 / 零命中强非 Fourier 机制清单**（列出经典高影响非 Fourier VTC 机制中尚未被合理嫁接到 Fourier 骨架的候选项，如条件多样性 DPP、RoPE 维段保位 PPE、渐进式解码期按需恢复等，并标注初步结合摩擦点）。

#### Phase 1 专属审核子代理 `A1-Audit`（`gpt-6.2-astra (high)`，独立干净上下文）
- **审核清单（逐条输出通过/缺陷/返工指令，写入 `../decisions.md`）**：
  1. **召回、上限与引用筛选审核**：独立做 2–3 组补充检索（尤其查无 "Fourier" 字样标题、ICCV 2025 / ECCV 2026 / NeurIPS 2026 录用目录），检查有无重大遗漏；核查核心圈 ≤ 100 篇（超限时按 Citations 筛选且未误裁 2026 新顶会）、近邻圈精选 ≤ 15 篇、arXiv 预警 ≤ 10–15 篇的执行口径；剔除纯 ViT 分类非 VLM 论文，核验 arXiv 与顶会正式版合并去重。
  2. **核心圈 vs 近邻圈分类及 `V0` 差分审核**：抽核每篇核心圈论文的公式/结构，确认没有把“仅用频谱打分”误列为核心变换主干；核查 `Δ` 拆解是否忠实于实际实现（防止把论文修辞误当真实现，如 *Braco* 残差公式 vs 源码实装）。
  3. **12 维表与 LLaVA/Qwen 分底座微调抽查（反脑补防线）**：对 **100% 核心圈论文（若 >30 篇则全核关键核心 + 抽核 ≥50%）+ ≥40% 近邻圈精选论文**，回核原 PDF 页码与表号，重点严抓 5 类高频幻觉：① 把摘要当全文；② 把 `parameter-free` 混写为 `training-free`；③ 把仅测 Prefill 混写为 Prefill+Decode；④ 漏记“是否逐预算单训权重”；⑤ **把同一论文在 LLaVA 和 Qwen 上的不同微调配方混为一谈**（例如 *Fourier Compressor* 在 LLaVA 用 LoRA 而在 Qwen2.5-VL 开放 ViT+Merger+LLM）。
  4. **Extra Idea 血统防乱攀亲审核**：逐条核查 Top-3 邻居中的 `cited-direct` 是否真在原文被引用且页码可查；检查所有邻居是否存在**时间线倒置**（把晚发表论文当成早发表论文的灵感源头）；复算命中率总榜的分子、分母与去重计数（防止同一篇 Fourier 论文的不同版本重复给某个邻居加分）。

---

### Phase 2：任务强弱谱 × 高频 Baseline 胜负尸检（依赖 Phase 1 过审版图）

> 本阶段并行派发 `W2-Task-Budget-Matrix` 与 `W2-Baseline-Autopsy`，完成后交 `A2-Audit` 独立审核。

#### 子代理 `W2-Task-Budget-Matrix`（`gpt-6.2-sol (high)`，与 `W2-Baseline-Autopsy` 并行）
- **职责范围**：构建 **Fourier-VTC 任务 × 预算强弱热力图**。
- **执行方法**：
  1. 从 Phase 1 过审的每篇核心圈与近邻圈论文中，提取全部主实验表与关键消融表中的评测任务，统一归入 **5 大任务桶**：
     - `T1` 通用感知与语义 VQA（GQA / VQAv2 / POPE / MMBench / SEED / SQA / MME）
     - `T2` 密集文字、文档与图表（TextVQA / DocVQA / ChartQA / InfoVQA / OCRBench）
     - `T3` 空间定位、计数与细粒度几何（RefCOCO/+ / g / TallyQA / CountBench / CV-Bench / Blink）
     - `T4` 复杂推理与长链 CoT（MathVista / MMMU / MMStar）
     - `T5` 多图 / 长视频时空理解（Video-MME / MVBench / LongVideoBench / MileBench）
  2. 按 **底座（LLaVA-1.5 / LLaVA-NeXT / Qwen2.5-VL / Qwen3-VL / 其他）× 预算档（极低 1–36 / 中低 37–144 / 温和 >144 或保留率%）** 记录相对 Dense 原模型的保留率与绝对分，**显式标出掉分重灾区与“论文主表完全未测的回避区”**。

#### 子代理 `W2-Baseline-Autopsy`（`gpt-6.2-astra (high)`，与 `W2-Task-Budget-Matrix` 并行）
- **职责范围**：统计所有 Fourier-VTC 论文主表中最高频被对比的 **Top 10–15 Baseline**，拆解它们“为什么总是轻易被打败”。
- **执行方法**：
  1. 统计每个 Baseline 在核心圈/近邻圈主表中出现的频次、主要出现底座（LLaVA vs Qwen）、以及被 Fourier 方法击败 vs 反杀的胜负统计（按任务桶分列）。
  2. 对每个高频 Baseline 的每一类典型对比场景，强制按 **4 类死因** 做尸检归因（允许多因并存，须给主因与一手页/表证据）：
     - **死因 A · 协议不对称**：训练状态不对齐（已微调/全参重训 Fourier vs Training-free Baseline）、预算口径不对齐（入口 $K$ vs 层均 $K$ / 早层见过全图）、或不同底座/分辨率/提示词混比。
     - **死因 B · 预算区间错配**：如离散 Pruning 在 4–36 极低槽位下丢失全局覆盖；或反过来 Fourier 低通在 OCR/定位高细节需求下被原位 Pruning 反杀。
     - **死因 C · 能力确实被 Fourier + Extra Idea 吸收**：给出明确的结构/数学对应（例如 AvgPool 作为粗糙盒式低通被 DCT 截断上位替代；重型 Resampler 被正交基+轻量稀疏池化替代；Pruning 的显著度选槽被 Hybrid 分支吸收）。
     - **死因 D · 任务挑食（评测偏置）**：主表集中在低频友好的语义题（POPE/GQA/MMBench），掩盖了在细粒度任务上的弱势。
  3. **交叉对照 Phase 1b 的 Extra Idea 命中率榜**：明确识别两类关键 Baseline——
     - **“既是高频炮灰、又是高频灵感源头”的 Baseline**（说明它的好思想已被 Fourier+Hybrid 吸走，原方法本身才显得易输）；
     - **“高频出现但机制尚未被 Fourier 吸收，且在特定任务/公平协议下仍能打赢或逼平 Fourier”的硬骨头 Baseline**（这类是后续复现时最值得重点对打的强对手）。

#### Phase 2 专属审核子代理 `A2-Audit`（`gpt-6.2-astra (high)`，独立干净上下文）
- **审核清单**：
  1. **VTC 隐蔽协议陷阱审计（逐条核对 `VTC Research/AGENTS.md` §7）**：检查是否漏标“已训 vs 免训”不对称、是否把 LLM 中层剪枝（如 *FastV* 前 2 层全图）与 Pre-projector 物理入口 $K$ 当成同计算量对比、是否把不同底座分数直接横比排序。
  2. **反樱桃采摘与数据回查**：随机抽查 ≥35% 的表格行（及所有“Fourier 大胜”和“Baseline 反杀”的极端行），回读原 PDF 核对表号、数字、Dense 分母；检查是否遗漏了同表里 OCR/TextVQA/DocVQA/RefCOCO 的掉分项。
  3. **归因与二手引用核查**：检查凡标为“死因 C（被吸收）”的论断是否有具体算子/公式依据而非空口断言；检查某篇 Fourier 论文表格里的 Baseline 分数是否是直接抄自他文的 `secondary-relay` 行（若是，必须标明来源未同机重跑）。

---

### Phase 3：开源代码、权重与算力分档复现作战图（可与 Phase 2 尾段交错启动，以 Phase 1+2 过审名单为准）

> 本阶段并行派发 `W3-Fourier-Repos` 与 `W3-Baseline-Repos-And-Eval`，完成后交 `A3-Audit` 独立审核。

#### 子代理 `W3-Fourier-Repos`（`gpt-6.2-sol (high)`，与 `W3-Baseline-Repos-And-Eval` 并行）
- **职责范围**：核查 Phase 1 **核心圈全部有开源者** + 关键近邻圈代表作的开源实现与权重资产（优先复用并核新 `MLLM/.../assets.md` 已记录的 *Fourier Compressor* 和 *Braco*）。
- **逐项必查 8 字段**：
  1. 官方 GitHub URL + **最新/固定完整 commit SHA** + License；
  2. 核心代码核查状态（`docs-browsed` vs `core-path-verified`——标后者须列出压缩器核心文件路径与类/函数名）；
  3. **已发布压缩权重（Checkpoint）核查**：HuggingFace/ModelScope/Release 真实链接、revision SHA、具体覆盖哪些预算档与底座（分别标注 **LLaVA 权重** 与 **Qwen 权重** 是否公开，如 Fourier-LLaVA-144 是否还有 36/64/Qwen 权重？Braco 是否后续补发了权重？）；
  4. **推理脚本 vs 训练脚本完整度**：是否自带一键推理、是否开源 **LLaVA 与 Qwen 各自的微调/训练脚本与超参配置**（LoRA / Projector / 全参）、是否自带评测脚本；
  5. **底座覆盖与接口差异**：LLaVA-1.5 / LLaVA-NeXT（主查）与 Qwen2-VL / Qwen2.5-VL / Qwen3-VL（重点核查动态分辨率、Merger 位置、M-RoPE/DeepStack 接入代码）；
  6. **依赖与环境冲突点**：PyTorch / Transformers / FlashAttention / DeepSpeed / entmax 版本要求；
  7. **已知实现坑**（例如 monkey-patch 修改类方法导致同进程污染对照组、默认 demo 加载 vanilla 权重、论文参数与代码默认参数不一致等）；
  8. **算力分档估测（`estimate`）**：推理与训练分别落入 `Tier-S (24G)` / `Tier-M (40-80G)` / `Tier-L (多卡)` 的哪一档，说明估算依据。

#### 子代理 `W3-Baseline-Repos-And-Eval`（`gpt-6.2-sol (high)`，与 `W3-Fourier-Repos` 并行）
- **职责范围**：核查 Phase 2 锁定的 **Top 10–12 优先复现 Baseline**（尤其是硬骨头 Baseline 与高命中灵感源头 Baseline）的开源复现栈，并设计**统一公平评测入口方案**。
- **必交输出**：
  1. Top 高频 Baseline 的开源资产表（同上 8 字段，重点突出 **LLaVA-1.5 / LLaVA-NeXT 免训立跑梯队**，如 *FastV*, *VisionZip*, *DivPrune*, *CDPruner*, *VisPruner*, *LLaVA-PruMerge*, *RESTORE*, *ApET* 等，以及需训基线如 *Matryoshka*, *MQT-LLaVA*, *LLaVA-Mini*, *QueCC*）。
  2. **统一评测框架对齐方案（Static Prep，命令标 `unverified`）**：
     - 对比 `lmms-eval` vs 上游 `LLaVA` 原生评测脚本对 POPE / GQA / TextVQA / DocVQA / OCRBench / RefCOCO 的覆盖与一致性风险（如 positional `zip` 错位、prompt 模板差异、是否注入外部 OCR 提示）；
     - 给出**三档硬件就绪路线（硬件未知时的弹性菜单）**：
       - **Priority 1（单卡 24G 推理立跑闭环）**：现成已训 Fourier checkpoint + 免训经典基线在同一批小切片上先跑通对比与错误剖析；
       - **Priority 2（单卡 40–80G 轻适配/小规模评测）**：全量 Benchmark 评测 + 冻结底座/仅训 Projector 或 LoRA 的受控对照；
       - **Priority 3（多卡完整复现）**：复现如 *Braco* 等两阶段训练基线。

#### Phase 3 专属审核子代理 `A3-Audit`（`gpt-6.2-sol (high)`，独立干净上下文）
- **审核清单**：
  1. **代码与权重真实性核验（反空壳防线）**：抽核所有标为“可优先复现”的仓库，确认真实存在核心算法代码文件（而非空壳 `Coming Soon` repo），确认权重链接确实包含 `.safetensors`/`.bin` 分片（而非仅模型卡空页），并校验 `core-path-verified` 路径与 commit SHA 真实可达。
  2. **复现陷阱与公平性审查**：检查是否漏掉了 monkey-patch 跨臂污染、默认预算不匹配、论文配置与默认 YAML 冲突、不同 repo 评测脚本 prompt/scorer 不一致等致命坑。
  3. **Tier 2 红线与硬件弹性检查**：确认无任何越权下载/执行/修改 `MLLM`；确认所有命令均标 `unverified`、所有显存/耗时均标 `estimate`；确认三档硬件菜单（24G / 40–80G / 多卡）真正可落地，而不是默认绑死 8×A100。

---

### Phase 4：全局总装与最终一致性终审

- **主进程总装 `../../reports/research-synthesis.md`**（`gpt-6.2-sol (high)`）：
  1. 精炼一页纸总览：核心圈 vs 近邻圈 2024–2026 演进脉络、12 维设计空间中**已拥挤区 vs 真实空档区**；
  2. **LLaVA vs Qwen 分底座微调范式对照小结**：总结哪些 Fourier-VTC 方法跑在 LLaVA、哪些已落地 Qwen2/2.5/3-VL，以及两者在微调模块（Projector/Merger/LoRA/全参/ViT 解冻）、数据成本与接口难点上的核心差异；
  3. **Extra-Idea 血统洞察**：最高频的非 Fourier 灵感源头榜 + 尚未被合理嫁接到 Fourier 骨架的强机制（附结合摩擦点）；
  4. **Baseline 输赢真相**：哪些 Baseline 是真被吸收/过时，哪些是靠协议占便宜打赢的、实际在 OCR/定位/公平条件下依然棘手；
  5. **拿到卡后的最小行动清单**：基于 LLaVA-1.5（附 Qwen 工程迁移路线）的 Priority 1 复现组合与建议最先观察的 2–3 类任务切片。
- **最终审核子代理 `A4-Final-Audit`（`gpt-6.2-sol (high)`，独立干净上下文）**：
  - 跨文件一致性检查：核对 `01`–`04` 与 `../../reports/research-synthesis.md` 的论文数量、去重身份、命中率统计、仓库状态、证据标签是否前后完全一致；
  - 闭环复核 `../decisions.md` 中所有 `A1 / A2 / A3` 登记的缺陷：确认每项缺陷均有**实改后复核证据**（`verified`）或显式保留为 `open-disagreement` / `blocked`，严禁“只改了字没核源”或抹平纠错链。

---

## 3. 长程执行运行纪律（给 GPT 主进程的检查点建议）

1. **按阶段落盘更新 `../decisions.md`**：每完成一个 Phase（且通过对应 `A1/A2/A3` 审核）后，立即更新 `../decisions.md` 顶部恢复块（已完成阶段、论文计数、未决审核项、下一阶段输入文件路径），确保长程任务即使中断也可无损续跑。
2. **禁止把“本轮没搜到”写成“领域空白”**：所有覆盖边界必须标明检索日期、渠道、会议范围与检索词。
3. **不越权进入选题淘汰或实验执行**：本任务止于 `../../reports/research-synthesis.md` 与 `A4-Final-Audit` 终审通过；随后暂停汇报，由用户根据全景地图、血统榜与复现菜单自主拍板先复现哪几篇、再切入哪个 Fourier 创新方向。
