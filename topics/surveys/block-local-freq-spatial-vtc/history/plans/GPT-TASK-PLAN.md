# 宽域深度调研任务书（并行方向 2 / 3）：分块与局部区域级频域–空域混合视觉压缩

> **给执行主进程（GPT Orchestrator）的定位说明**：这是一份**宽视野、深挖掘、低淘汰偏见的探索式调研任务书**，与并行方向 1（`elastic-freq-spatial-interface`）和方向 3（`freq-vs-feature-pyramid-vtc`）同时独立运行。**本轮不做过早红队一刀切**——核心目标是跳出 Fourier Compressor / Braco “对整张图做一次全局 2D-DCT”的定式，全面探索**分块 / 局部区域级频域–空域混合压缩**（先用空域审视图像中的重点/细节区与背景/全局区，再按分块/区域差异化决定哪些块走频域、哪些块走空域或保留高分辨率），并重点结合**工业零件检测与汽车/工业仪表盘读数**中“大面积冗余背景 + 极小致命细节”的视觉特性以及**用工业数据训练轻量打分器/分块路由器**的可能性。

---

## 0. 全局意图、放宽口径与硬约束

### 0.1 核心研究转向与方向聚焦
1. **核心构想（打破整图全局 DCT，引入空间分块频/空混合）**：
   - 现有空域 VTC 已有大量分块（patch / region / tile / quadtree）差异化处理，但频域 VTC（Fourier / Braco）仍停留在整图全局 DCT。
   - 本方向重点宽搜并拆解三类局部/分块频–空混合范式：
     - **范式 A · 区域异构分流（背景块走频域，重点块走空域）**：先经空域快速扫描识别“背景/平滑/重复结构区域”与“重点/细节/缺陷/读数区域”；背景块用局部 Block-DCT / 少量低频系数大幅压缩，重点块保留原生空域 patch（甚至高分辨率局部特征）；
     - **范式 B · 全图分块频域 + 区域自适应截断（Block-Adaptive Frequency Coding）**：类似 JPEG / 局部小波编码，将特征图或原图切块做局部 DCT/小波，不同块按重要性保留不同阶数的频域系数（从仅留极少低频到保留高频细节或无缝回退满空域）；
     - **范式 C · 反向或双流分工（重点区局部高频提取 / 全局与分块混合）**：探索是否存在“重点区域利用局部频域/小波纹理特征增强缺陷/边缘感知，其余区域走轻量空域”的反向先例（尤其在工业表面缺陷、纹理异常检测文献中非常常见！）。
2. **不再追求极致压缩，坚持“性能优先 + 工业场景导向”**：
   - 目标不是压到 4–25 tokens，而是聚焦**中度压缩区间**（例如保留 20%–60% 视觉 token），确保**工业零件微缺陷检测**（工厂/流水线照片、划痕/裂纹/焊点/装配异常）与**汽车/工业仪表盘读数**（指针刻度、液晶小字、指示灯）相对同配置未压缩基线尽量无损。
   - **序列长度与实测速度分开取证**：每项结果分别登记原始/保留 token 数、计数位置、同配置未压缩基线质量差值，以及速度具体测的是视觉编码、Prefill、TTFT 还是端到端；工业缺陷优先关注固定误报率下召回/AP，仪表优先关注读数绝对误差（MAE）或容差内准确率。无同协议数据时标“无法判定”，Tier 1–2 不以估算验收实测提速。
   - **特别关注“工业数据监督打分器/路由器”**：Braco 用通用图文数据（LLaVA 558k/665k）训空间残差 scorer；本方向重点调研**能否利用带缺陷框/掩码或仪表盘局部框的工业数据集来训练轻量区域打分器**（须按零件类别、工厂产线或仪表型号严格隔离训练与未见测试集），让模型把空域高保真槽位精准留给真缺陷与刻度。
3. **底座偏好开放原则（小尺寸 Qwen 优先落地，绝不卡死文献检索！）**：
   - **未来落地偏好**：中小尺寸 Qwen-VL 系列或更新的轻量千问多模态模型（如 `Qwen2-VL-2B`、`Qwen2.5-VL-3B/7B`、`Qwen3-VL-2B/4B/8B` 等）。
   - **文献检索宽容红线**：**严禁仅检索跑在 Qwen 上的论文！** 必须大幅跨出狭义 VTC，向上游检索 **JPEG / Block-DCT 压缩域 CNN & ViT、小波/四叉树多尺度视觉网络、动态分块/混合分辨率 ViT & MLLM、以及工业视觉异常检测中的频域+空域局部特征方法**；**能解释核心机制但无法直接迁移到小 Qwen 的论文，仍完整保留在全景与精读成果中**；在 Phase 3 按具体模型与版本逐项核查向中小尺寸 Qwen-VL（窗口注意力、`2×2` Merger、M-RoPE、DeepStack）的迁移映射。
   - **是否免训练暂不锁死**：平等覆盖 `training-free`、轻训练区域打分器/路由器、以及端到端分块编码适配。

### 0.2 工作层级、双库只读边界与证据纪律
1. **工作层级**：限定 **Tier 1（宽域文献与机制解剖）+ Tier 2（静态源码、接口与工业数据集核查）**。严禁下载大资产、改环境或跑 GPU 任务；未实跑命令标 `unverified`，时延/显存估测标 `estimate`。
2. **双库只读红线**：`c:\Users\ZENGZX\Desktop\MLLM` **全程严格只读**；本任务在 Phase 3 读取执行当时的 `MLLM/maintenance/source-registry.json` 与 `wiki/index.md`，按标题、作者、DOI/arXiv 和版本排重后产出《MLLM 经典论文 Ingest 候选清单》（`../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md`，上限 ≤15 篇、允许少选）。三路结束后由总协调人串行合并候选、更新 `topics/README.md`，经授权后在 `MLLM` 侧按其规则统一入库。本任务所有文件统一写入 `c:\Users\ZENGZX\Desktop\VTC Research\topics\block-local-freq-spatial-vtc\`。
3. **证据、逐篇精读与审核收口硬底线**：
   - 严格区分 `primary-paper`、`secondary-relay`、`workspace-inference`、`estimate`；严禁拿摘要当全文；字段缺失时区分 `原文未报`、`本轮未读`、`不适用`；版本去重；代码标 `core-path-verified` 须附 URL、完整 commit SHA 及文件/函数符号。
   - **每篇精读论文最小必含字段**：① 身份与版本；② 实际读过的正文与附录范围；③ 核心机制/公式/图与**本路专属字段**（块大小/截断阶数/归一化缩放、插点位置、选区信号与是否可训；工业基准另记标注类型与跨类划分）；④ 最关键结果（原始/保留 token、计数位置、同配置未压缩基线与质量差值、实测速度口径）；⑤ 消融或反例及局限；⑥ 它回答了导师的哪一问。另简要记录本路检索日期、主要渠道、检索词及未覆盖空白项。
   - **审核抽查与收口规则**：核心结论及支撑最终机会的论文 **100% 回核原页**；其余精读论文按年代与子题分层抽查 **≥35%**；发现同类系统性误读时扩大复查受影响整组，修改后由审稿人定向复核；证据缺失或持续冲突时降级结论并登记未决项，不死循环返工。

### 0.3 扩大检索规模的配额参考（上限导向，宽进严核，绝不凑数）
- **Layer 1 · 经典奠基层（2017–2023）**：JPEG / Block-DCT 压缩域深度学习（如 Gueguen 2018、Xu et al. Learning in the Frequency Domain 等）、局部小波/四叉树视觉网络（Wave-ViT / QuadTree Attention / DynamicViT / TokenLearner 等）、早期工业表面缺陷的频域–空域融合奠基作（**全文精拆 15–25 篇**）。
- **Layer 2 · 主流演进层（2024–2025）**：压缩域文档/高分 MLLM（如 DocPedia 等）、动态分块/混合分辨率/四叉树 MLLM（如 Monkey / LLaVA-UHD / AnyRes / HiRED / VisionZip 等）、局部频域/小波 ViT 与工业异常检测 VLM（如 AnomalyGPT / WinCLIP / AnomalyCLIP 等）（**全文精拆 20–35 篇**）。
- **Layer 3 · 前沿动态层（2026 顶会 + 2026-01 至 2026-12 最新 arXiv）+ 工业局部框/掩码数据切片**：最新分块空间/频域 VTC 对手（SpecFlow / Foveated / Bifocal / VisionWeave / S²Prune / Glance-ETD / WaveZip / Frequency-Aware Token Reduction / LFM / Braco 等及 2026 新近作）+ 带精细缺陷掩码/仪表局部标注的工业与仪表盘数据集（**全文精拆 15–30 篇 + 工业基准 10–15 项**）。
- **总规模参考**：浅录视野池 120–200+ 篇，一手全文精拆 **50–80 篇**（按实际高质量工作收口，不灌水）。

### 0.4 多 Agent 模型分派与强制独立审核
- **并发与单写者**：并行子代理 **≤ 3 个**；子代理不再派发下级；主进程统一写盘；严禁静默降级模型。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心职责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、Phase 0 & Phase 4 汇总 | 串行主控 | `gpt-6.2-astra (high)` | 种子摸底、去重、文件总装、开放式机会地图与双库候选单收口 |
| `W1-Block-Freq-Vision` | Phase 1（分块 DCT/JPEG 域网络、局部小波/四叉树编码与频域 ViT 宽搜） | 与另两路并行 | `gpt-6.2-sol (high)` | 横跨 2017–2026 宽搜分块频域变换、局部小波与非均匀频带压缩机制 |
| `W1-Spatial-Region-VTC` | Phase 1（空域分块/混合分辨率/区域路由 MLLM 强对手与插点分析） | 与另两路并行 | `gpt-6.2-sol (high)` | 宽搜区域级混合粒度 MLLM、四叉树/动态 patchify 与 ViT 早期 vs 末层分块路由 |
| `W1-Industrial-Localization` | Phase 1（工业缺陷掩码/框、仪表盘表盘/刻度框数据集 + 工业频域缺陷检测方法） | 与另两路并行 | `gpt-6.2-sol (high)` | 梳理带局部定位标注的工业质检与仪表盘数据集，以及工业异常检测中的频空局部先验 |
| **`A1-Audit`** | Phase 1 独立审核 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | 抽查 ≥35% 精读原 PDF、检查三大范式（A/B/C）与工业数据是否覆盖充分且无摘要充数 |
| **`W2-Block-Mechanism`** | Phase 2（块大小×截断阶数×插点×数学退化边界深度解剖） | 与 `W2-Router` 并行 | **`gpt-6.2-astra (high)`** | 严查单块 1-DC=AvgPool / 2×2满秩等价陷阱，拆解 ViT 前/中/后分块流与块边界对齐 |
| `W2-Region-Router-Design` | Phase 2（空域选重点信号 + 工业数据监督轻打分器与抗反光纹理误触发分析） | 与 `W2-Block` 并行 | `gpt-6.2-sol (high)` | 梳理空域选区信号（注意力/显著度/高频/问题引导）与工业数据训 scorer 的跨类泛化设计 |
| **`A2-Audit`** | Phase 2 独立审核 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | 核查数学退化检验、ViT 前端算力账本以及工业数据训练对照的公平性边界 |
| `W3-Qwen-And-Code` | Phase 3（中小尺寸 Qwen-VL 分块/窗口/M-RoPE 接口核查 + 开源代码与工业数据静态核查） | 与 `W3-Classic` 并行 | `gpt-6.2-sol (high)` | 核查 Qwen2.5/3-VL 窗口注意力与 `2×2` Merger 对非均匀分块的约束及核心开源仓库 commit |
| `W3-Classic-Curator` | Phase 3（对照 `MLLM/wiki/index.md` 排重，编制经典论文 Ingest 候选单） | 与 `W3-Qwen` 并行 | `gpt-6.2-sol (high)` | 筛选 8–15 篇分块频域/压缩域/小波/动态分块经典奠基作，填齐归属与查重表 |
| **`A3-Audit`** | Phase 3 独立审核 | 独立干净上下文 | `gpt-6.2-sol (high)` | 核查开源 commit/符号、数据集许可与拆分、MLLM 排重准确性 |
| **`A4-Final-Audit`** | Phase 4 跨文件终审 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | 终审全部交付件与导读，确保结论有据、边界清晰、无未测夸大 |

---

## 1. 目标交付物清单（全部落盘于 `topics/surveys/block-local-freq-spatial-vtc/`）

| 文件 | 负责阶段 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS.md` | Phase 0 更新至 Phase 4 | 种子资产清单、三路检索进度、审核纠错链与最小恢复点 |
| `../../literature/01-BLOCK-HYBRID-LANDSCAPE.md` | Phase 1 | 2017–2026 三层全景文献台账（浅录总表 + 50–80 篇一手精拆矩阵），覆盖分块 DCT/JPEG/小波网络、空间混合粒度 MLLM 对手、以及工业局部频域检测方法 |
| `../../literature/02-BLOCK-MECHANISM-AND-ROUTING.md` | Phase 2 | **核心深度专题**：三大分块混合范式（A/B/C）系统对比、块大小×截断阶数非退化区间分析、插点位置（像素/ViT早层/ViT末层）算力账本、以及“空域找重点”防金属纹理假阳性机制 |
| `../../literature/03-QWEN-BLOCK-INTERFACE-AND-INDUSTRIAL-DATA.md` | Phase 3 | 中小尺寸 Qwen-VL（2B–8B）对非均匀分块/混合粒度的接口约束与改造点、开源仓库静态核查、以及**带缺陷框/掩码与仪表局部标注的工业数据集底座**（含“工业数据训打分器”训练/跨类评测划分规范） |
| `../../designs/04-RESEARCH-OPPORTUNITIES.md` | Phase 4 | **开放式多切口研究机会地图**：按“ViT 末层非均匀分块频空混合”、“输入/ViT 早层分块分流省前端算力”、“工业数据监督轻打分器 + 跨品类泛化”分档列出候选方向、强对手与最小判别实验（`unverified`） |
| `../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md` | Phase 3–4 | 已对照 `MLLM/wiki/index.md`（S001–S055）排重的 **8–15 篇经典论文 Ingest 推荐清单** |
| `../../literature/READABLE-GUIDE.md` | Phase 4 | 2–3 页高信噪比中文导读：讲清分块频域相比全局 DCT 的真优势与退化红线、工业图上怎么避开高能背景纹理、以及哪些分块切口最值得在轻量 Qwen 上试水 |

---

## 2. 分阶段任务编排与深度探索清单

### Phase 0：只读种子资产摸底与排重基线（主进程直执）
1. 只读扫描并记录既有资产到 `../versions/STATUS.md`：
   - `c:\Users\ZENGZX\Desktop\MLLM\wiki\index.md`（现有 `S001–S055` 排重清单）；
   - `c:\Users\ZENGZX\Desktop\VTC Research\topics\fourier-channel-space-asymmetric\READABLE-GUIDE-V2.md`（已核 4×4 块 7-AC 窄支与 1→4 独立子地址教训）；
   - `c:\Users\ZENGZX\Desktop\VTC Research\topics\address-content-decoupled-vtc\READABLE-GUIDE.md`（VisionWeave / Glance-ETD / Foveated 空间分块近邻）；
   - `c:\Users\ZENGZX\Desktop\VTC Research\topics\freq-spatial-hybrid-vtc\IDEAS.md`（Bifocal / S²Prune / SpecFlow / 纹理假阳性反证）。

### Phase 1：三路宽域并行扫描（3×`sol` 并行 → `A1` `astra` 独立审核）

#### `W1-Block-Freq-Vision`（分块 DCT / JPEG 域 / 局部小波 / 频域 ViT 宽搜）
- **宽检索语簇**：
  1. `("block DCT" OR "JPEG" OR "DCT domain" OR "frequency domain") AND ("vision transformer" OR "ViT" OR "CNN" OR "VLM" OR "MLLM") AND ("patch" OR "region" OR "adaptive" OR "compression")`
  2. `("wavelet" OR "DWT" OR "Haar" OR "multi-scale frequency") AND ("token reduction" OR "token compression" OR "vision transformer" OR "MLLM" OR "high-resolution")`
  3. `("frequency-aware" OR "spectral" OR "local frequency") AND ("patch selection" OR "dynamic patch" OR "non-uniform")`
- **必挖核心问题**：
  - 在像素端、ViT 内部或 ViT 末层做**分块 DCT / 局部小波**时，文献里常用多大的块（`4×4` / `8×8` / `16×16` / 动态 tile）？保留多少系数？相比整图 DCT，分块频域在局部细节保持、高频能量聚集、以及与空间网格对齐上有哪些实证优缺点？

#### `W1-Spatial-Region-VTC`（空域分块 / 四叉树 / 混合分辨率 MLLM 对手宽搜）
- **宽检索语簇**：
  1. `("mixed resolution" OR "variable granularity" OR "quadtree" OR "foveated" OR "adaptive patch" OR "dynamic patchify") AND ("VLM" OR "MLLM" OR "vision transformer")`
  2. `("region-level" OR "tile-level" OR "patch-level") AND ("visual token compression" OR "early pruning" OR "selective encoding") AND ("high-resolution" OR "document" OR "OCR")`
- **必挖核心问题**：
  - 全面梳理“**先粗看全图 → 再按区域分配不同 token 密度**”的空域强对手（从 DynamicViT / QuadTree Attention 到 LLaVA-UHD / AnyRes / SpecFlow / Foveated / Bifocal / VisionWeave / Glance-ETD / S²Prune 等），厘清它们在**中度压缩（20%–60%）**下怎么处理块边界、位置编码（M-RoPE）与端到端速度。

#### `W1-Industrial-Localization`（工业缺陷局部标注 & 仪表盘数据集 + 工业频域检测先验）
- **宽检索语簇**：
  1. `("MVTec" OR "VisA" OR "Real-IAD" OR "MMAD" OR "industrial defect" OR "surface anomaly") AND ("segmentation" OR "bounding box" OR "localization" OR "MLLM" OR "VLM")`
  2. `("analog gauge" OR "digital meter" OR "automotive dashboard" OR "industrial instrument" OR "dial pointer") AND ("detection" OR "reading" OR "keypoint" OR "dataset" OR "VLM")`
  3. `("frequency domain" OR "DCT" OR "FFT" OR "wavelet") AND ("industrial anomaly detection" OR "surface defect detection" OR "PCB" OR "crack")`
- **必挖核心问题**：
  - 核查工业表面缺陷检测经典/前沿文献里**频域（DCT/FFT/小波）在抓周期性纹理背景 vs 局部异常缺陷上是怎么用的**（工业 CV 界其实有深厚的频域缺陷检测传统，如用频域滤除周期纹理背景突出划痕/裂纹——这极可能是本方向意想不到的高价值灵感源！）；
  - 整理适合训练/评估“局部重点区域打分器”的公开工业与仪表盘数据集（记录分辨率、类别数、标注类型：像素掩码/框/关键点/数值真值、公开下载与许可状态）。

### Phase 2：核心机理、数学非退化边界与区域路由器深度解剖（`W2-Block` ‖ `W2-Router` → `A2` 审核）
> **核心归因拆分原则**：必须将**“① 选对了区域”**与**“② 在所选区域上用局部频域编码确实优于空域压缩”**严格拆开验证——设计对照时，先**固定同一批选区与同一 token 预算**对比局部 DCT、空间池化与可学习空间投影；再**固定区域编码器**对比不同选区策略，防止把选区收益误归因为频域算子收益。

1. **块粒度 × 截断阶数 × 插点三维解剖**（写入 `../../literature/02-BLOCK-MECHANISM-AND-ROUTING.md`）：
   - 明确划出精确的数学退化红线：**正交归一化下，$n\times n$ 块的唯一 DC 系数等于块均值的 $n$ 倍（与块均值线性等价、差常数缩放 $n$）；保留全部 $n^2$ 个系数是可逆正交换基（不减少 token 数，经逆变换才还原原块）**——逐篇核对归一化与输出坐标，标出真正有非平凡表示差异的块尺寸与中间截断区间；
   - 分别算清**像素/ViT 早层分块分流** vs **ViT 末层分块压缩**的计算账本（在 1K–2K 工业高清图下，ViT 编码与 LLM Prefill 各自占多少耗时）；
   - 分析分块频域与分块空域混排时的**块边界不连续性**与**异构坐标衔接**（并与方向 1 的接口结论保持可互参接口）。
2. **“先用空域看重点”的路由信号与工业数据监督设计**：
   - 比较免训空域信号（ViT 浅/深层 CLS 注意力、局部方差/熵、图文跨模态相关性） vs **用工业缺陷/仪表框数据轻量训练的 scorer（类 Braco 空间打分器升级版）**；
   - 重点分析工业场景特有的干扰源（金属高光反光、规则拉丝纹理、传送带网纹、表盘玻璃反光），总结哪些信号容易被高能干扰骗走，哪些机制能抑制假阳性；
   - 制定工业数据训练打分器的**严格防泄密泛化协议**（按零件类别 / 工厂产线 / 仪表型号划分 train vs unseen test）。

### Phase 3：中小尺寸 Qwen-VL 分块接口核查 + 静态资产 + MLLM 经典候选单（`W3-Qwen` ‖ `W3-Classic` → `A3` 审核）
1. **`W3-Qwen-And-Code`**：
   - 静态核查中小尺寸 Qwen-VL（`Qwen2.5-VL-3B/7B`、`Qwen3-VL-2B/4B/8B` 等）的 patchify、窗口注意力（Window Attention）分块几何、`2×2` Merger 与 M-RoPE 如何支持（或制约）非均匀分块的频/空混合输入；
   - 静态核查关键开源仓库（JPEG/DCT ViT、Wave-ViT、DocPedia、Bifocal、Foveated、SpecFlow、VisionWeave、工业 IAD-MLLM 代表仓库等）的 commit、核心实现路径与工业数据集获取入口。
2. **`W3-Classic-Curator`**：
   - 读取执行当时的 `MLLM/maintenance/source-registry.json` 与 `wiki/index.md`，按标题、作者、DOI/arXiv 和版本排重，筛选 **≤15 篇（允许少选）最值得纳入 `MLLM` 知识库的经典奠基论文**（如 JPEG/DCT 域深度视觉、Wave-ViT、DynamicViT / TokenLearner、DocPedia、QuadTree / 混合分辨率奠基作等），输出 `../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md`。

### Phase 4：开放式研究机会地图与中文导读（主进程总装 → `A4` 终审）
- 产出 `../../designs/04-RESEARCH-OPPORTUNITIES.md` 与 `../../literature/READABLE-GUIDE.md`：
  - 不强行砍成单一方案，也**不被预设分类框死**——依据 Phase 1–3 真实证据，自由新增、合并、调整或仅保留真正有依据的机会（包括如实报告“某子方向证据不足”）。每条机会附核心对手、上述“选区 vs 编码器”解耦对照方案及最小单卡判别实验草案（`unverified`）。
  - 经 `A4-Final-Audit` 终审后更新 `../versions/STATUS.md` 完成交付。
