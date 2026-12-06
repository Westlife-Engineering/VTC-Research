# 宽域深度调研与消融解剖任务书（并行方向 4 / 4）：超越 Haar 的小波与多尺度几何变换视觉压缩

> **给执行主进程（GPT Orchestrator）的定位说明**：本方向是 2026-12-02 导师讨论后独立增设的第 4 条并行研究路线，核心回应导师的关键洞察——**“DCT 并非细节保留的最优主流，小波对局部细节的保留天然强于 DCT；但 Braco 等仅浅试了最基础的 Haar，大量以数学家命名的高阶/方向性/双正交/可学习小波在 10–20 年前曾是主流，近几年虽少见于 AI 顶会，却可能散落在信号处理专业期刊、工业检测期刊、OpenReview 在审/被拒稿、权威工程博客与专业论坛的真实踩坑记录中。”**
>
> **一步到位高标准（吸取前几轮教训）**：本任务书**一次性合并“广度宽搜 + 核心方法完整消融与附录深拆”**，严禁把核心方法论文压缩成 1 行超短表格敷衍；同时**正式放宽检索渠道至四级权威证据源**（顶会/专业顶刊 → arXiv 与 OpenReview 被拒/在审讨论 → 一线机构博客与主流小波开源库文档 → 高信噪比专业技术论坛），严格分层标定证据等级，绝不混淆社区线索与同行评审结论。

---

## 0. 全局意图、四级权威渠道与硬约束

### 0.1 核心研究聚焦与放宽口径
1. **核心目标：从“只会 Haar”走向“全家族小波与多尺度几何变换工程选型”**：
   - 系统拉通并评估整个小波与多尺度几何分析谱系，重点超越基础 `Haar (db1)`，覆盖以下 6 大子族：
     1. **正交紧支撑小波**：`Haar (db1)`、`Daubechies (db2/db4/db6…)`、`Symlets (sym)`、`Coiflets (coif)`；
     2. **双正交对称小波（JPEG 2000 核心）**：`CDF 5/3`、`CDF 9/7` 等（唯一能同时满足**紧支撑 + 对称线性相位**、避免边缘与指针位置漂移的经典族）；
     3. **近似平移不变与多方向小波**：**双树复小波（`DTCWT`，Kingsbury，6 方向 + 近似平移不变）**、`Stationary / Undecimated Wavelet (SWT)`、`Steerable Pyramid`；
     4. **各向异性多方向几何小波（专抓任意角度细线/曲线）**：`Contourlet`（Do & Vetterli）、`Curvelet`（Candès & Donoho）、`Shearlet`（Labate/Kutyniok）、`Bandelet / Ridgelet`；
     5. **可学习与自适应小波（天然可微、可接入神经网络与工业数据）**：**提升小波（`Lifting Scheme`，Sweldens 1996）**、可学习小波滤波器组、自适应小波包（Wavelet Packet）；
     6. **多尺度小波散射与混合表示**：`Scattering Transform`（Mallat）、小波–空间混合 / 小波金字塔压缩。
2. **场景、预算与底座口径（与方向 1–3 完全对齐）**：
   - **性能优先 + 中度压缩**：不追求 Braco 式 4–25 槽极端压缩，聚焦**保留 20%–60% 视觉 token**（序列长度与实测视觉编码/Prefill/TTFT/端到端耗时严格分账；无同协议数据标“无法判定”，Tier 1–2 不以估算验收实测提速）。
   - **工业场景偏好**：**工业零件微缺陷检测**（任意角度细裂纹/划痕/焊点，看固定误报率下召回/AP）与**汽车/工业仪表盘读数**（任意倾角细指针、密集刻度、小字，看绝对误差 MAE 与容差内准确率）；凡涉及工业数据训练（如训练可学习 Lifting 小波或子带路由器），须按**零件类别、工厂产线或仪表型号严格隔离训练与未见测试集**。
   - **底座偏好开放**：落地偏好**中小尺寸 Qwen-VL 系列或更新轻量千问模型**（`Qwen2.5-VL-3B/7B`、`Qwen3-VL-2B/4B/8B` 等），但**文献检索完全不限底座、不限是否免训练**；能解释小波机理但无法直迁小 Qwen 的经典/跨领域工作完整保留在全景与精读中。
3. **两道必须正面检验的硬科学筛子（防陷入“冷门数学基自嗨”）**：
   - **筛子 1 · 特征图尺寸 vs 滤波器支撑长度**：高阶/几何小波（如 `db6`、`CDF 9/7`、`Curvelet`、`Shearlet`）原本用于 512×512 以上高清像素图，硬塞进 ViT 末层 `16×16`/`24×24` 特征网格极易因边界振铃掉点（须系统查证其在**像素输入端 / ViT 浅层高分大网格 / ViT 末层小网格**三处插点的真实胜负）；
   - **筛子 2 · 小波先验 vs 可学习空间卷积/DCT 的不可替代性**：必须通过完整消融表和被拒稿/工程踩坑记录，回答“在匹配参数量、训练暴露和实测延迟下，哪类小波性质（线性相位定位、平移不变、多方向细线捕获、精确可逆、少样本抗过拟合）是普通空间卷积或 DCT 很难替代的？哪些则是纯学术包装？”。

### 0.2 扩大检索渠道与严格四级证据分层（本方向特色规则）
为解决“近几年小波在 AI 顶会少见，但正规专业期刊、OpenReview 被拒稿、技术博客与专业论坛中仍有大量真实探索与失败经验”的问题，本任务正式开放以下 4 级渠道，**每条引用必须显式标注证据等级，严禁把低级社区线索伪装成同行评审结论**：

| 证据等级 | 许可检索渠道（须有权威性，严禁采集营销水文/AI 农场文） | 证据用途与标注口径 |
| --- | --- | --- |
| **`E1 · 正规同行评审论文`** | ① 经典与近期 **信号/图像处理及工业权威期刊**：`IEEE TIP`、`IEEE TSP`、`IEEE SPL`、`IEEE TCSVT`、`IEEE TII`、`IEEE TIM`、`ACHA`、`Pattern Recognition`、`Signal Processing`、`Neural Networks`、`IJCV`；<br>② **AI 顶会与专业会议/Workshop**：`CVPR/ICCV/ECCV/NeurIPS/ICLR/ICML`、`ICASSP`、`ICIP`、`DCC`（数据压缩会议）、`WACV`、`BMVC`、`ACCV`、`ICPR`、`CLIC / NTIRE` Workshop。 | 标 `primary-paper`，核读原 PDF 页码、公式、主表、消融表与附录。 |
| **`E2 · 预印本与 OpenReview 公开评审/被拒稿`** | `arXiv` 预印本；**`OpenReview` 上 ICLR/NeurIPS/ICML 的在审、撤稿（Withdrawn）及被拒（Rejected）小波视觉/VLM 论文及其公开审稿意见与 Rebuttal**。 | 标 `primary-paper (preprint / openreview-rejected)`；**特别珍视审稿人指出的小波失败原因、反例与对比缺失**，单列“为什么小波在顶会发不出来 / 踩了哪些坑”专题！ |
| **`E3 · 权威技术博客与开源核心库文档`** | ① 一线研究/工程机构博客：Hugging Face Blog、PyTorch Blog、NVIDIA Technical Blog、Google/Meta/Apple ML Blog、JPEG 2000 / JPEG AI 官方白皮书；<br>② **权威小波/压缩开源库文档与实测笔记**：`PyWavelets (pywt)`、`pytorch_wavelets`（Fergal Cotter DTCWT/DWT）、`Kymatio`（Mallat Scattering）、`CompressAI`、`DiffWavelet / Wavelet-ViT` 等官仓；<br>③ 实名学者、论文原作者或带完整代码/消融实验数据的硬核个人技术博客（如 Distill、实名知乎/Substack 长文）。 | 标 `engineering-blog / official-doc`，须记录作者/机构、稳定 URL、发布/访问日期与可核实代码/实验依据；排除无代码无数据的泛泛科普水文。 |
| **`E4 · 高信噪比技术论坛与社区实战线索`** | ① **`Signal Processing Stack Exchange` (`dsp.stackexchange.com`)**（小波选型、线性相位、边界延拓、DTCWT/Shearlet 实战坑点最权威问答社区）；<br>② **GitHub Issues / Discussions**（`pytorch_wavelets`、`PyWavelets`、`Kymatio`、`transformers`、`Qwen-VL`、`timm`、`Fourier-Compressor`、`Braco` 等）；<br>③ **`Reddit` (`r/MachineLearning`, `r/ComputerVision`, `r/LocalLLaMA`) 与 `Hacker News`** 中一线工程师关于小波 vs DCT / JPEG 2000 / 视觉编码提速的真实复现与踩坑贴。 | 标 `community-signal`，**仅用于挖掘“为什么近几年工程师少用小波、实操卡在哪些 CUDA 算子/边界/梯度坑、哪些冷门基在特定工业任务有效”**，绝不作为已证实学术性能结论。 |

### 0.3 分阶段写入边界、体量参考与反偷懒硬红线
1. **工作层级**：限定 **Tier 1（宽域跨渠道文献与社区深挖 + 完整消融解剖）+ Tier 2（小波开源库、小 Qwen 接口与工业基准静态核查）**。严禁安装依赖、下载大权重或跑 GPU 实验；未实跑命令标 `unverified`，时延/显存估测标 `estimate`。
2. **分阶段写入边界**：`c:\Users\ZENGZX\Desktop\MLLM` **在 Phase 0–4 严格只读**。Phase 3 读取执行当时的 `MLLM/maintenance/source-registry.json` 与 `wiki/index.md`，按标题、作者、DOI/arXiv 和版本排重后产出 `../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md`（上限 ≤15 篇、允许少选，重点补齐 MLLM 目前空白的双正交 CDF、DTCWT、Contourlet/Curvelet/Shearlet、Lifting Scheme、Scattering 等经典小波奠基作）。Phase 0–4 的调研产物写入 `c:\Users\ZENGZX\Desktop\VTC Research\topics\wavelet-geometric-vtc\`。
3. **体量与深度双保障（严禁单行敷衍！）**：
   - **宽视野浅录池**：`E1+E2` 论文视野 100–160+ 篇 + `E3+E4` 权威博客/开源库/论坛踩坑精选 **20–40 条**；
   - **核心深度精拆卡（必读消融与附录！）**：精选 **25–35 篇最具代表性的小波与几何变换论文**（横跨 6 大经典小波族 + 现代深度学习/VLM 小波方法 + OpenReview 关键被拒稿 + 工业小波检测/仪表方法），写入独立深度档案 **`../../literature/01B-WAVELET-DEEP-ABLATIONS.md`**，**每篇独立小节（≥350–600 汉字），严禁压成 1 行表格**，必须填齐 6 项深度字段（身份与实读正文+附录范围、核心方法公式与插点、完整消融表数字含小波基/层号/对比空间卷积或 DCT、关键附录与失败案例/CUDA 算子开销、去水分后的真实价值裁决、对小 Qwen 与工业场景的启示）；缺失字段显式区分 `原文未报 / 本轮未读 / 不适用`。
4. **多 Agent 分派与独立审核（并发 ≤ 3）**：

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | Phase 0 & 全程统筹、总装 `04`/`READABLE-GUIDE`/`STATUS` | 串行主控 | `gpt-6.2-astra (high)` | 种子摸底、去重、跨渠道融合分析、总装交付 |
| `W1-Classic-Wavelet-Atlas` | Phase 1（1989–2018 经典 6 大高阶小波家族奠基作与数学/工程特性全表） | 与另两路并行 | `gpt-6.2-sol (high)` | 查清 Haar/db/sym/coif、CDF 5/3 & 9/7、DTCWT、Contourlet/Curvelet/Shearlet、Lifting、Scattering 经典原文与选型属性 |
| `W1-Modern-Journals-OpenReview` | Phase 1（2019–2026 专业期刊 IEEE TIP/TCSVT/TIM/TII/PR、专业会 ICASSP/ICIP/DCC/WACV、VLM/ViT 小波论文 + **OpenReview 被拒/撤稿评审**） | 与另两路并行 | `gpt-6.2-sol (high)` | 突破顶会盲区，深挖近几年真正落地在小波视觉、压缩与工业检测/仪表的正规论文及被拒稿审稿痛点 |
| `W1-Blogs-Forums-Ecosystem` | Phase 1（权威技术博客、主流小波 PyTorch/CUDA 开源库文档 + `dsp.stackexchange` / GitHub Issues / Reddit / HN 实战踩坑线索） | 与另两路并行 | `gpt-6.2-sol (high)` | 系统收集工程界对“为什么近几年少用小波、CUDA 速度/边界/梯度真坑点、哪些小波基在实战里最香”的高质量讨论 |
| **`A1-Audit`** | Phase 1 独立审核 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | 核查证据四级分层有无混级、剔除低质博客水文、抽查 ≥35% 核心论文原页与 OpenReview 链接真实性 |
| `W2-Deep-Ablation-Analyst` | Phase 2（对精选 25–35 篇核心论文执行 6 项深度消融与附录解剖，产出 `01B`） | 与 `W2-Mechanism` 串/并行 | `gpt-6.2-sol (high)` | 逐篇深读核心消融表与附录（尤其不同小波基互比、小波 vs 空间卷积/DCT、失败案例） |
| **`W2-Wavelet-VTC-Architect`** | Phase 2（回答“为何没成主流”、破解“小特征图边界灾难”与设计“小波子带→MLLM Token”架构） | 单路深度推理 | **`gpt-6.2-astra (high)`** | 综合 E1–E4 证据，拆解小波在 MLLM 三处插点（像素/早层/末层）的物理边界、子带筛选与 M-RoPE 对齐机制 |
| **`A2-Audit`** | Phase 2 独立审核 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **100% 核查支撑核心结论与机会的条目** + ≥40% 其余深拆卡原 PDF 消融表/附录页码；严打“没看附录写未报”或“拿社区猜测当结论” |
| `W3-Qwen-Wavelet-Code` | Phase 3（PyTorch/CUDA 可微小波库 + 小尺寸 Qwen-VL 接口迁移核查 + 工业细线条/指针基准适配） | 与 `W3-Classic` 并行 | `gpt-6.2-sol (high)` | 核查 `pytorch_wavelets`、`PyWavelets`、`Kymatio`、Lifting PyTorch 实现的 BF16/GPU 速度与梯度支持，对接小 Qwen 接口 |
| `W3-Classic-Curator` | Phase 3（动态读 `MLLM/maintenance/source-registry.json` 排重，编经典小波入库候选单） | 与 `W3-Qwen` 并行 | `gpt-6.2-sol (high)` | 筛选 ≤15 篇（允许少选）高引用/奠基经典小波论文产出 `../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md` |
| **`A3-Audit`** | Phase 3 独立审核 | 独立干净上下文 | `gpt-6.2-sol (high)` | 核查开源库 commit/算子限制、小 Qwen 维度约束与 MLLM 排重准确性 |
| **`A4-Final-Audit`** | Phase 4 跨文件终审 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | 终审全部报告与面向导师的中文导读，确保事实、社区线索与未实测假设边界清晰 |

---

## 1. 目标交付物清单（全部落盘于 `topics/surveys/wavelet-geometric-vtc/`）

| 文件 | 负责阶段 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS.md` | Phase 0 更新至 Phase 5 | 种子资产清单、四级渠道检索日志、审核纠错链与最小恢复点 |
| `../../literature/01A-WAVELET-PANORAMA-AND-COMMUNITY.md` | Phase 1 | ① **6 大经典小波家族工程选型地图**（按人名、支撑长度、线性相位、平移不变、方向数、冗余度、可微性、适用网格拉平对比）；② **2019–2026 专业期刊/专业会/OpenReview 被拒稿宽域视野台账**；③ **权威技术博客、开源库与论坛实战踩坑精选录**（严格标注 E1–E4 证据等级） |
| `../../literature/01B-WAVELET-DEEP-ABLATIONS.md` | Phase 2 | **25–35 篇核心小波与几何变换论文的完整段落级深拆档案**（每篇独立小节，必含核心公式、完整消融表数字、关键附录与失败案例、去水分价值裁决），文末附《跨论文小波基胜负消融总表》与《MLLM 增量增强建议》 |
| `../../literature/02-WAVELET-FOR-MLLM-AND-INDUSTRIAL.md` | Phase 2 | **核心深度专题**：① 客观回答“为什么小波在近几年 AI 顶会边缘化了？哪些是真死穴（CUDA 速度/小特征图振铃/卷积可替代），哪些是误解或未探索盲区？”；② 三处插点（高分像素输入 / ViT 早层 / ViT 末层）的滤波器支撑与边界分析；③ **小波子带（LL + 定向高频）如何组织成中小尺寸 Qwen-VL 弹性/中度压缩视觉 Token 与 M-RoPE 坐标**；④ 工业任意角度裂纹与仪表指针的定向/线性相位专项分析 |
| `../../literature/03-WAVELET-LIBRARIES-QWEN-AND-DATA.md` | Phase 3 | 可微 PyTorch/CUDA 小波开源生态核查（`pytorch_wavelets`、`Kymatio`、Lifting/CDF 实现的 GPU/BF16 兼容与实操坑）、中小尺寸 Qwen2.5/3-VL 接口对接静态方案，以及复用并补充方向 1–3 的工业细线条/指针基准切片 |
| `../../designs/04-RESEARCH-OPPORTUNITIES.md` | Phase 4 | **开放式多切口研究机会地图**（不被预设框死，亦允许诚实指出哪类小波路线不值得碰）：给出有实证依据的切入点、必须硬刚的空间卷积/DCT/Haar 强对照、以及单卡最小判别实验草案（`unverified`） |
| `../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md` | Phase 3–4 | 经执行时 `MLLM/maintenance/source-registry.json` 排重的 **≤15 篇经典小波与多尺度几何分析奠基论文 Ingest 推荐单** |
| `../../literature/READABLE-GUIDE.md` | Phase 4 | 2–3 页高信噪比中文导读：用大白话帮你和导师理顺“以人名命名的庞大小波家族该怎么选、为什么近几年少人发顶会、工业裂纹/指针上超越 Haar 的真正机会在哪里、第一步单卡该拿哪两种小波对照 DCT 与空间方法” |

---

## 2. 分阶段任务编排与宽域检索清单

### Phase 0：只读种子资产摸底与排重基线（主进程直执）
1. 只读复核仓库内已有的零星小波记录，建立 `SEED-INVENTORY` 写入 `../versions/STATUS.md`：
   - `MLLM/maintenance/source-registry.json` 与 `MLLM/wiki/index.md`（确认已入库的 `Mallat 1989`、`WaveCNet`、`Wave-ViT`、`Braco`、`Fourier-Compressor` 等，避免重复）；
   - 方向 2 [01-BLOCK-HYBRID-LANDSCAPE.md](../../../block-local-freq-spatial-vtc/literature/01-BLOCK-HYBRID-LANDSCAPE.md)（已初筛 `WaveZip`、`Wavelet-Based Image Tokenizer`、`WAVECLIP`、`WE-PaDiM`）；
   - 方向 3 [01-PYRAMID-AND-MULTISCALE-LANDSCAPE.md](../../../freq-vs-feature-pyramid-vtc/literature/01-PYRAMID-AND-MULTISCALE-LANDSCAPE.md) & [02-DCT-RESIDUAL-VS-FEATURE-PYRAMID.md](../../../freq-vs-feature-pyramid-vtc/literature/02-DCT-RESIDUAL-VS-FEATURE-PYRAMID.md)（已有 `WDAM` 与两级 Haar 子带组织草案）。

### Phase 1：三路宽域跨渠道扫描（3×`sol` 并行 → `A1` `astra` 独立审核）

#### `W1-Classic-Wavelet-Atlas`（经典 6 大高阶小波家族与数学/信号特性地图）
- **检索语簇**：
  1. `("biorthogonal wavelet" OR "CDF 9/7" OR "CDF 5/3" OR "Cohen Daubechies Feauveau") AND ("JPEG 2000" OR "linear phase" OR "image compression" OR "edge localization")`
  2. `("Dual-Tree Complex Wavelet" OR "DTCWT" OR "Kingsbury") AND ("shift invariance" OR "directional selectivity" OR "image")`
  3. `("Contourlet" OR "Curvelet" OR "Shearlet" OR "Steerable Pyramid") AND ("anisotropic" OR "edges" OR "curves" OR "sparse representation")`
  4. `("Lifting Scheme" OR "Sweldens" OR "learnable wavelet") AND ("wavelet transform" OR "neural network" OR "compression")`; `("Wavelet Scattering" OR "Scattering Transform" OR "Mallat") AND ("translation invariance" OR "texture")`
- **核心产出**：把这 6 大族按统一工程维度（数学家/代表基、滤波器支撑长度、对称性与线性相位、平移不变性、方向通道数、数据冗余倍数、可微/可学习性、对小特征图 `16²–32²` vs 高分像素图 `512²–2048²` 的适用性）拉成一张一眼可读的工程选型总表。

#### `W1-Modern-Journals-OpenReview`（2019–2026 专业期刊、专业会议、工业检测与 OpenReview 被拒/在审稿）
- **检索语簇（刻意突破 CVPR/NeurIPS 窄圈，覆盖 IEEE TIP/TSP/TCSVT/TII/TIM、PR、ICASSP/ICIP/DCC/WACV、OpenReview）**：
  1. `("wavelet" OR "DTCWT" OR "biorthogonal" OR "lifting scheme" OR "shearlet" OR "contourlet") AND ("vision transformer" OR "VLM" OR "MLLM" OR "token compression" OR "token reduction" OR "tokenizer")`
  2. `("wavelet" OR "lifting wavelet" OR "complex wavelet" OR "shearlet" OR "contourlet") AND ("surface defect" OR "crack detection" OR "industrial anomaly" OR "PCB" OR "gauge" OR "pointer")`（重点查 `IEEE TIM` / `IEEE TII` / `IEEE TIP` / `Pattern Recognition` / `Measurement` / `NDT&E` 等正规工业与测量期刊！）
  3. **OpenReview 专项挖坑检索**：检索 OpenReview ICLR/NeurIPS/ICML 2024–2026 中标题含 `wavelet / Haar / DWT / frequency token` 的 **Rejected / Withdrawn 投稿及其审稿人评语**，重点提取审稿人反复批评的致命缺陷（例如“增益太小被卷积追平”、“实际 GPU 延迟更慢”、“未对比强空间基线”、“只在小图有效”）。

#### `W1-Blogs-Forums-Ecosystem`（权威技术博客、开源小波库与专业技术论坛）
- **检索语簇与定向巡检**：
  1. **专业论坛与开源库定向**：`site:dsp.stackexchange.com`（查 `wavelet vs DCT edge localization / shift invariance / biorthogonal CDF / DTCWT / deep learning`）、`github.com` Issues/Discussions（`pytorch_wavelets`、`PyWavelets`、`Kymatio`、`CompressAI`、`transformers`、`timm` 中关于 DWT/DTCWT GPU 速度、梯度数值稳定、边界 padding、小波替代 pooling/downsampling 的讨论）；
  2. **权威技术博客与社区实践**：Hugging Face Blog、PyTorch Blog、NVIDIA Blog、JPEG AI / JPEG 2000 技术评估、以及 `r/MachineLearning` / `r/ComputerVision` / `Hacker News` 中带实测数据或代码的小波深度学习/视觉压缩实践贴；
  3. **质量过滤硬门槛**：每条 E3/E4 记录必须标明出处作者/站点、核心论点或实战踩坑、是否附带代码/实测数据；纯转载、无依据吹捧或泛泛科普一律剔除。

### Phase 2：25–35 篇核心消融深拆 + 小波 VTC 深度机理剖析（`W2-Deep-Ablation` + `W2-Architect` → `A2` 审核）
1. **`W2-Deep-Ablation-Analyst`（产出 `../../literature/01B-WAVELET-DEEP-ABLATIONS.md`）**：
   - 从 Phase 1 池中锁定 **25–35 篇最核心论文**（必须涵盖：每个经典小波族的代表作或现代神经落地作 + 现有小波 ViT/VLM 代表作如 `WaveCNet / Wave-ViT / WaveMix / Wavelet Tokenizer / WAVECLIP / WaveZip / WFS-SB` + Lifting/DTCWT/Shearlet 神经视觉代表作 + 工业小波缺陷/仪表代表作 + 2–4 篇极具警示价值的 OpenReview 被拒稿），逐篇按 **6 项深度模板**通读消融表与关键附录；
   - 专门汇总一张 **《跨论文小波基实测胜负与反例总表》**：直观呈现“同样网络下，换 `Haar` vs `db2/db4/db6` vs `CDF 5/3 / 9/7` vs `coif` vs `DTCWT` vs `Lifting` vs `DCT` vs `可学习卷积/池化` 究竟谁赢谁输、赢了多少、在多大特征图上测的、真实 GPU 耗时快还是慢”。
2. **`W2-Wavelet-VTC-Architect`（产出 `../../literature/02-WAVELET-FOR-MLLM-AND-INDUSTRIAL.md`）**：
   - **专题 1 · 拆解“小波近年在 AI 顶会边缘化”的真实原因**：按“工程算子瓶颈（标准卷积高度优化而高阶小波缺融合 CUDA kernel）”、“特征图尺度错配（ViT 末层太小）”、“研究范式惯性（大算力暴力学习压过手工滤波）”与“真实未挖掘空档（中度压缩工业细线条/指针的线性相位+方向性+少样本先验）”四层剖析；
   - **专题 2 · 三处插点可行性与滤波器支撑约束**：分别推演把高阶/双正交/DTCWT/Lifting 小波放在 **① 原始高清像素入口（如 1024²–2048²，借鉴 JPEG 2000/DocPedia 思路）**、**② ViT 浅/中层大网格**、**③ ViT 末层小网格（如 24²–32²）** 时的边界振铃、通道维膨胀与算力收益；
   - **专题 3 · 小波子带如何变成中小尺寸 Qwen-VL 的视觉 Token**：研究多级小波分解后，`LL` 粗基底 + 稀疏筛选的 `LH / HL / HH`（或 DTCWT 6 方向 / Shearlet 方向子带）如何打包成 20%–60% 中度预算序列、如何绑定精确空间坐标（M-RoPE）并与方向 1（弹性配比）、方向 2（局部选区）、方向 3（特征金字塔）形成清晰分工或融合接口。

### Phase 3：小波开源库/CUDA 现实核查 + 小 Qwen 对接 + MLLM 经典小波入库候选单（`W3-Qwen-Wavelet` ‖ `W3-Classic` → `A3` 审核）
1. **`W3-Qwen-Wavelet-Code`（产出 `../../literature/03-WAVELET-LIBRARIES-QWEN-AND-DATA.md`）**：
   - 静态核查主流 PyTorch 小波开源库（`pytorch_wavelets`、`ptwt`、`Kymatio`、可微 Lifting / CDF 9/7 PyTorch 仓库、官方 `Wave-ViT` / `WaveCNet` / `WaveZip` 等）的固定 commit、支持的基族、是否支持 `BF16` / `torch.compile` / 反向传播与任意非 2 次幂奇数尺寸输入；
   - 结合方向 1–3 已核的小尺寸 `Qwen2.5-VL-3B/7B` 与 `Qwen3-VL-2B/4B/8B` 源码，给出小波模块接入时的具体形状、padding 与 M-RoPE 对齐注意事项；
   - 复用方向 1–3 已建立的工业零件与仪表盘基准台账，额外补充专门针对**任意角度细裂纹/划痕与细指针精密读数**的评估切片建议（如工业表面细长裂纹与指针角度误差分桶）。
2. **`W3-Classic-Curator`（产出 `../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md`）**：
   - 动态读取执行当时的 `MLLM/maintenance/source-registry.json` 与 `wiki/index.md` 排重，精选 **≤15 篇（允许少选）**高引用/奠基性小波与多尺度几何变换论文（如 Daubechies 经典、CDF 双正交小波、Sweldens Lifting Scheme、Kingsbury DTCWT、Do & Vetterli Contourlet、Candès & Donoho Curvelet、Shearlet、Mallat Scattering、JPEG 2000 标准综述、WaveMix / 可微 Lifting 神经代表作等），填齐 PDF 链接、建议 MLLM 目录与主题页。

### Phase 4：开放式研究机会地图与中文导读（主进程总装 → `A4` 终审）
- 产出 `../../designs/04-RESEARCH-OPPORTUNITIES.md` 与 `../../literature/READABLE-GUIDE.md`：
  - **严格保持客观、不强行吹捧小波**：依据 E1–E4 真实证据与 25–35 篇完整消融，诚实标明哪些小波方向已被证伪或被简单卷积追平（建议直接避坑），哪些切口（例如“高清工业图前端/浅层的双正交线性相位或可学习 Lifting 小波 + 定向子带稀疏选槽” vs “Braco 式 Haar/DCT 与空间卷积”）在工业裂纹/指针中度压缩下具备真正可证伪的研究价值，并给出单卡最小判别探针草案（`unverified`）。
  - 经 `A4-Final-Audit` 终审通过且 Phase 0–4 全部完成后，更新 `../versions/STATUS.md`，自动进入 Phase 5。

### Phase 5：正式写入 MLLM 知识库（自动启动）

1. **触发与范围**。用户已于 2026-12-02 授权本课题最后一步正式入库。满足 Phase 4 末尾的条件后，由主进程在 MLLM 项目规则下直接启动，无需再次请示或逐篇确认。入库范围为经终审的 `../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md`（最多 15 篇）。执行时先读 MLLM 当时的 `AGENTS.md`、`workflows/ingest.md` 及其引用的适用清单。
2. **排重与均分**。主进程按最新登记表和实际来源页复核身份、版本及摄入状态，已完成条目跳过，部分完成条目从已有记录续做。主进程统一分配来源 ID 和文件所有权，将实际待办按篇数尽量均分三组，任意两组相差至多一篇（例如 14 篇分为 5、5、4）。空组免派，零篇则记录排重结果并收尾。
3. **并行入库**。三组分别由一名 `gpt-6.2-sol (high)` 子代理并行负责。此次用户指定的模型适用于三名入库写作者。每人按 MLLM 规则归档本组原件、核验 SHA-256、直接阅读原文并核对关键图表公式、创建或补全唯一来源页，提交主题整合内容及证据定位。只写各自独占的原件与来源页。未取得原文的条目按库规登记 `unread / pending`，保留原因，继续其余条目。
4. **合并与验收**。主进程写前重读共享文件，串行整合主题、交叉引用、登记表、索引及知识变更日志。按 MLLM 规则组织独立学术审查、结构检查、返工和复核，同时运行的子代理最多三名。最终在本课题 `../versions/STATUS.md` 记录实际入库篇目与链接、已存在条目及未完成原因，同步课题索引。重试时从最新登记状态续做。
