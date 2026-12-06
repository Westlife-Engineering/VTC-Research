# 宽域深度调研任务书（并行方向 3 / 3）：DCT 全局 + 空域残差 vs 特征金字塔与多尺度 MLLM

> **给执行主进程（GPT Orchestrator）的定位说明**：这是一份**宽视野、深挖掘、低淘汰偏见的探索式调研任务书**，与并行方向 1（`elastic-freq-spatial-interface`）和方向 2（`block-local-freq-spatial-vtc`）同时独立运行。**本轮不做过早红队一刀切**——核心目标是正面回应导师最核心的理论拷问：**“DCT 全局特征 + 空域残差，和计算机视觉与 MLLM 里已经非常成熟的特征金字塔（Feature Pyramid，低分辨率层抓全局、高分辨率层抓细节）到底有什么本质区别？”** 同时在**性能优先的中度压缩区间**与**工业零件检测 / 汽车与工业仪表盘读数**场景下，系统拉通“经典金字塔 → 现代多尺度/跨层 MLLM → 频域/小波金字塔”完整谱系，厘清谁在什么条件下占优，以及两者能否跨界融合（例如打破频域压缩只碰 ViT 最后一层的限制）。

---

## 0. 全局意图、放宽口径与硬约束

### 0.1 核心研究转向与方向聚焦
1. **面向研究者先补齐“特征金字塔”全谱系认知（重可读性与概念精准）**：
   - 研究者此前尚未系统接触过“特征金字塔（Feature Pyramid）”，且口语讨论中极易混淆**“网络深浅（语义层级：浅层细节 vs 深层语义）”**与**“空间分辨率高低（尺度层级：高分辨率细网格 vs 低分辨率粗网格）”**。
   - 本任务书要求在产出中**从第一性原理讲透三大金字塔族**的演化脉络与本质差异：
     1. **图像金字塔 & 拉普拉斯金字塔（Image / Laplacian Pyramid）**：经典尺度空间；拉普拉斯金字塔本身就是“低清底层 + 逐级高频空间残差”，与“DCT 低频 + 空域残差”在数学思想上高度同构；
     2. **CNN / 层次化 ViT 特征金字塔（FPN / PANet / BiFPN / Swin / ConvNeXt / ViTDet / FastViT）**：深度网络不同层深天然具备不同分辨率与语义抽象度，通过自顶向下上采样与横向连接融合“深层低分全局语义 + 浅层高分局部细节”；
     3. **MLLM 中的多尺度与跨层特征金字塔**：涵盖**多分辨率输入金字塔**（AnyRes / LLaVA-NeXT / S²-Wrapper / LLaVA-UHD / Matryoshka M³ / TokenPacker）与**ViT 跨层深度融合金字塔**（Qwen3-VL DeepStack / DenseConnector / MMFuser / Cambrian-1 / Eyes Wide Shut / MMVP 等对 ViT 浅层 vs 深层视觉信息的研究）。
2. **不再追求极致压缩，聚焦“性能优先的中度压缩 + 工业微小细节场景”**：
   - 在 Braco 的 4–25 槽极端压缩下，全局 DCT 的能量集中优势最容易显现；但一旦切回**性能优先的中度压缩（例如保留 20%–60% 视觉 token）**，以及**工业零件微缺陷检测（亚毫米裂纹、划痕、焊点虚焊）与汽车/工业仪表盘精确读数（细指针、密集刻度、小数字）**，多尺度/跨层特征融合成为必须正面核验的强参照。
   - **序列长度与实测速度分开取证**：每项结果分别登记原始/保留 token 数、计数位置、同配置未压缩基线质量差值，以及速度具体测的是视觉编码、Prefill、TTFT 还是端到端；工业缺陷优先看固定误报率下召回/AP，仪表优先看读数绝对误差（MAE）或容差内准确率。涉及工业数据微调或跨层融合训练时，须按**零件类别、工厂产线或仪表型号严格隔离训练与未见测试集**。无同协议数据时标“无法判定”，Tier 1–2 不以估算验收实测提速。
   - **保持中立、放开预设**：不预设“小目标一定离不开金字塔”或“DCT 一定打不过金字塔”；须客观比较**单层末段 DCT+空域残差**、**跨层同网格融合**、**真正多空间尺度特征金字塔/拉普拉斯金字塔**与**小波金字塔**，拆清收益究竟来自**更细的空间网格、更早的视觉层特征，还是频率分解本身**。
3. **底座偏好开放原则（小尺寸 Qwen 优先落地，绝不卡死文献检索！）**：
   - **未来落地偏好**：中小尺寸 Qwen-VL 系列或更新的轻量千问多模态模型（如 `Qwen2-VL-2B`、`Qwen2.5-VL-3B/7B`、`Qwen3-VL-2B/4B/8B` 等——注意核查 Qwen3-VL 原生 **DeepStack** 实际抽取的是哪几层、各层空间网格是否相同，区分其属于“跨层同网格融合”还是“真正多空间尺度金字塔”）。
   - **文献检索宽容红线**：**严禁仅限 Qwen 或仅限 2025–2026 VTC！** 必须把经典 CV 特征金字塔（2017 起）、拉普拉斯/小波金字塔、多尺度/跨层 MLLM、以及工业小目标/微缺陷多尺度检测文献全部纳入视野；**能解释核心机制但无法直接迁移到小 Qwen 的论文，仍完整保留在全景与精读成果中**；在 Phase 3 按具体模型与版本逐项核查向中小尺寸 Qwen-VL（Merger、位置编码、窗口注意力、DeepStack）的迁移映射。
   - **是否免训练暂不锁死**：平等覆盖免训、轻量金字塔融合/投影器微调、以及带工业数据的跨层/多尺度打分适配。

### 0.2 工作层级、双库只读边界与证据纪律
1. **工作层级**：限定 **Tier 1（宽域文献、概念谱系与机理对比）+ Tier 2（静态源码、Qwen DeepStack 接口与工业基准核查）**。严禁安装依赖、下载大资产或执行 GPU 运行；未实跑命令标 `unverified`，时延/显存估测标 `estimate`。
2. **双库只读红线**：`c:\Users\ZENGZX\Desktop\MLLM` **全程严格只读**；本任务在 Phase 3 读取执行当时的 `MLLM/maintenance/source-registry.json` 与 `wiki/index.md`，按标题、作者、DOI/arXiv 和版本排重后产出《MLLM 经典论文 Ingest 候选清单》（`../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md`，上限 ≤15 篇、允许少选）。三路结束后由总协调人串行合并候选、更新 `topics/README.md`，经授权后在 `MLLM` 侧按其规则统一入库。本任务所有产出统一写入 `c:\Users\ZENGZX\Desktop\VTC Research\topics\freq-vs-feature-pyramid-vtc\`。
3. **证据、逐篇精读与审核收口硬底线**：
   - 严格区分 `primary-paper`、`secondary-relay`、`workspace-inference`、`estimate`；严禁拿摘要当全文；字段缺失时区分 `原文未报`、`本轮未读`、`不适用`；版本去重；代码标 `core-path-verified` 须附 URL、完整 commit SHA 及文件/符号定位。
   - **每篇精读论文最小必含字段**：① 身份与版本；② 实际读过的正文与附录范围；③ 核心机制/公式/图与**本路专属字段**（实际抽取的层深索引、各层真实空间尺寸 $H\times W$ 与步幅 stride、融合算子、最终占用 token 槽数，明确区分“跨层同网格 / 真正多空间尺度 / 同层频带拆分”；工业基准另记标注类型与跨类划分）；④ 最关键结果（原始/保留 token、计数位置、同配置未压缩基线与质量差值、实测速度口径）；⑤ 消融或反例及局限；⑥ 它回答了导师的哪一问。另简要记录本路检索日期、主要渠道、检索词及未覆盖空白项。
   - **审核抽查与收口规则**：核心结论及支撑最终机会的论文 **100% 回核原页**；其余精读论文按年代与子题分层抽查 **≥35%**；发现同类系统性误读时扩大复查受影响整组，修改后由审稿人定向复核；证据缺失或持续冲突时降级结论并登记未决项，不死循环返工。

### 0.3 扩大检索规模的配额参考（上限导向，宽进严核，绝不凑数）
- **Layer 1 · 经典奠基层（1983/2017–2023，CV 金字塔与多尺度视觉基石）**：拉普拉斯金字塔（Burt & Adelson）、FPN（Lin et al. CVPR 2017）、PANet / BiFPN、HRNet、Swin / PVT / ConvNeXt / ViTDet、小波金字塔（Mallat / Wave-ViT / OctConv 等）（**全文精拆 15–25 篇**）。
- **Layer 2 · 主流演进层（2024–2025，MLLM 多尺度与跨层特征金字塔）**：S²-Wrapper (Scaling on Scales)、LLaVA-NeXT / AnyRes、LLaVA-UHD、TokenPacker、Matryoshka M³、DenseConnector、MMFuser、Cambrian-1、Eagle、FastVLM、PyramidDrop、以及分析 ViT 浅深层信息差异的诊断论文（**全文精拆 20–35 篇**）。
- **Layer 3 · 前沿动态层（2026 顶会 + 2026-01 至 2026-12 最新 arXiv）+ 工业微缺陷多尺度切片**：Qwen3-VL DeepStack 及围绕多层视觉融合/压缩的 2026 新作、频域/小波与金字塔结合的前沿工作（如 Fourier/Braco/WaveZip/F2Net/Pyramid 压缩变体等）、以及工业微小缺陷检测 & 仪表读数中验证“浅层高分细节/多尺度金字塔”作用的论文与基准（**全文精拆 15–30 篇 + 工业多尺度基准 8–15 项**）。
- **总规模参考**：浅录视野池 120–200+ 篇，一手全文精拆 **50–80 篇**（按实际高质量工作收口，绝不凑数）。

### 0.4 多 Agent 模型分派与强制独立审核
- **并发与单写者**：并行子代理 **≤ 3 个**；子代理不可再派发下级；主进程统一写盘；严禁静默降级模型。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心职责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、Phase 0 & Phase 4 汇总 | 串行主控 | `gpt-6.2-astra (high)` | 种子摸底、去重、文件总装、开放式机会地图与双库候选单收口 |
| `W1-Classic-Pyramids` | Phase 1（经典 CV 图像/拉普拉斯/特征/小波金字塔奠基谱系宽搜） | 与另两路并行 | `gpt-6.2-sol (high)` | 梳理 FPN/拉普拉斯/小波/多尺度 ViT 等经典奠基作，厘清“深度语义 vs 空间尺度” |
| `W1-MLLM-MultiScale` | Phase 1（MLLM 多分辨率输入金字塔 + ViT 跨层融合 DeepStack/DenseConnector 等宽搜） | 与另两路并行 | `gpt-6.2-sol (high)` | 宽搜 2024–2026 MLLM 多尺度接口、跨层视觉特征压缩与浅深层信息诊断研究 |
| `W1-Industrial-MultiScale` | Phase 1（工业微小缺陷 & 仪表盘精密读数中的多尺度/浅层特征实证与基准） | 与另两路并行 | `gpt-6.2-sol (high)` | 梳理工业小缺陷/仪表读数中多尺度特征金字塔与频域方法的实证表现及公开基准 |
| **`A1-Audit`** | Phase 1 独立审核 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | 抽查 ≥35% 精读原 PDF、严查“高层/低层/高分/低分”术语混乱与摘要充数 |
| **`W2-Theory-Comparator`** | Phase 2（DCT 全局+空域残差 vs 特征金字塔/拉普拉斯/小波的本质对比与数学拆解） | 与 `W2-Fusion` 并行 | **`gpt-6.2-astra (high)`** | 回答审稿人级拷问：中度压缩下 DCT+残差相对空间特征金字塔的真差异、优势区与弱点 |
| `W2-CrossLayer-Fusion` | Phase 2（跨界融合推演：频域压缩 × 跨层特征金字塔 / 小波多尺度金字塔） | 与 `W2-Theory` 并行 | `gpt-6.2-sol (high)` | 探索“深层低频压全局 + 浅层高分金字塔补细节”与“小波金字塔统一表征”的可行性 |
| **`A2-Audit`** | Phase 2 独立审核 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | 核查频域与金字塔的数学等价/非等价边界（防把固定小波/池化包装成神秘优势） |
| `W3-Qwen-DeepStack-Assets` | Phase 3（中小尺寸 Qwen2.5/3-VL 多层/DeepStack 源码核查 + 开源金字塔与工业基准静态核查） | 与 `W3-Classic` 并行 | `gpt-6.2-sol (high)` | 静态核查 Qwen3-VL DeepStack 多层抽特征与注入源码、关键多尺度开源库及工业基准 |
| `W3-Classic-Curator` | Phase 3（对照 `MLLM/wiki/index.md` 排重，编制经典论文 Ingest 候选单） | 与 `W3-Qwen` 并行 | `gpt-6.2-sol (high)` | 筛选 10–15 篇高引用特征金字塔/多尺度 MLLM/小波奠基作（如 FPN、S²-Wrapper、TokenPacker 等） |
| **`A3-Audit`** | Phase 3 独立审核 | 独立干净上下文 | `gpt-6.2-sol (high)` | 核查源码 commit/符号、工业基准口径、MLLM S001–S055 排重准确性 |
| **`A4-Final-Audit`** | Phase 4 跨文件终审 | 独立干净上下文 | **`gpt-6.2-astra (high)`** | 终审全部报告与面向零基础研究者的金字塔科普+对比导读，确保清晰无误导 |

---

## 1. 目标交付物清单（全部落盘于 `topics/surveys/freq-vs-feature-pyramid-vtc/`）

| 文件 | 负责阶段 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS.md` | Phase 0 更新至 Phase 4 | 种子资产清单、三路检索进度、审核纠错链与最小恢复点 |
| `../../literature/01-PYRAMID-AND-MULTISCALE-LANDSCAPE.md` | Phase 1 | 2017–2026 三层全景文献台账（浅录总表 + 50–80 篇一手精拆矩阵），贯通经典 CV 金字塔、现代 MLLM 多尺度/跨层融合、小波金字塔与工业微缺陷多尺度工作 |
| `../../literature/02-DCT-RESIDUAL-VS-FEATURE-PYRAMID.md` | Phase 2 | **核心深度专题**：① 特征金字塔/拉普拉斯金字塔概念图谱与术语精准辨析；② “DCT 全局 + 空域残差” vs “特征金字塔”在中度压缩下的 6 维硬核对比（频响/混叠、层深语义、局部定位、计算成本、工业小目标敏感性、训练依赖）；③ 跨界融合设计（小波金字塔 / 跨层频域金字塔） |
| `../../literature/03-QWEN-DEEPSTACK-AND-INDUSTRIAL-DATA.md` | Phase 3 | 中小尺寸 Qwen2.5-VL / Qwen3-VL（含 DeepStack 多层注入）静态接口剖析、关键多尺度/金字塔开源代码 commit 表、以及**工业微小缺陷 & 仪表盘刻度多尺度敏感性数据集底座** |
| `../../designs/04-RESEARCH-OPPORTUNITIES.md` | Phase 4 | **开放式多切口研究机会地图**：围绕“给审稿人的硬核差异化证明”、“频域全局 × ViT 浅层特征金字塔跨层融合”、“小波多尺度压缩统一框架”分档给出研究机会、最强金字塔对照与最小单卡判别探针（`unverified`） |
| `../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md` | Phase 3–4 | 已对照 `MLLM/wiki/index.md`（S001–S055）排重的 **10–15 篇经典奠基论文 Ingest 推荐清单**（重点补齐 MLLM 知识库当前缺少的经典特征金字塔与多尺度视觉接口支柱） |
| `../../literature/READABLE-GUIDE.md` | Phase 4 | 2–3 页高信噪比中文导读：零门槛讲透特征金字塔到底是什么、它和 DCT+残差的本质异同、如何回应老师的质疑，以及下一步最有潜力的融合切入点 |

---

## 2. 分阶段任务编排与深度探索清单

### Phase 0：只读种子资产摸底与排重基线（主进程直执）
1. 只读扫描并记录既有资产到 `../versions/STATUS.md`：
   - `c:\Users\ZENGZX\Desktop\MLLM\wiki\index.md`（确认现有 `S001–S055`，注意检查 `FastVLM`、`Matryoshka`、`Braco`、`Fourier-Compressor`、`Vision/Resolution-and-Token-Budget`、`Efficiency/Compression-Information-and-Utilization` 已有内容）；
   - `c:\Users\ZENGZX\Desktop\VTC Research\topics\fourier-backbone-landscape\01-FOURIER-LANDSCAPE.md` & `02-EXTRA-IDEA-GENEALOGY.md`；
   - `c:\Users\ZENGZX\Desktop\VTC Research\topics\fourier-channel-space-asymmetric\01-DELTA-LANDSCAPE-V2.md`（已有部分 DeepStack / LLaVA-UHD / F2Net 线索）。

### Phase 1：三路宽域并行扫描（3×`sol` 并行 → `A1` `astra` 独立审核）

#### `W1-Classic-Pyramids`（经典 CV 金字塔：拉普拉斯 / FPN / 多尺度骨干 / 小波金字塔）
- **宽检索语簇**：
  1. `("Feature Pyramid Network" OR "FPN" OR "Laplacian Pyramid" OR "multi-scale feature") AND ("object detection" OR "small object" OR "high-resolution" OR "semantic segmentation")`
  2. `("ViTDet" OR "Simple Feature Pyramid" OR "hierarchical vision transformer" OR "Swin" OR "ConvNeXt" OR "HRNet") AND ("multi-scale" OR "feature pyramid")`
  3. `("wavelet pyramid" OR "multi-resolution wavelet" OR "octave convolution" OR "frequency pyramid") AND ("vision" OR "transformer" OR "compression")`
- **必挖核心问题**：
  - 梳理清楚从经典 **拉普拉斯金字塔**（空域低清基底 + 带通残差）到 **FPN**（深层低分辨率语义 + 浅层高分辨率细节横向融合）再到 **非层次化 ViT 上构建特征金字塔（ViTDet / SimpleFPN）** 与 **小波金字塔** 的完整技术演进；
  - 逐方法记录所取层深、各层实际空间尺寸 $H\times W$ 与步幅（stride）及融合方式，客观核查小目标检测/精细分割上特征金字塔有效与失效的实证边界（同时记录反例或仅靠单尺度高分即追平的证据）。

#### `W1-MLLM-MultiScale`（MLLM 多分辨率金字塔 + ViT 跨层特征融合 + 浅深层诊断）
- **宽检索语簇**：
  1. `("multi-scale" OR "feature pyramid" OR "multi-layer" OR "intermediate layers" OR "shallow and deep") AND ("MLLM" OR "VLM" OR "vision-language model") AND ("visual feature" OR "connector" OR "projector")`
  2. `("DenseConnector" OR "MMFuser" OR "S2-Wrapper" OR "TokenPacker" OR "Cambrian-1" OR "DeepStack" OR "LLaVA-UHD" OR "AnyRes" OR "PyramidDrop" OR "Matryoshka") AND ("MLLM" OR "VLM")`
  3. `("which ViT layer" OR "intermediate visual features" OR "fine-grained" OR "OCR" OR "small object") AND ("MLLM" OR "CLIP" OR "SigLIP")`
- **必挖核心问题**：
  - 现代 MLLM 如何把特征金字塔思想落地到视觉接口？重点分两类建表：
    - **输入/空间多尺度金字塔**（同一图像多分辨率编码或粗细池化层级，如 S²-Wrapper / AnyRes / TokenPacker / Matryoshka）；
    - **网络深度跨层金字塔**（抽取 ViT 浅/中/深多层特征融合或分层注入 LLM，如 DenseConnector / MMFuser / Qwen3-VL DeepStack）。
  - 核查实证证据：在 OCR、计数、微小目标识别上，**只用 ViT 最后一层**到底丢掉了哪些浅层高分细节？引入浅/中层特征带来多大涨幅，又引入了多少额外 token 或计算开销？

#### `W1-Industrial-MultiScale`（工业微小缺陷 & 仪表盘精密读数中的多尺度实证与数据集）
- **宽检索语簇**：
  1. `("feature pyramid" OR "multi-scale" OR "shallow feature" OR "high-resolution") AND ("industrial defect" OR "anomaly detection" OR "surface crack" OR "PCB defect" OR "MVTec" OR "VisA")`
  2. `("analog gauge" OR "industrial meter" OR "car dashboard" OR "dial reading" OR "pointer") AND ("multi-scale" OR "fine-grained" OR "OCR" OR "VLM" OR "MLLM")`
- **必挖核心问题**：
  - 工业检测文献里（例如传统和 VLM 工业异常检测如 PatchCore、WinCLIP、AnomalyCLIP、MMAD 等）为何普遍依赖**多层特征金字塔（如中间层 + 浅层 patch 特征）**来抓微小缺陷，而不只看视觉编码器最后一层？
  - 梳理适合检验“末层 DCT+残差 vs 跨层特征金字塔”胜负的工业零件微小缺陷与仪表盘细刻度基准清单。

### Phase 2：本质硬核对比与跨界融合深度解剖（`W2-Theory` ‖ `W2-Fusion` → `A2` 审核）
1. **「DCT 全局 + 空域残差」 vs 「特征金字塔」的 6 维正面拆解**（写入 `../../literature/02-DCT-RESIDUAL-VS-FEATURE-PYRAMID.md`）：
   - **① 信息层级差异（同层频带拆分 vs 跨层语义+尺度融合）**：现有 Fourier/Braco 仅在 ViT 末层操作，末层早已在 ViT 内部被全局注意力平滑过，丢失了部分浅层精细几何；特征金字塔则可直取浅层高分细节。
   - **② 滤波器物理特性（全局正交低通 vs 局部空间池化/卷积下采样）**：在中度压缩（20%–60%）下，全局 DCT 截断的陡峭频响与抗混叠特性，相对双线性/AvgPool/拉普拉斯金字塔到底还有多大独立收益？
   - **③ 残差定义对比**：对比 Braco 的理论正交残差 $X-P(X)$（实装是稀疏池化原 $X$）、拉普拉斯金字塔的空域高频残差 $I_{\text{high}} - \text{Up}(I_{\text{low}})$、与 TokenPacker/FPN 的粗到细特征注入。
   - **④ 位置保真与局部定位**：工业微小裂纹和仪表盘指针角度对精确空间坐标极度敏感，比较两种范式的定位保真度与抗混叠能力。
   - **⑤ 计算与压缩成本账**：多尺度输入金字塔（如 S²-Wrapper / AnyRes）往往会**成倍增加 ViT 计算和 token 数**，而频域压缩/跨层选择性压缩的目标是**减少 token 提速**——如何把“特征金字塔的精度优势”和“频域压缩的提速优势”放到同一预算坐标系下公平比较？
   - **⑥ 审稿人防御清单**：直接列出审稿人可能提出的 5 个关于“不就是特征金字塔吗”的尖锐质疑，以及分别需要什么理论与实验证据才能正面回应。
2. **跨界融合构想推演**：
   - **融合路径 A · 频域压缩 × 跨层特征金字塔（例如结合 Qwen3-VL DeepStack）**：深层语义层用低频 DCT 大幅压成极少全局槽，浅/中层高分辨率特征只提取稀疏局部细节（或高频残差）注入——突破现有频域 VTC 只盯 ViT 末层的天花板；
   - **融合路径 B · 小波多尺度金字塔（Wavelet Pyramid VTC）**：用正交小波天然统一“频域能量集中”与“空域多尺度局部金字塔”。

### Phase 3：中小尺寸 Qwen-VL（含 DeepStack）接口核查 + 静态资产 + MLLM 经典候选单（`W3-Qwen` ‖ `W3-Classic` → `A3` 审核）
1. **`W3-Qwen-DeepStack-Assets`**：
   - 静态核查中小尺寸 `Qwen2.5-VL-3B/7B` 与 `Qwen3-VL-2B/4B/8B` 官方代码（特别是 **Qwen3-VL DeepStack 到底从 ViT 哪几层抽特征、如何做 Merger、如何加到 LLM 前几层**，以及它和经典 FPN/DenseConnector 的关系）；
   - 核查代表性多尺度/金字塔 MLLM 开源仓库（TokenPacker、DenseConnector、MMFuser、S²-Wrapper、Matryoshka、FastVLM 等）及工业微缺陷/仪表盘基准的静态元数据。
2. **`W3-Classic-Curator`**：
   - 读取执行当时的 `MLLM/maintenance/source-registry.json` 与 `wiki/index.md`，按标题、作者、DOI/arXiv 和版本排重后，筛选 **≤15 篇（允许少选）最值得纳入 `MLLM` 知识库的经典奠基论文**（如 FPN、Laplacian Pyramid、ViTDet、S²-Wrapper、TokenPacker、DenseConnector、Cambrian-1、Wave-ViT 等，须现场查重确认未入库），按 `MLLM` 目录规范填齐推荐入库表 `../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md`。

### Phase 4：开放式研究机会地图与中文导读（主进程总装 → `A4` 终审）
- 产出 `../../designs/04-RESEARCH-OPPORTUNITIES.md` 与 `../../literature/READABLE-GUIDE.md`：
  - 用清晰易懂的图示与对比表，帮研究者彻底吃透特征金字塔并理顺与导师沟通的精准术语；
  - **不被预设答案框死**——依据 Phase 1–3 真实证据，自由新增、合并、调整或仅保留真正有依据的机会（包括如实报告“某融合路径并无独立增益”），客观区分收益究竟来自更细空间网格、更早视觉层特征还是频率分解本身，附最强对照基线与最小单卡判别实验草案（`unverified`）。
  - 经 `A4-Final-Audit` 终审后更新 `../versions/STATUS.md` 完成交付。
