# 课题权威状态：超越 Haar 的小波与多尺度几何变换视觉压缩

## 最终交付与正式入库（2026-12-02）

[中文导读](../../literature/READABLE-GUIDE.md) · [研究机会与单卡判别方案](../../designs/04-RESEARCH-OPPORTUNITIES.md) · [30 张原文精读卡](../../literature/01B-WAVELET-DEEP-ABLATIONS.md) · [代码与数据核查](../../literature/03-WAVELET-LIBRARIES-QWEN-AND-DATA.md) · [终审](../../literature/04-FINAL-AUDIT.md)

12 份原件、12 个唯一来源页均已正式归档，按 4／4／4 并行写入后串行完成登记。11 篇研究论文与 1 篇教程综述覆盖全部入选者，本批跳过 0 项、未完成 0 项。此前已入库的 S072 等种子继续使用已有来源页。四个主题共新增 20 对实质关系；原件数量 420→432，来源登记 93→105，已存在唯一来源页 92→104。本地结构脚本终态严格检查依然返回 46 条既有错误，按每条完整错误对象与入库前比对，新增 0、消失 0、警告 0。原文数值、静态预算与单卡待测设计分别记录；无本地模型推理或训练。[入库学术审查](../../literature/05-INGEST-AUDIT.md) · [入库结构验收](../../literature/05-INGEST-STRUCTURE.md) · [MLLM 总索引](../../../../../../MLLM/wiki/index.md) · [知识变更日志](../../../../../../MLLM/wiki/log.md)

| ID | 来源页 | 摄入状态 |
| --- | --- | --- |
| S094 | [Orthonormal Bases of Compactly Supported Wavelets](../../../../../../MLLM/wiki/papers/vision/representation/Daubechies-Compactly-Supported-Wavelets.md) | read / complete |
| S095 | [Biorthogonal Bases of Compactly Supported Wavelets](../../../../../../MLLM/wiki/papers/vision/representation/CDF-Biorthogonal-Wavelets.md) | read / complete |
| S096 | [The Dual-Tree Complex Wavelet Transform](../../../../../../MLLM/wiki/surveys/Dual-Tree-Complex-Wavelet-Transform.md) | read / complete |
| S097 | [The Contourlet Transform: An Efficient Directional Multiresolution Image Representation](../../../../../../MLLM/wiki/papers/vision/representation/Contourlet-Transform.md) | read / complete |
| S098 | [New Tight Frames of Curvelets and Optimal Representations of Objects with Piecewise C² Singularities](../../../../../../MLLM/wiki/papers/vision/representation/Curvelet-Tight-Frames.md) | read / complete |
| S099 | [Fast Discrete Curvelet Transforms](../../../../../../MLLM/wiki/papers/vision/representation/Fast-Discrete-Curvelet-Transforms.md) | read / complete |
| S100 | [Optimally Sparse Multidimensional Representation Using Shearlets](../../../../../../MLLM/wiki/papers/vision/representation/Shearlet-Sparse-Approximation.md) | read / complete |
| S101 | [ShearLab 3D: Faithful Digital Shearlet Transforms Based on Compactly Supported Shearlets](../../../../../../MLLM/wiki/papers/vision/representation/ShearLab-3D.md) | read / complete |
| S102 | [The Lifting Scheme: A Custom-Design Construction of Biorthogonal Wavelets](../../../../../../MLLM/wiki/papers/vision/representation/Sweldens-Lifting-Scheme.md) | read / complete |
| S103 | [Factoring Wavelet Transforms into Lifting Steps](../../../../../../MLLM/wiki/papers/vision/representation/Lifting-Factorization.md) | read / complete |
| S104 | [Group Invariant Scattering](../../../../../../MLLM/wiki/papers/vision/representation/Group-Invariant-Scattering.md) | read / complete |
| S105 | [Invariant Scattering Convolution Networks](../../../../../../MLLM/wiki/papers/vision/representation/Invariant-Scattering-Convolution-Networks.md) | read / complete |

## 最新决策与检查点（2026-12-02）

- **当前处置**：`已完成`（2026-12-02，Phase 0–5 全部完成；本轮交付为研究、静态核查及正式入库）。
- **工作层级**：Tier 1–2（四级跨渠道文献/社区深挖、25–35 篇核心消融与附录深拆、开源小波库与小 Qwen 接口静态核查；不运行实机训练/推理）。
- **正交进度（§4）**：`Literature: partial（已筛查并核读 01A、A1 指明的原页）` · `Code: core-path-verified（限 03 有固定 SHA 与符号的路径；WaveZip 官方实现 unchecked）` · `Resources: requirements-listed` · `Execution Milestone: not-run` · `Latest Run Outcome: n/a`。
- **立项背景与边界**：
  - 源自 2026-12-02 导师关于“小波对细节保留强于 DCT、Braco 仅浅试最基础 Haar、大量以数学家命名的经典小波家族近几年虽少见于 AI 顶会但极具挖掘价值”的讨论，经盘点确认前 3 路与 `MLLM` 库对双正交 CDF、DTCWT、Contourlet/Curvelet/Shearlet、Lifting Scheme、Scattering 等高阶小波家族覆盖率为 `0`，故单开为并行方向 4。
  - **检索渠道扩展与分层**：突破顶会窄圈，正式覆盖 **E1 正规专业期刊/专业会（IEEE TIP/TSP/TCSVT/TII/TIM/PR/ICASSP/ICIP/DCC/WACV）**、**E2 arXiv 与 OpenReview 被拒/撤稿评审**、**E3 权威技术博客与主流小波开源库文档**、**E4 高信噪比专业论坛（`dsp.stackexchange.com` / GitHub Issues / Reddit / HN）**，严格分四级标注证据等级。
  - **一步深拆标准**：吸取方向 2/3 首轮偏单行定位速读的教训，直接内置 25–35 篇核心论文 6 项完整消融与附录深拆要求（产出 `../../literature/01B-WAVELET-DEEP-ABLATIONS.md`）。
  - **双库边界**：调研期间 `c:\Users\ZENGZX\Desktop\MLLM` 保持严格只读，由 Phase 3 读取执行当时的 `source-registry.json` 排重并产出 `../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md`（≤15 篇，允许少选）。
- **只读复用资产**：[block-local-freq-spatial-vtc](../../../block-local-freq-spatial-vtc/literature/01-BLOCK-HYBRID-LANDSCAPE.md)、[freq-vs-feature-pyramid-vtc](../../../freq-vs-feature-pyramid-vtc/literature/02-DCT-RESIDUAL-VS-FEATURE-PYRAMID.md)、[fourier-backbone-landscape](../../../../projects/fourier-backbone-landscape/literature/landscape.md)、只读库 `MLLM`（Mallat / WaveCNet / Wave-ViT / Braco / Fourier）。

- **2026-12-02 入库授权**：Phase 0–4 完成且 A4 通过后自动启动 Phase 5，由三名 Sol High 子代理均分候选论文并按 MLLM 规则正式入库，无需再次授权。整份调研于当日启动并完成。

## 阶段执行台账

| 阶段 | 状态 | 负责人 | 审核状态 | 备注 |
| --- | --- | --- | --- | --- |
| Phase 0 · 种子摸底与排重基线 | 已完成 | Orchestrator | — | 见下方种子盘点 |
| Phase 1 · 三路宽域跨渠道扫描（E1–E4） | 已完成 | `W1-Classic` ‖ `W1-Journals-OR` ‖ `W1-Blogs-Forums` | `verified` ([A1](../../literature/01A-AUDIT.md)) | 22/43 核心候选回查原页 |
| Phase 2 · 25–35 篇完整消融深拆 + 小波 VTC 机理专题 | 已完成 | `W2-Deep-Ablation` + `W2-Architect` | `verified` ([A2](../../literature/02-AUDIT.md)) | 30/30 核查核心主张 |
| Phase 3 · PyTorch 小波库/小 Qwen 适配 + MLLM 经典候选 | 已完成 | `W3-Qwen-Wavelet` ‖ `W3-Classic` | `verified` ([A3](../../literature/03-AUDIT.md)) | 12 份候选原件复核 |
| Phase 4 · 开放式机会地图与导读 | 已完成 | Orchestrator | `verified` ([A4](../../literature/04-FINAL-AUDIT.md)) | 跨文件终审通过 |
| Phase 5 · MLLM 正式入库 | 已完成 | 三组各四项，主进程合并 | [学术](../../literature/05-INGEST-AUDIT.md) / [结构](../../literature/05-INGEST-STRUCTURE.md) | S094–S105 均 read / complete，四个主题整合 20 项关系 |

## 审核问题与纠错链

[A1 审核](../../literature/01A-AUDIT.md)已复核 FDCT 耗时表页码、ShearLab GPU 证据及 Waving Goodbye to Low-Res 的撤稿误配。WaveAttNet 撤稿已证实。随后取得 [4 篇投稿的 15 份评语镜像](../../literature/01A-WAVELET-PANORAMA-AND-COMMUNITY.md)，逐条登记原论坛 note ID；评语转录与最终决定分别标注，交 A2 复核。

## SEED-INVENTORY · 2026-12-02

- 已逐项对照 MLLM 的 `maintenance/source-registry.json`（当时共 93 条来源）与 `wiki/index.md`。S072 Mallat 多分辨率、S065 WaveCNet、S078 Wave-ViT、S035 Braco、S036 Fourier Compressor 均为 read / complete。经典来源仍须按论文身份和版本排重；单纯标题检索不足以判断整个库的概念覆盖率。前述立项记录中的“覆盖率为 0”不作为量化研究证据。
- 方向 2 的 [景观表](../../../block-local-freq-spatial-vtc/literature/01-BLOCK-HYBRID-LANDSCAPE.md) 第 12、28、29、69 行分别定位 WaveZip、Wavelet-Based Image Tokenizer、WAVECLIP、WE-PaDiM。已有记录属于本轮 secondary-relay，须回到原文核查才能支撑横向结论。
- 方向 3 的 [景观表](../../../freq-vs-feature-pyramid-vtc/literature/01-PYRAMID-AND-MULTISCALE-LANDSCAPE.md) 第 87 行定位 WDAM；[专题](../../../freq-vs-feature-pyramid-vtc/literature/02-DCT-RESIDUAL-VS-FEATURE-PYRAMID.md) 第 67 行给出 24² 网格两级 Haar 和学习式零均值空间基对照，属于设计草案。WDAM 重建原网格，输出槽压缩需另行验证。
## 原表复核 · FDCT

主进程对照 Candès 等《Fast Discrete Curvelet Transforms》作者版 PDF 第 34 页原表。512² 时，表 2 的 wrapping 前向 0.829820 s，表 3 的 USFFT 前向 2.487052 s；同尺寸逆变换分别为 0.868141 和 35.09599 s。该页下半部分还说明，比较稀疏衰减曲线前要校正 curvelet 冗余，并重新归一化保留的系数。将这两种实现混为一组，或在相同百分比下直接比较冗余字典与临界采样小波，会改变结论。前述时间为作者当时的算子实测，未测本课题 GPU。[作者版原表及其后说明](https://curvelet.org/papers/FDCT.pdf#page=34)

## MLLM 入库前的结构基线

2026-12-02，Phase 5 尚未写入时执行 MLLM 的只读严格检查。返回 46 条既有错误、0 警告，其中包括历史文档登记、S035/S036/S037 原件哈希与登记不同等。按 `check + file + detail` 保存基线，本批完成时逐条比对并另查新增原件、唯一来源、主题与索引。全库检查的原始结果和本批新增问题分别记录。
