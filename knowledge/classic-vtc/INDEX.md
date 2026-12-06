# 经典与增量视觉 token 压缩论文

这里收录 MLLM 已精读的 **22 个论文身份**。其中 17 篇以 CL 编号建立 13 轴记录，另 5 篇沿用 2026 四会库的 R2 编号。读某篇论文，从下表进入 MLLM 唯一精读页或固定原件；比较方法，从五条主线进入同一协议内的定量对照。[五条范式主线与审计](EPIC-SYNTHESIS.md) · [17 条设计卡数据](papers.jsonl) · [5 条身份映射](overlap-map.json)

按主算子桶分组，桶内按发表年、会议和来源 ID 排序；预印本按归档版年份排列。各轴允许更细的操作和条件，主桶仅决定阅读入口。表中 2026 四会指 CVPR、ICLR、ICML 和 NeurIPS，故同年的 ECCV、EMNLP 或预印本可列入增量。

## 01　剪枝与选择（7 篇）

| 年份 · 发表身份 | 论文与编号 | 精读时看什么 | 固定材料 |
| --- | --- | --- | --- |
| 2024 · ECCV | **FastV** · S040<br>`CL-2024-ECCV-S040` | 前层读全图、后层丢位置；表 1 的质量和表 4 的测速使用不同 K。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/FastV.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/FastV.pdf) · [补充](../../../MLLM/raw/papers/efficiency/context-compression/S040-supplements/FastV-supplement.pdf) |
| 2025 · CVPR | **DivPrune** · S042<br>`CL-2025-CVPR-S042` | 在视觉特征空间用 max-min 贪心选择分散的代表，支持跨问题复用。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/DivPrune.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/DivPrune.pdf) · [补充](../../../MLLM/raw/papers/efficiency/context-compression/S042-supplements/DivPrune-supplement.pdf) |
| 2025 · ICCV | **FEATHER** · S045<br>`CL-2025-ICCV-S045` | 用定位暴露早层注意力偏置；去 RoPE 作用于选分路径。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/FEATHER.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/FEATHER.pdf) · [补充](../../../MLLM/raw/papers/efficiency/context-compression/S045-supplements/FEATHER-supplement.pdf) |
| 2025 · NEURIPS | **CDPruner** · S043<br>`CL-2025-NEURIPS-S043` | 用问题相关性加权 DPP；同图换问可改变原位置子集。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/CDPruner.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/CDPruner.pdf) |
| 2026 · CVPR | **Information-Horizon** · S047<br>`R2-CVPR-36277` | 逐层移除视觉位置检验后续贡献；OCR 和通用问答呈现不同地平线。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/Information-Horizon.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/Information-Horizon.pdf) · [补充](../../../MLLM/raw/papers/efficiency/context-compression/S047-supplements/Information-Horizon-supplement.pdf) · [四会卡](../../../MLLM/maintenance/research/visual-token-compression-research/cards/01-pruning-selection/2026-CVPR_When-Token-Pruning-is-Worse__R2-CVPR-36277.md) |
| 2026 · ECCV | **DSTP** · S049<br>`CL-2026-ECCV-S049` | 生成期间临时恢复新相关集；同时查看瞬时预算、输出长度与 token/s。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/DSTP.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/DSTP.pdf) · [另版](../../../MLLM/raw/papers/efficiency/context-compression/S049-supplements/DSTP-arxiv-v2.pdf) |
| 2026 · EMNLP | **CoverPruner** · S055<br>`CL-2026-EMNLP-S055` | 用注意力给覆盖需求加权；同一信号直接排序可作算子对照。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/CoverPruner.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/CoverPruner.pdf) |

## 02　合并与聚类（2 篇）

| 年份 · 发表身份 | 论文与编号 | 精读时看什么 | 固定材料 |
| --- | --- | --- | --- |
| 2025 · ICCV | **LLaVA-PruMerge** · S044<br>`CL-2025-ICCV-S044` | 根据注意力分布定代表数量，再聚合其邻域；核对图像 LoRA 与视频免训练设置。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/LLaVA-PruMerge.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/LLaVA-PruMerge.pdf) · [补充](../../../MLLM/raw/papers/efficiency/context-compression/S044-supplements/LLaVA-PruMerge-supplement.pdf) |
| 2026 · ICLR | **PPE** · S048<br>`R2-ICLR-10009775` | 给合并 token 的不同 RoPE 维段分配原位置 ID，检验几何信息。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/PPE.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/PPE.pdf) · [四会卡](../../../MLLM/maintenance/research/visual-token-compression-research/cards/02-merging-clustering/2026-ICLR_PPE__R2-ICLR-10009775.md) |

## 03　池化与聚合（4 篇）

| 年份 · 发表身份 | 论文与编号 | 精读时看什么 | 固定材料 |
| --- | --- | --- | --- |
| 2024 · NEURIPS | **LLaVolta** · S052<br>`CL-2024-NEURIPS-S052` | 在相同跨层预算下对照训练/推理压缩；平均池化与 FastV 的排序翻转。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/LLaVolta.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/LLaVolta.pdf) |
| 2025 · CVPR | **FastVLM** · S046<br>`CL-2025-CVPR-S046` | 高分辨率前端直接产生短网格；设备上分别核算视觉编码和 LLM 预填。 | [精读](../../../MLLM/wiki/papers/vision/representation/FastVLM.md) · [PDF](../../../MLLM/raw/papers/vision/representation/FastVLM.pdf) · [补充](../../../MLLM/raw/papers/vision/representation/S046-supplements/FastVLM-supplement.pdf) |
| 2025 · ICLR | **Matryoshka-Multimodal-Models** · S054<br>`CL-2025-ICLR-S054` | 同 checkpoint 联合训练多尺度池化；单尺度与多尺度排序取决于任务。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/Matryoshka-Multimodal-Models.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/Matryoshka-Multimodal-Models.pdf) |
| 2025 · arXiv | **DeepSeek-OCR** · S033<br>`CL-2025-arXiv-S033` | 文本页→图像→转写；压缩比分母是视觉位置，主读 Fox 英文页密度分档。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/DeepSeek-OCR.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/DeepSeek-OCR.pdf) |

## 04　潜变量重采样（4 篇）

| 年份 · 发表身份 | 论文与编号 | 精读时看什么 | 固定材料 |
| --- | --- | --- | --- |
| 2024 · NEURIPS | **MQT-LLaVA** · S038<br>`CL-2024-NEURIPS-S038` | 同一组学得的查询按前缀取用；核对联合训练与未见预算的插值。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/MQT-LLaVA.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/MQT-LLaVA.pdf) |
| 2025 · ICLR | **QueCC** · S037<br>`CL-2025-ICLR-S037` | 局部问题条件聚合；固定算力时，短问答与 OCR 的最优预算不同。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/QueCC.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/QueCC.pdf) |
| 2025 · ICLR | **LLaVA-Mini** · S053<br>`CL-2025-ICLR-S053` | 显式一槽，指令可在预融合阶段读全图；表 6 给等槽与近等 FLOPs 对照。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/LLaVA-Mini.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/LLaVA-Mini.pdf) |
| 2026 · CVPR | **HTC-VLM** · S039<br>`R2-CVPR-39417` | 连续外观与离散语义汇入一槽；沿 mask 追踪前层真实序列。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/HTC-VLM.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/HTC-VLM.pdf) · [另版](../../../MLLM/raw/papers/efficiency/context-compression/S039-supplements/HTC-VLM-arxiv-v2.pdf) · [四会卡](../../../MLLM/maintenance/research/visual-token-compression-research/cards/04-resampling-latent/2026-CVPR_Hybrid-Token-Compression-for-Vis__R2-CVPR-39417.md) |

## 05　变换编码（1 篇）

| 年份 · 发表身份 | 论文与编号 | 精读时看什么 | 固定材料 |
| --- | --- | --- | --- |
| 2026 · ECCV | **Fourier-Compressor** · S036<br>`CL-2026-ECCV-S036` | DCT 截断后做小网格 iDCT；分开看无参算子和两阶段适配。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/Fourier-Compressor.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/Fourier-Compressor.pdf) · [另版](../../../MLLM/raw/papers/efficiency/context-compression/S036-supplements/Fourier-VLM-arxiv-v1.pdf) |

## 06　混合算子（2 篇）

| 年份 · 发表身份 | 论文与编号 | 精读时看什么 | 固定材料 |
| --- | --- | --- | --- |
| 2025 · CVPR | **VisionZip** · S041<br>`CL-2025-CVPR-S041` | 显著原 token 加聚合上下文；比较免训练与微调两行。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/VisionZip.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/VisionZip.pdf) · [补充](../../../MLLM/raw/papers/efficiency/context-compression/S041-supplements/VisionZip-supplement.pdf) |
| 2026 · NEURIPS | **Braco** · S035<br>`R2-NEURIPS-151663` | 低频主干搭配原空间池化；区分同子空间坐标与新增局部信息。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/Braco.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/Braco.pdf) · [四会卡](../../../MLLM/maintenance/research/visual-token-compression-research/cards/06-hybrid/2026-NEURIPS_Beyond-Selection__R2-NEURIPS-151663.md) |

## 08　分析与基准（2 篇）

| 年份 · 发表身份 | 论文与编号 | 精读时看什么 | 固定材料 |
| --- | --- | --- | --- |
| 2026 · CVPR | **EmbedLens** · S050<br>`R2-CVPR-39001` | 词法探针配对等量删除；检查其他底座是否也出现同样的重复簇。 | [精读](../../../MLLM/wiki/papers/architecture/visual-interfaces/EmbedLens.md) · [PDF](../../../MLLM/raw/papers/architecture/visual-interfaces/EmbedLens.pdf) · [补充](../../../MLLM/raw/papers/architecture/visual-interfaces/S050-supplements/EmbedLens-supplement.pdf) · [四会卡](../../../MLLM/maintenance/research/visual-token-compression-research/cards/08-analysis-benchmark/2026-CVPR_What-Do-Visual-Tokens-Really__R2-CVPR-39001.md) |
| 2026 · arXiv | **Rescuing-Your-Pruning** · S051<br>`CL-2026-arXiv-S051` | 密集续训后再剪 vs. 带剪续训，分解数据暴露与适配收益。 | [精读](../../../MLLM/wiki/papers/efficiency/context-compression/Rescuing-Your-Pruning.md) · [PDF](../../../MLLM/raw/papers/efficiency/context-compression/Rescuing-Your-Pruning.pdf) |

## 数据与复核

- `framework-schema.json` 的 13 个机器轴决定可用枚举；`framework.md` 中的压缩粒度另在预算与机制说明里记录。校验器先把核心字段投影回原 schema，再调用四会库原有的 `verify`，最后单独检查溯源和 Epic 字段。[原 schema](../../../MLLM/maintenance/research/visual-token-compression-research/schema/framework-schema.json) · [原校验规则](../../../MLLM/maintenance/research/visual-token-compression-research/scripts/build_views.py)
- `pdf_path` 与 `card_path` 是保留上游命名格式的逻辑键。打开文件时分别解析到同一行的 `mllm_pdf_path` 和 `mllm_wiki_path`，这些路径以及 `mllm_supplement_paths` 均相对兄弟目录 MLLM。上表链接直达实体文件，Python 读取端可用提取脚本里的 resolve_asset(row, logical_path) 取得本地绝对路径。补充列表也包括另存的作者早期/后期版本；结构化 locator 均以主 PDF 自第 1 页计数。版本与正式发表身份分别见 `pdf_version`、`version_identifier` 和 `venue`。
- `pdf_sha256/pdf_bytes/pdf_pages` 取自当前本地原件。Fourier、QueCC、Braco 的本地文件含 PDF 批注，实测 SHA 与登记 SHA 不同，分别保留在 `pdf_sha256` 与 `registry_pdf_sha256`。Braco 两库文件可提取的逐页文字一致；其余 4 条重叠映射的 PDF 字节相同。
- `benchmarks` 按论文实际使用的评测、诊断或消融记录；role 沿用四会库的 main / auxiliary，用途及图表线索见 evidence_note（有记录时），具体切分和版本以每行信息为准。`epic_baseline_anchors` 是同一实验配置下可复用的数值与口径。分片中的论文解读、对照关系与阅读入口都已纳入这两层正式记录。
- 在 VTC Research 根目录用 Python 3.11+、PyMuPDF 执行以下命令。提取器向标准输出写 17 行 UTF-8 JSON；校验器读取本地 PDF，并与四会库 473 条记录的标题、登记哈希和实测哈希比对；联合读取脚本 [load_corpus.py](scripts/load_corpus.py) 只读合并四会库 473 条与本目录 17 条为 490 条去重视图（保留 `corpus_split` 与 5 条精读指针）。

```powershell
python -B knowledge/classic-vtc/scripts/extract_mllm_meta.py
python -B knowledge/classic-vtc/scripts/validate_classic.py
python -B knowledge/classic-vtc/scripts/load_corpus.py
```
