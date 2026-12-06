# 2026 年 Visual Token Compression 科研分布与交叉机会分析

> **工作层级**：Tier 1（Literature & Design-Space Landscape）｜**整理日期**：2026-11-29  
> **状态边界**：本报告为 2026-11-29 的一次性方向版图快照（仅早期手工标注过方向 1）；全部课题的实时立项、推进、暂缓、终止与归档状态以 [topics/README.md](../../topics/README.md) 为准。  
> **分析框架**：[framework.md](../framework.md)（五层 13 轴设计空间）  
> **主要数据依据（只读）**：
> - `MLLM` 重构后的 2026 四会权威库：[papers.jsonl](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/data/papers.jsonl)（473 篇，经原页复核与字段门禁校验）、[subset-stats.json](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/data/subset-stats.json)、[status.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/status.md)、[explorer.html](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/views/explorer.html)
> - `MLLM` 历史综合与审查记录：[overview-and-mechanisms.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/overview-and-mechanisms.md)、[image-comparison.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/image-comparison.md)、[strict-comparability.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/strict-comparability.md)、[Visual-Token-Compression.md](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/efficiency/Visual-Token-Compression.md)、[Compression-Information-and-Utilization.md](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/efficiency/Compression-Information-and-Utilization.md) 及方向卡 [Q1](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q1.md)–[Q4](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q4.md)、[Q8](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q8.md)、[Q9](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q9.md)

> **证据边界声明**：
> 1. **时间与会议边界**：本报告的量化统计来自 **2026 年 CVPR / ICLR / ICML / NeurIPS 四会首期切片（473 篇）**（`card-verified` / 逐篇卡片附 `primary-paper` 定位），**未涵盖**绝大多数 2023–2025 经典论文、ECCV/ICCV/ACL、后续预印本及历史 626 池中未补齐的获取缺口。往年代表作通过 `MLLM/wiki/efficiency/` 的精读记录（`primary-paper`）做定性锚定。
> 2. **密度 ≠ 饱和度 ≠ 门槛**：某格子“人多”可能只是接口异质或同题内卷，不代表问题已解决；“人少”也可能是物理/架构约束（伪空白）或经典落在往年，**绝不能把 2026 四会低计数直接等同于“全领域空白”**。选定任何交叉方向立项前，仍须按 Tier 1 规范补做跨年份与最新预印本查新。

---

## 核心结论

2026 年四会的视觉 Token 压缩生态已经分裂成**两个技术栈几乎错位的阵营**：
1. **输入侧主动获取（183 篇，占方法类 48.3%）**：扎堆在 `input_preprocessing × (RL 后训练 / 免训练) × (query/history 条件 + 动态预算)`，核心形态是 Think-with-Images、主动裁图/Zoom、视觉搜索、动态抽帧与多页检索。
2. **狭义 Token 级压缩（196 篇，占方法类 51.7%，占 `core` 方法 74.6%）**：扎堆在 `01 剪枝选择 × (llm_layers / post_projector / multi_stage) × training_free × raw_patch_subset × fixed_k × llm_prefill`。

**但不能直接把“低计数格子”等同于“好方向”**。深入关键原文（*Matryoshka*、*ViCO*、*ASAP*、*PADL*、*Sparsity Forcing*、*TPRL*、*InfoFlow KV*、*LensVLM*、*Rescuing Your Pruning*）做理论可行性排查后：
- 若干极低计数格子（如“冻结 LLM + 轻适配救回高压缩非原 Patch OCR”、“常规 576-token 单图多轮缓存摊销”、“现代窗口注意力 ViT 内做基于注意力图的免训散点剪枝”、“用 RL 直接预测高维逐 Token 掩码”）存在明确的信息论、架构或系统算术硬伤；
- 真正理论可信度（Plausibility）最高的切入点，反而来自**打通 07 桶与 01–06 桶孤岛**、**顺应 2026 混合线性/全注意力骨干代际迁移**，以及**解决 *Sparsity Forcing*、*ReToken*/*InfoFlow KV*、*RESTORE*/*VisionTrim* 等已验证有效范式留下的明确理论与系统缺口**（详见 §五–§七）。

---

## 一、先拆清分母：为什么口径不同会直接反转“冷热榜”

知识库 [overview-and-mechanisms.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/overview-and-mechanisms.md) 与 [image-comparison.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/image-comparison.md) 已反复证明：**不拆开广义输入协调（07 桶）与狭义特征级压缩（01–06 桶），排名会彻底失真**。

### 1.1 总池与八个主算子桶分布（`N = 473`）

| 主算子桶（`primary_operator_bucket`） | 总篇数 | 占全库 | `core` 篇数 | 直接含图评测[^img] | CVPR | ICLR | ICML | NeurIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **01 剪枝选择** (`01-pruning-selection`) | 84 | 17.8% | **71** | 70 | 31 | 19 | 17 | 17 |
| **02 合并聚类** (`02-merging-clustering`) | 17 | 3.6% | 16 | 9 | 8 | 5 | 3 | 1 |
| **03 池化聚合** (`03-pooling-aggregation`) | 15 | 3.2% | 5 | 13 | 3 | 6 | 2 | 4 |
| **04 潜变量重采样** (`04-resampling-latent`) | 46 | 9.7% | 23 | 39 | 18 | 5 | 4 | 19 |
| **05 变换编码** (`05-transform-coding`) | **5** | **1.1%** | 3 | 4 | 2 | **0** | **0** | 3 |
| **06 混合算子** (`06-hybrid`) | 29 | 6.1% | 26 | 17 | 9 | 4 | 7 | 9 |
| *小计：狭义 Token 级压缩（01–06）* | *196* | *41.4%* | ***144*** | *152* | *71* | *39* | *33* | *53* |
| **07 输入获取** (`07-input-acquisition`) | **183** | **38.7%** | 49 | 147 | 56 | 30 | 43 | 54 |
| *小计：全部压缩方法（01–07）* | *379* | *80.1%* | *193* | *299* | *127* | *69* | *76* | *107* |
| **08 分析与基准** (`08-analysis-benchmark`) | 94 | 19.9% | 12 | 79 | 29 | 17 | 22 | 26 |
| **全库合计** | **473** | **100.0%** | **205** | **378** | **156** | **86** | **98** | **133** |

[^img]: “直接含图评测”指 `pool_tier ∈ {image-only (287), both (85), already-image (6)}`；其余为 `transferable (21)` 与 `idea-only (74)`。仅看 `image-only` 时，狭义 Token 级压缩为 **93 篇**，07 输入获取为 **130 篇**。

### 1.2 会议偏好简察
- **CVPR（156 篇）** 体量最大，剪枝选择（31）、合并聚类（8）、潜变量重采样（18）与输入获取（56）均居高位。
- **NeurIPS（133 篇）** 偏爱潜变量重采样（19）、变换编码（3/5）、混合算子（9）与输入获取（54），纯合并聚类仅 1 篇。
- **ICLR（86 篇）与 ICML（98 篇）** 在 `05 变换编码` 主桶上均为 **0 篇**，`04 潜变量重采样` 也显著偏低（5 / 4 篇），更偏向剪枝（19 / 17）与输入侧推理搜索（30 / 43）。

---

## 二、按 `framework.md` 五层设计空间：单轴拥挤区 vs 稀疏区

为防止 07 桶体量掩盖 Token 级压缩的真实格局，下表统一并列**全部方法（379）**、**狭义 Token 级（196）**、**07 输入获取（183）**与 **`core` 方法（193）**四个口径（`08 分析与基准` 94 篇在设计轴上均为 `na_non_compressor`，不计入分母）。

### 第一层：Architecture / Representation（在哪里压、怎么压、输出什么、空间结构）

| 轴 | 取值 | 全部方法 (379) | 狭义 01–06 (196) | 07 输入获取 (183) | Core 方法 (193) | 密度判断 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **压缩位置** | `input_preprocessing` | 180 (47.5%) | 2 (1.0%) | 178 | 48 | 广义第一红海 |
| `compression_location` | `llm_layers` | 39 (10.3%) | **36 (18.4%)** | 3 | 28 | 狭义第一拥挤区 |
| | `multi_stage` | 35 (9.2%) | **34 (17.3%)** | 1 | 30 | 狭义第二拥挤区 |
| | `post_projector` | 30 (7.9%) | **30 (15.3%)** | 0 | 25 | 狭义第三拥挤区 |
| | `pre_projector` | 24 (6.3%) | 24 (12.2%) | 0 | 19 | 居中偏少 |
| | `vision_encoder` | 23 (6.1%) | 22 (11.2%) | 1 | 10 | 居中偏少（且几乎全需训练） |
| | `kv_cache` | 18 (4.7%) | **18 (9.2%)** | 0 | 13 | 偏稀疏（纯单图仅 6 篇） |
| | `projector` | 17 (4.5%) | **17 (8.7%)** | 0 | 9 | 狭义最少位置之一 |
| | `unknown` | 13 (3.4%) | 13 (6.6%) | 0 | 11 | 原文未明示/未定位 |
| **算子（多选）** | `input_budget_coordination` | 196 (51.7%) | 13 (6.6%) | 183 | 58 | 广义最热 |
| `compression_operator` | `selection_pruning` | 117 (30.9%) | **116 (59.2%)** | 1 | 98 | 狭义绝对主流 |
| | `resampling_latent` | 56 (14.8%) | 56 (28.6%) | 0 | 32 | 次主流 |
| | `pooling_aggregation` | 43 (11.3%) | 41 (20.9%) | 2 | 28 | 多作混合算子配角（主桶仅 15） |
| | `merging_clustering` | 36 (9.5%) | 36 (18.4%) | 0 | 35 | 多作混合算子配角（主桶仅 17） |
| | `kv_compression` | 21 (5.5%) | 21 (10.7%) | 0 | 17 | 偏冷 |
| | `transform_coding` | **7 (1.8%)** | **7 (3.6%)** | 0 | 5 | **全库最冷算子** |
| **输出表示** | `cropped_or_rendered_input` | 171 (45.1%) | 0 (0.0%) | 171 | 45 | 07 桶专属 |
| `output_representation` | `raw_patch_subset` | 59 (15.6%) | **59 (30.1%)** | 0 | 53 | 狭义绝对主力 |
| | `latent_query_token` | 40 (10.6%) | 40 (20.4%) | 0 | 20 | 需训练 |
| | `hybrid_token` | 42 (11.1%) | 38 (19.4%) | 4 | 33 | 增长明显 |
| | `merged_token` | 19 (5.0%) | **19 (9.7%)** | 0 | 16 | 偏少 |
| | `compressed_kv` | 18 (4.7%) | **18 (9.2%)** | 0 | 14 | 偏少 |
| | `coarse_spatial_token` | 19 (5.0%) | **16 (8.2%)** | 3 | 10 | 偏少（且免训练仅 2 篇视频） |
| | `frequency_coefficient` | **0 (0.0%)** | **0 (0.0%)** | 0 | 0 | **纯频域系数输出在 2026 切片为 0**[^freq] |
| **空间结构** | `hybrid_spatial` | 142 (37.5%) | 46 (23.5%) | 96 | 63 | 广义第一 |
| `spatial_structure` | `irregular_patch_subset` | 101 (26.6%) | **83 (42.3%)** | 18 | 81 | 狭义绝对主力 |
| | `regular_coarse_grid` | 77 (20.3%) | **19 (9.7%)** | 58 | 23 | 狭义稀缺 |
| | `abstract_latent_slots` | 37 (9.8%) | 37 (18.9%) | 0 | 20 | 重采样专属 |
| | `none_or_lost` | 19 (5.0%) | 8 (4.1%) | 11 | 5 | 较少 |
| | `frequency_coordinates` | **1 (0.3%)** | **1 (0.5%)** | 0 | 1 | **全库仅 TACT-KV 1 篇** |

[^freq]: *Braco*（`R2-NEURIPS-151663`）因包含 DCT 主干 + sparsemax 空间残差两路，主桶归 `06-hybrid`，输出归 `hybrid_token`；*TACT-KV*（`R2-NEURIPS-153041`）作用于 KV Cache，输出归 `compressed_kv`，空间结构为 `frequency_coordinates`。

### 第二层：Information Selection / Decision（凭什么选、依赖什么条件）

| 轴 | 取值 | 全部方法 (379) | 狭义 01–06 (196) | 07 输入获取 (183) | Core 方法 (193) | 密度判断 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **判断信号（多选）** | `query_relevance` | 208 (54.9%) | 65 (33.2%) | 143 | 91 | 广义最热 |
| `importance_signal` | `learned_score` | 195 (51.5%) | **89 (45.4%)** | 106 | 86 | 狭义第一 |
| | `attention` | 98 (25.9%) | **87 (44.4%)** | 11 | 73 | 狭义经典红海 |
| | `task_loss_utility` | 188 (49.6%) | **83 (42.3%)** | 105 | 73 | 多伴随端到端/RL |
| | `similarity_redundancy` | 92 (24.3%) | **75 (38.3%)** | 17 | 74 | 狭义次红海 |
| | `fixed_rule` | 97 (25.6%) | 58 (29.6%) | 39 | 55 | 多作组件之一 |
| | `diversity_coverage` | 54 (14.2%) | 41 (20.9%) | 13 | 44 | 中等偏热 |
| | `uncertainty_difficulty` | 63 (16.6%) | **12 (6.1%)** | 51 | 17 | **07 桶热，狭义极冷** |
| | `energy_frequency` | **7 (1.8%)** | **5 (2.6%)** | 2 | 7 | **全库最冷信号** |
| **条件依赖** | `query_conditioned` | 144 (38.0%) | 59 (30.1%) | 85 | 77 | 广义第一 |
| `conditioning` | `history_conditioned` | 111 (29.3%) | 30 (15.3%) | 81 | 33 | 07 桶热（多轮搜索），狭义偏视频/解码 |
| | `image_conditioned` | 102 (26.9%) | **89 (45.4%)** | 13 | 71 | **狭义第一（结构反转）** |
| | `task_conditioned` | **17 (4.5%)** | **14 (7.1%)** | 3 | 8 | 稀疏 |
| | `fixed_rule` | **5 (1.3%)** | **4 (2.0%)** | 1 | 4 | 极少 |

### 第三层：Training / Parameterization（参数化、训练需求、决策形式）

| 轴 | 取值 | 全部方法 (379) | 狭义 01–06 (196) | 07 输入获取 (183) | Core 方法 (193) | 密度判断 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **参数化** | `parameter_free` | 152 (40.1%) | **87 (44.4%)** | 65 | 94 | 狭义第一 |
| `parameterization` | `lightweight_learnable` | 89 (23.5%) | 66 (33.7%) | 23 | 52 | 狭义第二 |
| | `heavy_learnable` | 137 (36.1%) | 42 (21.4%) | 95 | 46 | 07 桶主力 |
| **训练需求** | `training_free` | 119 (31.4%) | **64 (32.7%)** | 55 | 75 | 狭义双峰之一 |
| `training_requirement` | `compressor_training` | 79 (20.8%) | **55 (28.1%)** | 24 | 42 | 狭义双峰之二 |
| | `end_to_end_finetuning` | 51 (13.5%) | **42 (21.4%)** | 9 | 28 | 重训主力 |
| | `rl_or_post_training` | 86 (22.7%) | **8 (4.1%)** | **78** | 24 | **07 桶大爆发，狭义极稀疏** |
| | `mixed_modes` | 28 (7.4%) | 14 (7.1%) | 14 | 13 | 同时报多模式 |
| | `calibration_only` | **14 (3.7%)** | **11 (5.6%)** | 3 | 9 | **极稀疏轻适配区** |
| | `projector_only_tuning` | **2 (0.5%)** | **2 (1.0%)** | 0 | 2 | **几乎空白** |
| **决策形式** | `adaptive_routing` | 161 (42.5%) | **7 (3.6%)** | **154** | 40 | 07 桶垄断 |
| `decision_form` | `hard_selection` | 108 (28.5%) | **82 (41.8%)** | 26 | 75 | 狭义绝对主导 |
| | `soft_aggregation` | 51 (13.5%) | 51 (26.0%) | 0 | 28 | 重采样/池化主力 |
| | `hybrid` | 44 (11.6%) | 42 (21.4%) | 2 | 37 | 中等 |
| | `sparse_aggregation` | **10 (2.6%)** | **10 (5.1%)** | 0 | 9 | 稀疏 |
| | `structured_truncation` | **4 (1.1%)** | **4 (2.0%)** | 0 | 3 | **全库最冷** |

### 第四与第五层：Budget Control / System Efficiency / Task Coverage

| 轴 | 取值 | 全部方法 (379) | 狭义 01–06 (196) | 07 输入获取 (183) | Core 方法 (193) | 密度判断 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **预算策略** | `fixed_k` | 107 (28.2%) | **86 (43.9%)** | 21 | 67 | 狭义绝对主导 |
| `budget_strategy` | `stage_wise_allocation` | 62 (16.4%) | **53 (27.0%)** | 9 | 53 | 狭义第二 |
| | `input_adaptive_k` | 39 (10.3%) | 22 (11.2%) | 17 | 24 | 狭义偏少 |
| | `region_adaptive` | 61 (16.1%) | **12 (6.1%)** | 49 | 24 | 07 桶多，狭义少 |
| | `multi_scale_allocation` | **16 (4.2%)** | **10 (5.1%)** | 6 | 10 | **两阵营均稀疏** |
| | `query_adaptive_k` | 86 (22.7%) | **5 (2.6%)** | **81** | 14 | **07 桶热，狭义极冷** |
| **跨问复用** | `query_reusable` | 99 (26.1%) | **81 (41.3%)** | 18 | 66 | 狭义多为 `image_conditioned` |
| `reusability` | `non_reusable_query_dependent` | 110 (29.0%) | 57 (29.1%) | 53 | 54 | 换问需重算 |
| | `partially_cacheable` | 159 (42.0%) | 48 (24.5%) | 111 | 64 | 狭义多为视频/VLA/解码，纯单图多轮稀缺 |
| **成本范围（多选）** | `llm_prefill` | 270 (71.2%) | **158 (80.6%)** | 112 | 170 | 绝对主流 |
| `cost_scope` | `compressor_overhead` | 286 (75.5%) | **151 (77.0%)** | 135 | 150 | 普遍提及（但常缺实测） |
| | `training_cost` | 182 (48.0%) | 95 (48.5%) | 87 | 79 | 训练类关注 |
| | `encoder_compute` | 190 (50.1%) | 41 (20.9%) | **149** | 67 | 狭义较少触及前端 |
| | `decode_latency` | 68 (17.9%) | **45 (23.0%)** | 23 | 39 | 严重偏少 |
| | `kv_cache_memory` | 44 (11.6%) | **41 (20.9%)** | 3 | 39 | 严重偏少 |
| | `throughput_batch` | **21 (5.5%)** | **18 (9.2%)** | 3 | 18 | **系统账最稀缺指标** |
| **任务覆盖（多选）** | `General-VQA` | 175 (46.2%) | 107 (54.6%) | 68 | 101 | 狭义默认主战场 |
| `task_coverage` | `Grounding-Spatial` | 192 (50.7%) | 74 (37.8%) | 118 | 73 | 07 桶主战场 |
| | `Video` | 132 (34.8%) | 87 (44.4%) | 45 | 98 | 狭义高占比 |
| | `OCR-Document` | 127 (33.5%) | 73 (37.2%) | 54 | 78 | 痛点任务 |
| | `Reasoning-Math` | 79 (20.8%) | 44 (22.4%) | 35 | 41 | 偏少 |
| | `Medical-3D-Embodied` | 72 (19.0%) | 37 (18.9%) | 35 | 28 | 垂类分散 |

---

## 三、5 组核心跨轴交叉格局：红海、真洼地与伪空白

### 格局 1：`算子 × 位置 × 训练`——两个超级红海与三个结构空心
在全部 379 篇方法中，前 6 大三轴组合就吃掉了近半壁江山：
- **红海 ①（输入侧 Agentic 浪潮）**：`07 输入获取 × input_preprocessing × rl_or_post_training`（**78 篇**）与 `× training_free`（**54 篇**）。
- **红海 ②（狭义免训练硬剪枝）**：`01 剪枝 × training_free` 共 **46 篇**（占狭义免训练 64 篇的 **71.9%**），主要落在 `llm_layers`（14）、`post_projector`（11）、`kv_cache`（7）、`multi_stage`（6）、`pre_projector`（5）。
- **结构空心**：
  - **轻适配断层**：狭义里要么彻底免训练（64 篇），要么重训模块/端到端（97 篇），`calibration_only`（11 篇）与 `projector_only_tuning`（2 篇）极度空心；上游位置（`vision_encoder / pre_projector / projector`）叠加轻适配更是**仅 1 篇**（*MAPD*）。
  - **上游早压 × 免训练极稀缺**：`vision_encoder × training_free` 仅 **1 篇**（*ASAP*），`pre_projector × training_free` 仅 **6 篇**。
  - **Token 级 × RL 断层**：狭义 `rl_or_post_training` 仅 **8 篇**，与输入获取的 78 篇相差近一个数量级。
- **辨别伪空白**：`04 潜变量重采样 × training_free = 0 篇`，因为随机初始化的 latent query 不训无法读出语义，属于结构约束而非研究机会。

### 格局 2：`条件依赖 × 预算策略`——“知道问题，却仍给死预算”
在 07 桶中，“看问题决定读多少”已成标配（`query_adaptive_k` 81 篇、`region_adaptive` 49 篇）。但在狭义 196 篇中出现明显断层：
- **59 篇 `query_conditioned` 中，27 篇仍用 `fixed_k`、18 篇用 `stage_wise`，真正做到 `query_adaptive_k` 的仅 3 篇**（*DocPrune*、*Photon*、*To Sink or Not to Sink*，且全部是 `raw_patch_subset`）。
- **89 篇 `image_conditioned` 中，41 篇用 `fixed_k`**，仅 15 篇做 `input_adaptive_k`、4 篇做 `multi_scale_allocation`。
- 这与 `uncertainty_difficulty` 在狭义中仅 12 篇高度吻合：特征级压缩普遍缺可靠的“预算停止/分配判据”。

### 格局 3：`条件依赖 × 复用性`——多轮复用在纯单图场景严重缺口
- 狭义 59 篇 `query_conditioned` 中，**38 篇不可跨问复用**（换问即重算），仅 **21 篇达到 `partially_cacheable`**。
- 进一步筛到 `image-only` 狭义（93 篇），`(query/history) × partially_cacheable` 只有 **15 篇**，且拆开原卡后发现多数是具身 VLA（*ConsisVLA-4D*、*SP-VLA* 等）、病理（*Act Like a Pathologist*）、单轮两阶段剪枝（*DocPrune*、*Nüwa*）或单回答内解码调度（*VisionPulse*），**真正评测“同一张图多轮异问摊销成本”的工作极少**。

### 格局 4：`输出表示 / 空间结构 × 训练 / 任务`——留原 Patch 内卷，“换表示”稀缺
- 狭义 59 篇 `raw_patch_subset` 中有 58 篇维持 `irregular_patch_subset`，靠免训练（30）或校准（8）即可直接插入冻结 LLM，因此最卷。
- 一旦改变输出表示，几乎立即被迫重训：`latent_query_token`（40 篇中 0 篇免训练）、`coarse_spatial_token`（16 篇中仅 2 篇免训练，且全是视频）。
- `regular_coarse_grid × (OCR-Document / Grounding-Spatial) × (training_free / calibration_only)` 在 2026 四会切片中为 **0 / 196 篇**。
- `05 变换编码` 仅 5 篇，其中 **3 篇实际在做 KV Cache 压缩**（*AttentionPack*、*TACT-KV*、*TriAxialKV*），仅 2 篇触及视觉特征/输入（*GaussianVision*、*PADL*），另 2 篇归入 `06-hybrid`（*Braco*、*FreshMem*）。

### 格局 5：`位置 / 算子 × 成本口径`——名义 Token 账拥挤，端到端系统账空心
- 狭义 196 篇中 **80.6%（158 篇）谈 `llm_prefill`**，但只有 **23.0%（45 篇）测 `decode_latency`**、**20.9%（41 篇）核 `kv_cache_memory`**、**9.2%（18 篇）报 `throughput_batch`**。
- 面向 `OCR-Document` 的图像合并/池化/混合方法里，同时报告 `decode_latency` 或 `throughput_batch` 的仅 **7 / 152 篇**。

---

## 四、结合 `MLLM` 历史记录的 4 条关键纠偏（防误判冷热）

1. **训练/适配足以直接翻转算子排名（`primary-paper`）**：
   - *LLaVolta*（[p.8 Table 3](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/efficiency/Compression-Information-and-Utilization.md#L90)）：同一 LLaVA-1.5-7B、各层累计 3,312 visual tokens 下，免训练推理时 FastV（54.9）> 一维平均池化（53.0）；改为带压缩训练后，一维平均池化（60.4）反超 FastV（57.0）。
   - *Matryoshka*（[p.10 Table 11](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/efficiency/Compression-Information-and-Utilization.md#L98)）：每图块压到 1 token 时，更新 vs 冻结 LLM 的 TextVQA 相差 **19.20 分**（38.92 vs 19.72）；而在 576 token 时仅差 1.97 分。**不能拿免训练排行榜否定池化/频域算子，也不能把重训后的分数归功于算子本身**。
2. **同一名义 Token 数掩盖了位置、跨层均值与真实延迟反转（`Q8` & `Q4`）**：
   - *VisionTrim*（[Q8.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q8.md#L7)）：同样名义 64 token，视觉阶段 / 语言阶段 / 双阶段的 KV 占用分别为 25.4 / 43.5 / 30.2 MB；*VScan* 的“64 token”实为前 16 层 96 + 后 16 层 32 的均值；*LLaVA-Mini* 同样暴露 1 个显式 token，却可通过 0–4 层预融合让文本提前看完完整视觉序列（FLOPs 从 0.96T 升至 1.96T）。
   - *PAA-Bench*（[Q8.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q8.md#L9)）：在 LLaVA-1.5-7B / MMBench-EN 上按质量门槛取最快端到端加速，95% 阈值时 SparseVLM（1.74×）> DivPrune（1.53×），90% 阈值时反转为 DivPrune（1.95×，49 tokens）> SparseVLM（1.83×，4 tokens）——**保留更少 token 的一方反而更慢**。
   - *TACT-KV*（[Q4.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q4.md#L9)）：名义位率不含 metadata，且相对 BF16 的决策翻转率不能推出真实标签 AUROC。
3. **表观拥挤区底下仍缺少严格可比基线（`strict-comparability` & `image-comparison`）**：
   - I0–I3 的 GQA/128 与 MMBench/192 两个试点回查 9 篇热门剪枝论文，**严格跨论文可比组数量为 0**（[strict-comparability.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/strict-comparability.md)）。
   - 07 桶虽有 183 篇，但内部极异质（从免训练选页到 64 GPU 的 GUI RL Agent），且 *LensVLM*（[image-comparison.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/image-comparison.md#L28)）证明主动 zoom 在 5× 短上下文下反而比全图更慢（1.81s vs 1.44s），到 15× 长上下文才反超（2.83s vs 3.62s）。
4. **合并/补偿与诊断角色不能无条件外推（`Q9` & `EmbedLens`）**：
   - [Q9.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q9.md#L10)：*RESTORE* 加入 *VisPruner* 后在 64 档的 OCRBench 反而从 **287 降至 273**，说明“把被删信息合并回来”并不稳定改善 OCR。
   - *EmbedLens*（[Visual-Token-Compression.md](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/efficiency/Visual-Token-Compression.md#L147)）：LLaVA-1.5-7B 上观察到的 Sink/Dead/Alive 角色聚类，在补充材料 §C.1 所测的 **Qwen2.5-VL / InternVL3 / Qwen3-VL** 上并未复现同样聚类，机制假设必须跨现代原生分辨率底座复验。

---

## 五、理论合理性审计（Plausibility Audit）：从“按数量找空”转向“按机理排雷”

> **修订说明（保留纠错链）**：初版 §五曾沿 `0/196`、`1/196`、`3/196` 等低计数格子挑选出 A–F 六个方向，犯了“虽口头提示人少≠空白、落笔仍按稀疏度挑题”的偏差。本轮对 8 篇核心 2026 原文 PDF（*ASAP*、*PADL*、*To Sink or Not to Sink*、*Sparsity Forcing*、*TPRL*、*InfoFlow KV*、*ViCO*、*LensVLM*）及 `MLLM` 精读笔记（*Matryoshka*、*Rescuing Your Pruning*、*Braco*、[Resource-Ledger.md](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/efficiency/Resource-Ledger.md)）逐项回查机理后，**排雷 4 类高危“低计数陷阱”**，并补回此前因“人多”或“单轴不显眼”而漏掉的 2 组高理论可信度方向。

### 5.1 经原文机理核查暴露的 4 类“低计数陷阱 / 伪命题”

| 被排查的低计数构想 | 为什么看起来诱人（计数） | 原文机理与系统物理反证（`primary-paper`） | 理论合理性定性 |
| --- | --- | --- | --- |
| **陷阱 1：冻结 LLM + `calibration / projector_only` 救回极端压缩的非原 Patch + OCR**（原方向 A） | 上游×轻适配 `1/196`；粗网格×OCR×免训/校准 `0/196` | 1. *Matryoshka*（[p.10 Table 11](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/papers/efficiency/context-compression/Matryoshka-Multimodal-Models.md#L22)）：9 token/网格时冻结 vs 解冻 LLM 的 TextVQA 相差 **15.82 分**（36.15 vs 51.97），1 token/网格相差 **19.20 分**（19.72 vs 38.92）。<br>2. *ViCO*（`R2-NEURIPS-150712` PDF p.7 Table 3）：InternVL3.5-8B 不经一致性训练直接用双率 MLP 路由（`Vanilla + ViR`），DocVQA 从 **91.3 暴跌至 57.9（−33.4 分）**。<br>3. *PADL*（`R2-NEURIPS-154548` PDF p.22 App. E.2–E.3 Table 8）：免调适配器的 `PADL` 实际做的是**特征维压缩+重建**而非缩短 token 序列（且字典编码耗 +1.973T FLOPs）；真正缩短前缀的 `PADL+` 仍须在指令数据上训练 38.05M 适配器。<br>**根因**：剧烈改变 token 组织后，失效的不只是接口线性分布，更是 LLM 内部位置编码（RoPE）与注意力头的读取模式；低通池化丢失的笔画也无法靠校准无中生有。 | **高压缩比下近伪乐观**；仅可降级为“中低压缩（2×–4×）相变边界诊断” |
| **陷阱 2：对常规单图（~576 token）做多轮可缓存主干 + 按问增量检索**（原方向 C 的单图口径） | 单图狭义 `partially_cacheable` 多轮摊销近空 | 1. **Prefix Caching 算术**：vLLM / SGLang 自动前缀缓存已将常规单图在第 2 轮起的编码与视觉 prefill 摊销为 **0**。<br>2. **KV 带宽算术**：7B/8B GQA 模型（以 28 层、4 KV 头、$d_h=128$、BF16 计）每 token KV 约 57 KB；单张 576-token 图的全量 KV 仅 **~32 MB**，A100/H100 显存带宽下每解码步读取仅 **~0.015 ms**。在此体量上引入跨问检索、缓存管理与 RoPE 重建，**系统开销反超直接读全量 KV**。<br>3. *InfoFlow KV*（`R2-ICML-61648` PDF p.2）亦明确限定：仅适用于长上下文多块复用，*“not intended to replace exact full-context prefilling when the latter is already sufficiently cheap”*。 | **常规单图下是系统伪命题**；必须将场景上移至 **$10^4$+ token 多页文档 / 多图 RAG / 高并发显存受限场景** 才成立 |
| **陷阱 3：在现代原生分辨率 ViT 内部用注意力图做免训练散点剪枝并保住 OCR**（原方向 D 的免训散点口径） | `vision_encoder × training_free` 仅 `1/196`（*ASAP*） | 1. **架构冲突**：*ASAP*（`R2-NEURIPS-151159` PDF p.4 Eqs. 2–3）需逐层实例化 $N\times N$ 注意力矩阵连乘 $P^{(t)}=\tilde{A}_1\cdots\tilde{A}_t$ 并依赖 `[CLS]` 锚点——既**不兼容 FlashAttention**，也直接冲突 Qwen2.5-VL / Qwen3-VL / SigLIP 的**无 `[CLS]`、局部窗口注意力与 `2×2` 空间 Merger 规整块要求**。<br>2. **OCR 失效**：*ASAP* 自身 §4.6（PDF p.10）在 10k VQAv2 成对核查中报告文本/OCR 掉 **−6.1 分**、颜色掉 **−5.7 分**；在前景密集/满页文字图上，“注意力汇点必落在无信息背景”的前提直接崩塌。 | **散点注意力早压撞架构与 OCR 双硬墙**；须改为**窗口/图块/Merger 粒度的结构化早压** |
| **陷阱 4：用 RL 直接训练外部策略网络预测高维逐 Token 二值掩码**（原方向 E 中 *TPRL* 路线） | 狭义 `RL × 自适应预算` 仅 `3/196` | *TPRL*（`R2-NEURIPS-153958` PDF pp.4–9）试图把 576+ 个 token 的逐点删留建模成 MDP，立刻遭遇高维动作空间与信用分配方差灾难：被迫先训自编码器将 1024 维压到 64 维，再用 VisPruner 生成 **50,000 条示范轨迹做 BCE 模仿预训练**，再跑上限仅 3 步的 PPO，推理时又退化为单次静态阈值 $\tau$，主表 192* 行仍叠加 LLM 微调。反观同在 3 篇中的 *Sparsity Forcing*（`R2-ICLR-10008099`）完全不学逐点策略网络，而是用多预算 GRPO 反向重塑 MLLM 自身注意力稀疏性，在 Qwen2.5-VL-7B 24.7% token 下保住 **OCRBench 847 vs 845**。 | **高维掩码策略网络范式脆弱**；RL 路线须严格聚焦 **Sparsity Forcing 反向塑形范式**，而非外部逐点 RL 掩码器 |

### 5.2 纠偏映射表（原 A–F → 修正后体系）

| 原方向 | 机理审计处置 | 修正去向 |
| --- | --- | --- |
| 原 A（轻适配救高压缩非原 Patch） | **降级并收窄** | 移出主推；仅保留为中低压缩比（2×–4×）的“分布偏移 vs LLM 失配”诊断问题（§6.3） |
| 原 B（特征级双通路 × 动态预算） | **拆分重构** | 放弃前置单阶段硬猜 `query_adaptive_k`（先有鸡还是先有蛋）；“按需动态预算”并入**新方向 1**；“按 ViT 通道组分配频带”保留为独立诊断假说（§6.3） |
| 原 C（单图多轮缓存摊销） | **场景上移重写** | 否定常规单图立论，重定界至 **$10^4$+ token 多页文档 / 多图 RAG / 高并发显存受限场景**（**方向 4**） |
| 原 D（ViT 内免训散点早压） | **算子范式重写** | 放弃散点注意力早压，改为**高分辨率（1M+ 像素）原生 ViT 的块/窗口/Merger 粒度结构化早压**（**方向 6**） |
| 原 E（Token 级 RL） | **砍弱留强并升级** | 明确排除 *TPRL* 掩码策略网络，聚焦 **Sparsity Forcing 范式 × 真实可释放 KV/Prefill 算子 × LoRA 低成本化**（**方向 2**） |
| 原 F（回填/变换补偿 × 逐题归因） | **聚焦机制修复** | 避免与 `08` 桶 94 篇纯跑分审计撞车，收紧为**消除合并/回填导致 OCR 退化的无干扰槽 + RoPE 修复**（**方向 5**） |
| **新增（原漏检 ①）** | **打破 07 桶与 01–06 桶双孤岛** | **方向 1（第一梯队）**：特征级粗压缩 × 按需特征空间展开（免重跑 ViT） |
| **新增（原漏检 ②）** | **顺应 2026 旗舰混合骨干演进** | **方向 3（第一梯队）**：Linear-Attention/GDN + Full-Attention / MLA 异构层视觉压缩 |

---

## 六、经机理评估后推荐的 6 组高合理性交叉方向（二维 / 三维）

以下排序依据是**理论可信度（信息论 + 架构兼容性 + 系统物理）× 现有范式留下的明确短板**，不再以“2026 四会篇数最少”为优先标准。

### 第一梯队：理论机理最扎实、直击 2026 核心范式张力

#### 方向 1（3-way，打破拥挤双孤岛）｜特征级粗压缩（01–06）× 按需局部展开（07）× 免 ViT 重编码的分层特征记忆 `【已搁置｜2026-11-29】`

> **实测立项结论（2026-11-29 主动止损）**：经完整 Tier 1 文献与查新审计（[归档日志](../../topics/archive/coarse-to-fine-feature-expansion/history/decisions.md) · [文献版图](../../topics/archive/coarse-to-fine-feature-expansion/literature/LITERATURE.md) · [查新裁决](../../topics/archive/coarse-to-fine-feature-expansion/IDEAS.md)），该方向在 **2026 年 10–11 月 arXiv 密集井喷**（*Foveated Compression*、*Glance-ETD*、*ViMoD*、*ShelfKV*、*InCue*、*Editable Video Context v2* 等），2 条方法候选均判 `L2` 淘汰，仅剩 2 条 `L3` 窄归因诊断（`V=3.65 / 3.00`）。综合 CV 顶会方法门槛与首篇立项杠杆，已决定**搁置淘汰**，完整证据链留作后续反例参考。

- **交叉维度**：`01–06 特征级粗表示` × `07 按需高分回取（Coarse-to-Fine）` × `系统循环边界（避免重跑 ViT 与多轮工具解码）`
- **为什么理论上高度成立（Plausibility）**：
  - **两难夹逼的唯一解**：单向静态压缩在信息论上存在不可逆保真上限（*LensVLM* `R2-NEURIPS-151754` PDF p.2：压缩超阈值后小字像素物理上已不可辨认，压得再巧也读不出）；而 2026 最热的 183 篇 `07` 桶像素级裁图 Agent 每次触发工具都要走 `解码 bbox → 裁原图 → 重跑 ViT → 重做 prefill` 的重系统循环，导致 *LensVLM*（PDF p.7 Table 2 & App. B）在 5× 上下文下 Zoom 比直接读压缩图**更慢（1.81s vs 1.44s）且更低分（50.5% vs 51.2%）**。
  - **特征空间展开的优势**：只运行一次编码（或粗细双分辨率特征驻留），LLM 先读极短全局压缩特征，**仅在浅层不确定性/注意力指向可疑区域时，直接从缓存的特征金字塔取回对应局部高密特征注入上下文**——既打破单向压缩的 OCR 天花板，又免去“先有鸡还是先有蛋”的前置单阶段 `query_adaptive_k` 盲猜，还省掉像素重编码循环。
- **知识库密度与关键近邻（已核卡/原文）**：
  - 2026 全库同时横跨 `input_budget_coordination` 与 Token 级算子的仅 **16 / 379 篇**（多为视频/3D）；
  - 核心近邻：`R2-ICLR-10007812` [VGR](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/cards/03-pooling-aggregation/2026-ICLR_VGR__R2-ICLR-10007812.md)（ICLR，最接近该思想：AnyRes 2×2/4×4 池化 + 推理中按坐标从视觉记忆取回区域，但需**端到端全参微调 ViT + Adapter + LLM**，且仅测 `llm_prefill`）、`R2-NEURIPS-151754` [LensVLM](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/cards/07-input-acquisition/2026-NEURIPS_LensVLM__R2-NEURIPS-151754.md)（NeurIPS，像素/文本级工具展开）、`R2-CVPR-38799` [Seeing What Matters](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/cards/01-pruning-selection/2026-CVPR_Seeing-What-Matters__R2-CVPR-38799.md)（CVPR，免训练细节回看）。
- **核心可证伪问题**：
  - 相比全参重训的 *VGR* 与重跑 ViT 的像素级 Zoom Agent，能否用**冻结视觉编码器 + 轻量触发器/LoRA** 实现“全局粗特征扫描 → 按需特征金字塔局部扩容”，在 2×–15× 跨度内同时在准确率与真实端到端延迟上形成帕累托支配？
- **必守防线**：完整计入特征缓存显存、触发判断耗时与展开后的二次 prefill 耗时；必须把**简单单图与密集文档/高分辨率图分段报告**，显式画出相对全图与像素 Zoom 的延迟交叉点。

---

#### 方向 2（3-way，精准分清 RL 范式）｜多预算 GRPO 反向塑形（*Sparsity Forcing* 范式）× 真实释放 KV/Prefill 的硬件友好算子 × 低成本适配

- **交叉维度**：`Training (On-policy 多预算 GRPO)` × `Operator/System (物理 KV 驱逐 / 块稀疏 / 入口缩减)` × `Training Cost (LoRA / 局部层适配)`
- **为什么理论上高度成立（Plausibility）**：
  - *Sparsity Forcing*（`R2-ICLR-10008099` PDF pp.4–9）在理论上优雅绕开了高维掩码 RL 的信用分配难题：不学逐 token 掩码网络，而是用**单一连续标量阈值 $p_n \sim U(0.94, 0.975)$** 在同组 rollout 中对比不同稀疏度下的正确率，通过 GRPO 直接**把 MLLM 自身注意力“训尖”**——实测在 **Qwen2.5-VL-7B** 上把参与计算的视觉 token 从 79.5% 压到 **24.7%**，同时 **OCRBench 847 vs 845（Full）、TextVQA 82.6 vs 82.9、Avg 73.6 vs 73.8**（PDF p.6 Table 1），且作者在 p.9 给出清晰理论解释：最优稀疏前沿随训练漂移（non-stationary），故 on-policy GRPO 天然优于静态 SFT/DPO。
  - **留下的两大明牌硬缺口（原文自陈）**：① PDF p.5 明确承认工程上**仍保留完整 KV 缓存**（只省 decode 读取，不省 KV 显存占用与 prefill 注意力打分）；② PDF p.6 报告 Qwen2.5-VL-7B 训了 **883 A100 GPU·h**（全参数 GRPO），学术界与常规团队门槛极高；③ PDF p.9 Limitations 明确指出尚未推广到硬件感知目标（真实延迟/显存）与块/层/混合算子。
- **知识库密度与关键近邻（已核卡/原文）**：
  - 2026 狭义 Token 级 RL 共 **8 / 196 篇**，采用“多预算 GRPO 反向重塑模型自身稀疏性”的仅 **`R2-ICLR-10008099` [Sparsity Forcing](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/cards/01-pruning-selection/2026-ICLR_Sparsity-Forcing__R2-ICLR-10008099.md)** 1 篇；另 1 篇 `R2-NEURIPS-153958` [TPRL](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/cards/01-pruning-selection/2026-NEURIPS_TPRL__R2-NEURIPS-153958.md) 走外部掩码策略网络，已证明范式笨重。
- **核心可证伪问题**：
  - 将 *Sparsity Forcing* 的多预算 GRPO 塑形目标从“保留全量 KV 的解码稀疏读取（ZipVL）”替换为**真正物理丢弃/块稀疏（Block-sparse / 逐层 KV 物理驱逐 / Pre-projector 混合算子）**，并只更新 **LoRA / 关键注意力投影层**，能否用不到 1/10 的训练算力在 Qwen2.5-VL / Qwen3-VL 上保住 OCR 精度，同时真正切掉 prefill 延迟与 KV 显存？
- **必守防线**：必须设立**等训练数据暴露的 CAPT/SFT 压缩感知后训练对照**（接续 [Rescuing-Your-Pruning.md](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/papers/efficiency/context-compression/Rescuing-Your-Pruning.md)），验证收益究竟来自多预算 GRPO 探索还是单纯来自后训练数据曝光；严防缩短输出长度造成的奖励黑客。

---

#### 方向 3（3-way，架构代际迁移）｜现代混合骨干（Linear-Attention/GDN + Full-Attention / MLA）× 异构层视觉压缩 × 原生高分辨率

- **交叉维度**：`Host Architecture (Linear/SSM + Full Attention Hybrid 或 MLA)` × `Layer-Heterogeneous Operator (线性层状态写入控制 vs 全注意力层 KV 稀疏)` × `High-Res / Long-Context`
- **为什么理论上高度成立（Plausibility）**：
  - [Resource-Ledger.md](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/efficiency/Resource-Ledger.md#L60-L78) 已固定 2026 旗舰骨干的真实架构事实：**Qwen-3.5 为 45 层 Linear Attention (GDN) + 15 层 Full Attention（3:1 混合）**；**DeepSeek-VL2 采用 MLA 低秩 KV**；**DeepSeek-V4.1 采用 20 层 Causal Encoder + 共享 FP4 Global KV + 局部 SWA 128**。
  - 这从底层改写了 VTC 的代价函数与假设：
    1. 在占 75% 深度的线性注意力/状态空间层中，**既没有 $O(N^2)$ 注意力矩阵可供 FastV/SparseVLM 打分，也不存在随 $N$ 线性增长的 KV 显存**（KV 账本只集中在 25% 的 Full-Attention 层！）；
    2. 线性层的真正瓶颈从“二次注意力爆炸”变成了**固定容量递归状态的“视觉信息覆写 / 高密度区域表征偏移”**（*DTP* 用 Mamba 步长 $\Delta$ 筛视觉 token、*HEED* 用邻域密度加权减轻混合 Mamba 视觉表征偏移，已给出初步机理信号）。
  - 逃离 LLaVA-1.5-7B 纯 MHA 红海（19/19 粗组全挤在 LLaVA-1.5），直面下一代开源旗舰骨干的真实结构矛盾。
- **知识库密度与关键近邻（已核卡）**：
  - 2026 四会 473 篇中仅 **7 篇**涉及 Mamba / Linear Attention / GDN 混合架构，与视觉压缩直接相关的仅 4 篇：`R2-NEURIPS-149028` [InfiniteVL](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/cards/06-hybrid/2026-NEURIPS_InfiniteVL__R2-NEURIPS-149028.md)（NeurIPS，GDN + 全注意力块检索，需从头/端到端训练）、`R2-CVPR-39524` [TimeViper](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/cards/06-hybrid/2026-CVPR_TimeViper__R2-CVPR-39524.md)（CVPR，混合 Mamba-Transformer 长视频压缩）、`R2-ICLR-10006860` [DTP](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/cards/01-pruning-selection/2026-ICLR_DTP__R2-ICLR-10006860.md)（ICLR，纯 Mamba 步长 $\Delta$ 两阶段剪枝）、`R2-NEURIPS-150667` [HEED](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/cards/08-analysis-benchmark/2026-NEURIPS_HEED__R2-NEURIPS-150667.md)（NeurIPS，混合模型蒸馏视觉残差对齐）。
- **核心可证伪问题**：
  - 在 3:1 混合线性/全注意力 VLM（如 Qwen3.5 系列开源权重）中，**按层类型分化压缩策略**——在线性层依据状态写入门控/步长（$\Delta$/decay）过滤低信息冗余 token 以减少状态污染，在少数全注意力层做跨层共享或精确 KV 驱逐——能否在推理免训练或轻校准条件下，同时改善长视觉上下文的**状态保持质量（防细节被冲刷）与全注意力层显存/延迟**？
- **必守防线**：严格按 [Resource-Ledger.md](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/efficiency/Resource-Ledger.md) 拆清 Linear 层前向耗时、Full-Attention 层 KV 字节与跨层通信，绝不能拿纯 MHA 的 $2LNh_{kv}d_hb$ 公式虚算混合模型的显存节省。

---

### 第二梯队：机理成立，但须严格限定适用场景或收窄研究切口

#### 方向 4（3-way，限定 $10^4$+ token / 高并发场景）｜多页文档 / 多图 RAG × 兼容 Prefix Caching 的持久化分层缓存 + 按问取回 / RoPE 重建 × 显存与搬运实账

- **交叉维度**：`High-Context Regime (多页文档 / 多图 RAG / 持续 Agent，$10^4$+ 视觉 token)` × `Prefix-Cache-Compatible Persistent Backbone + Query-Driven KV Retrieval/Recompute` × `KV HBM + PCIe 搬运 + 多轮摊销实账`
- **为什么修正后才成立（对比原 C）**：
  - 放弃“常规 576-token 单图多轮摊销”（算术上不成立）；在 **$10^4$–$10^5$ 视觉 token（0.6–6 GB KV/会话）的多页 PDF / 多图集 / 高并发服务**下，全量驻留 HBM 会直接打爆并发 Batch，而传统 `query_conditioned` 前置剪枝（如 CDPruner / QueCC）会在第 0 层破坏序列前缀、导致 Prefix Caching 完全失效。
  - 同时，*InfoFlow KV*（`R2-ICML-61648` PDF pp.4–5）揭示了独立预填分块后的 **RoPE 几何错位**问题，而 `Q1` 揭示了 *ReToken*（`R2-NEURIPS-155661`）在跨问取回时**尚未厘清直接读取 vs 间接上下文暴露及主机→GPU 搬运字节**。
- **核心可证伪问题**：
  - 在多页文档/多图多轮异问场景下，设计**与 Prefix Caching 兼容的分层持久化视觉缓存（低占用常驻摘要 KV + 主机侧分层原始视觉特征/KV）**，按问题以一致 RoPE 几何只取回/局部重算少量关键页或关键块，能否在固定 GPU 显存上限（支持高并发）下，同时超越“全量卸载重算”与“破坏缓存的前置问题剪枝”？
- **必守防线**：严格执行 [Q1.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q1.md) 与 [Q3.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q3.md) 协议——隔离首问直接读取与检索趟/历史答案的间接暴露；把 CPU→GPU PCIe 传输时间、主机驻留字节与多轮摊销拐点（$N=1,3,5,10$ 轮）全部如实入账。

---

#### 方向 5（3-way，机制与局部结构修复）｜无干扰信息回填 + 位置保持（RoPE）× OCR / 计数逐题正负翻转归因 × 同实测延迟对齐

- **交叉维度**：`Operator (非干扰回填 / 摘要槽分离 + RoPE 位置保持)` × `Attribution (OCR / 计数逐题错→对与对→错)` × `System Cost (等实测墙钟延迟与 KV 字节)`
- **为什么机理成立（Plausibility）**：
  - `Q9` 记录了直接的实证矛盾：*VisionTrim*（`R2-ICLR-10011500`）腾出 16 槽放文本引导聚合后 TextVQA 从 52.6 升至 56.0；但 *RESTORE*（`R2-ICML-64093`）把合并+校正加到 *VisPruner* 后，OCRBench 反而从 **287 跌至 273**（且比原压缩基线略慢）。同时 *PPE*（`R2-ICLR-10009775`）证明合并后若不修补位置编码，空间身份会坍塌。
  - **可检验的底层假说**：简单加权回填原槽会在高维特征空间引入**语义叠加干扰（feature superposition）**并污染原 patch 的精确位置身份（OCR 字符顺序和物体计数对叠加与位置极其敏感），导致“救回少数全局题，却弄坏一批原本答对的精细 OCR/计数题”。
- **核心可证伪问题**：
  - 固定现代原生分辨率底座、共同核心原 token 与**同一实测墙钟延迟**，通过成对逐题转移矩阵（双对 / 双错 / 救回 / 退化）拆清回填退化的真实诱因（特征叠加 vs RoPE 丢失 vs 文本漂移），并验证**正交/残差隔离的补偿槽 + 精确位置编码保留**能否只保留救回收益、消除对→错退化？
- **必守防线**：不做泛泛基准刷榜（避开与 `08` 桶 94 篇及 *PAA-Bench* / *UniPruneBench* 撞车）；必须以成对逐题转移分母为核心指标（`AGENTS.md §7 #8`），并核查 TextVQA 评测脚本是否混入外部 OCR 提示（见 [Q9.md](file:///c:/Users/ZENGZX/Desktop/MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q9.md#L8)）。

---

#### 方向 6（3-way，限定 1M+ 高像素的结构化早压）｜原生高分辨率 ViT × Window / Tile / 2×2 Merger 粒度结构化早压（FlashAttention 兼容）× 端到端 TTFT 账

- **交叉维度**：`Location (vision_encoder 结构化块粒度)` × `Hardware Compatibility (免提取注意力矩阵 / 兼容 FlashAttention 与 2×2 Merger)` × `High-Res TTFT (1M+ 像素)`
- **为什么修正后才成立（对比原 D）**：
  - *Rescuing Your Pruning*（[p.9–11 Table 3](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/papers/efficiency/context-compression/Rescuing-Your-Pruning.md#L26)）证实：**在 Qwen2.5-VL-7B 1.6M 像素下，把 LLM 压缩到 10% 使 LLM 快了 3.49×，但整机 TTFT 只快 1.54×（213→139 ms）**——受阿姆达尔定律支配，高分辨率下不砍 ViT 前端，后端剪枝已触及整机加速天花板！
  - 但 *ASAP*（`R2-NEURIPS-151159`）的反面教材说明，在现代原生分辨率 ViT 中做“基于全注意力矩阵的散点剪枝”行不通（无 `[CLS]`、窗口注意力、2×2 Merger、OCR 掉 6.1 分）。
  - 因此，唯一在硬件与架构上站得住脚的路径是**结构化块级早压**：以**窗口 / $2\times 2$ 宏块 / Tile**为不可拆分的空间原子，用**无需注意力矩阵的局部特征指标（如块内方差、浅层特征变化率、编解码残差或轻量块路由器）**提前跳过/低采样低熵背景块，同时完整保留文字/高熵块的空间网格与 Merger 对齐（近邻参考：`R2-NEURIPS-152879` *OneVision-Encoder*、`R2-ICLR-10009361` *Faster ViT with Adaptive Patches*、`R2-NEURIPS-150712` *ViCO*）。
- **核心可证伪问题**：
  - 在 Qwen2.5-VL / Qwen3-VL 1M–2M 像素高分辨率输入上，以窗口/$2\times 2$ 块为最小单位做 FlashAttention 兼容的结构化早压（允许极轻量块路由/局部微调），能否在不破坏 2D-RoPE 与 OCR 精度的前提下，突破单纯 LLM 剪枝的 1.5× TTFT 天花板？
- **必守防线**：在真实 FlashAttention / SDPA + Batch > 1 环境下测整机 TTFT（拆出 ViT、压缩器、Projector、Prefill 四段耗时），严禁拿理论 FLOPs 或单图 eager attention 替代真机测速。

---

### 6.3 降级保留的 2 条“诊断型 / 探索型”窄科学问题（暂不作主推方法）

1. **中低压缩比（2×–4×）非原 Patch 表示的“分布偏移 vs LLM 失配”相变边界**（原 A 收窄版）：在 576 → 256 / 144 / 64 / 16 阶梯上固定同一算子，对比 `0 步 / 统计校准 / 只训 Projector / LoRA / 全参`，用探针与准确率曲线标定冻结 LLM 何时彻底失效。适合做机制探索实验，不预设“轻适配必能救回极端压缩”。
2. **按 ViT 通道组分配频率预算（Channel-wise Frequency Budget）**（[Compression-Information-and-Utilization.md](file:///c:/Users/ZENGZX/Desktop/MLLM/wiki/efficiency/Compression-Information-and-Utilization.md#L110) 遗留假说）：先在开发集用频带遮蔽检验 ViT 通道是否真的分化为“低频全局通道 / 高频细节通道”，若无稳定分化则立即证伪止损；成本极低，适合作为前期快速试探。

---

## 七、修正后的决策矩阵（按理论可信度与研究杠杆排序）

| 梯队与方向 | 交叉阶数 | 理论可信度（Plausibility） | 核心突破点（解决什么真矛盾） | 算力与工程门槛 | 建议第一步核查（Tier 1 → Tier 2） |
| --- | :---: | :---: | --- | --- | --- |
| ~~**T1 · 方向 1：特征级粗压缩 × 特征空间按需展开**~~<br>*(已搁置，2026-11-29)* | 3-way | **高**（但已成红海） | 打破单向压缩 OCR 天花板，同时省掉 07 桶像素 Zoom 的重编码系统循环 | **中**（特征金字塔缓存 + 轻量触发/LoRA） | **已实测淘汰**：2026-10/11 arXiv 密集撞车，方法项判 `L2` 淘汰、仅剩 `L3` 窄诊断，见 [方向 1 归档](../../topics/archive/coarse-to-fine-feature-expansion/history/decisions.md) |
| **T1 · 方向 2：Sparsity Forcing 塑形 × 物理 KV/块稀疏 × LoRA** | 3-way | **高** | 保留 *Sparsity Forcing* 已证的 24.7% token 保 OCRBench 能力，补齐其“全量 KV 未释放 + 883 GPU·h”两大明牌短板 | **中–高**（GRPO/LoRA 训练 + 稀疏算子） | 精读 *Sparsity Forcing* 代码/细节与 *Rescuing Your Pruning*；先用小规模 LoRA + 块稀疏/物理驱逐验证是否仍能训尖注意力 |
| **T1 · 方向 3：混合线性/全注意力 & MLA 骨干 × 异构层压缩** | 3-way | **高** | 面向 Qwen3.5 / DeepSeek-VL2/V4.1 的真实代价函数：线性层防状态覆写 + 全注意力层省 KV | **中**（需熟悉 GDN/Mamba + 现代开源混合权重） | 精读 *InfiniteVL*、*DTP*、*TimeViper*、*HEED*；在开源混合模型上剖析线性层状态衰减与全注意力层 KV 占比 |
| **T2 · 方向 4：多页/多图 RAG × Prefix-Cache 持久化主干 + 按问取回** | 3-way | **中–高**（限 $10^4$+ token） | 解决高上下文/高并发下全量 KV 爆显存与前置问题剪枝击穿 Prefix Caching 的两难 | **中**（系统缓存 + RoPE 重建 + PCIe 实账） | 精读 *InfoFlow KV* 与 *ReToken* 完整协议，按 `Q1/Q3` 先设计无历史泄露的多页/多图跨问评测切分 |
| **T2 · 方向 5：无干扰回填 + RoPE 保持 × OCR 逐题归因** | 3-way | **中–高**（偏机制/局部修复） | 解释并消除 *RESTORE* OCRBench 反跌 14 分的叠加/位置退化，在等延迟下做高信噪比补偿 | **低**（推理主导，最快出扎实发现） | 沿 `Q9` 在 Qwen2.5-VL 上先跑“原槽回填 vs 摘要槽 vs PPE”成对逐题转移诊断，确认退化根因再设计修复 |
| **T2 · 方向 6：高分辨率原生 ViT × 块/窗口粒度结构化早压** | 3-way | **中–高**（限 1M+ 像素） | 突破高分辨率下 ViT 占 TTFT 主导的阿姆达尔瓶颈，规避 *ASAP* 散点剪枝的架构与 OCR 硬伤 | **中**（偏底层算子/FlashAttention 兼容） | 在 Qwen2.5-VL / Qwen3-VL 1M–2M 像素下实测四段 TTFT 拆账，先确认 ViT 占比后再定块级路由粒度 |

> **下一步建议**：如果你打算选定其中 1 个方向立项（例如从 **T1 的方向 1 / 2 / 3** 或 **低门槛快验证的方向 5** 切入），建议直接启动 `.agents/skills/vtc-literature-review-and-ideas`——先针对该方向做 **2023–2025 经典 + 2026 下半年最新 arXiv 预印本** 的全时间窗查新与核心原文精读，再推进到 `BASELINES.md` 协议锁定。
