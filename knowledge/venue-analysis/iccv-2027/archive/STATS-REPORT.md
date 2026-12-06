# 六会 VTC 文献统计

Tier 1 · 冻结采集批次 2026-11-29。以下计数为 local-measurement，来源为各表注明的公开目录或既有参考库。

## 采集分母

| 目录／轨道 | 公开整表 | 粗筛 | 纳入 | 占目录 | 口径与来源 |
| --- | --- | --- | --- | --- | --- |
| ICCV | 2701 | 574 | 55 | 55/2701 (2.0%) | 401 条命中交接原式；2,701 份摘要。[CVF](https://openaccess.thecvf.com/ICCV2025?day=all) · [程序主席声明 p.2](https://media.eventhosts.cc/Conferences/ICCV2025/iccv25_main_program.pdf#page=2) |
| ECCV | 2834 | 654 | 79 | 79/2834 (2.8%) | 511 条命中交接原式；2,834 份摘要。[ECCV 录用表](https://eccv.ecva.net/Conferences/2026/AcceptedPapers) · [Springer 论文集](https://link.springer.com/book/10.1007/978-3-032-37020-4) |

### Findings 与公开评审目录

| 来源／状态 | 可见目录 | 原式 | 扩展粗筛 | 狭义纳入 | 抽样 |
| --- | --- | --- | --- | --- | --- |
| iccv2025-findings / findings | 31 | 3 | 7 | 0 | 0 |
| cvpr2026-findings / findings | 941 | 166 | 204 | 22 | 15 |
| ICLR.cc/2025/Conference / reject | 4907 | 427 | 516 | 17 | 9 |
| ICLR.cc/2025/Conference / withdraw | 2992 | 283 | 358 | 18 | 2 |
| ICLR.cc/2026/Conference / reject | 8345 | 1234 | 1425 | 38 | 12 |
| ICLR.cc/2026/Conference / withdraw | 5210 | 889 | 1034 | 37 | 2 |
| NeurIPS.cc/2025/Conference / reject | 253 | 33 | 36 | 0 | 0 |
| NeurIPS.cc/2025/Conference / withdraw | 0 | 0 | 0 | 0 | 0 |

[Findings 2025 征稿](https://iccv25-findings.github.io/)允许 ICCV 撤稿、拒稿和 ICML 拒稿。NeurIPS 拒稿能见度受公开选择影响，表中的零只说明公开索引结果。逐项决定及未决原因见 [语义台账](../data/negative-decisions.jsonl)。

粗筛规则和逐条语义决定见 data/ 下各来源的筛选台账。占目录仅描述这套检索规则的产出。评审公开性、字段覆盖和纳入范围随来源改变。

## C2 六会并列

位置、训练和模态采用狭义 01–06；贡献角色和主桶采用全池。分母包含该口径的未知项。相邻的 07 输入获取与 08 分析会影响全池组成。四会库冻结为 473 篇，SHA-256 `d913afc603831050725842b6c5e7a2b48246401d30ac9abe6ef04500b2ba526a`。

| 指标 | ICCV | CVPR | ECCV | ICLR | ICML | NEURIPS |
| --- | --- | --- | --- | --- | --- | --- |
| 全池 / 狭义 | 55 / 44 | 156 / 71 | 79 / 53 | 86 / 39 | 98 / 33 | 133 / 53 |
| 位置 · 前端合计 | 12/44 (27.3%) | 23/71 (32.4%) | 6/53 (11.3%) | 8/39 (20.5%) | 9/33 (27.3%) | 23/53 (43.4%) |
| 位置 · vision_encoder | 4/44 (9.1%) | 10/71 (14.1%) | 4/53 (7.5%) | 2/39 (5.1%) | 5/33 (15.2%) | 5/53 (9.4%) |
| 位置 · pre_projector | 6/44 (13.6%) | 8/71 (11.3%) | 2/53 (3.8%) | 4/39 (10.3%) | 4/33 (12.1%) | 8/53 (15.1%) |
| 位置 · projector | 2/44 (4.5%) | 5/71 (7.0%) | 0/53 (0.0%) | 2/39 (5.1%) | 0/33 (0.0%) | 10/53 (18.9%) |
| 位置 · llm_layers | 9/44 (20.5%) | 12/71 (16.9%) | 6/53 (11.3%) | 8/39 (20.5%) | 6/33 (18.2%) | 10/53 (18.9%) |
| 位置 · kv_cache | 2/44 (4.5%) | 4/71 (5.6%) | 1/53 (1.9%) | 3/39 (7.7%) | 5/33 (15.2%) | 6/53 (11.3%) |
| 位置 · multi_stage | 11/44 (25.0%) | 12/71 (16.9%) | 3/53 (5.7%) | 8/39 (20.5%) | 7/33 (21.2%) | 7/53 (13.2%) |
| 位置 · post_projector | 1/44 (2.3%) | 13/71 (18.3%) | 2/53 (3.8%) | 8/39 (20.5%) | 3/33 (9.1%) | 6/53 (11.3%) |
| 位置 · input_preprocessing | 1/44 (2.3%) | 2/71 (2.8%) | 0/53 (0.0%) | 0/39 (0.0%) | 0/33 (0.0%) | 0/53 (0.0%) |
| 位置 · 未知 | 8/44 (18.2%) | 5/71 (7.0%) | 35/53 (66.0%) | 4/39 (10.3%) | 3/33 (9.1%) | 1/53 (1.9%) |
| 模态 · image_only | 13/44 (29.5%) | 29/71 (40.8%) | 17/53 (32.1%) | 20/39 (51.3%) | 17/33 (51.5%) | 27/53 (50.9%) |
| 模态 · both_image_and_video | 10/44 (22.7%) | 21/71 (29.6%) | 5/53 (9.4%) | 11/39 (28.2%) | 9/33 (27.3%) | 14/53 (26.4%) |
| 模态 · video_only | 19/44 (43.2%) | 0/71 (0.0%) | 21/53 (39.6%) | 0/39 (0.0%) | 0/33 (0.0%) | 0/53 (0.0%) |
| 模态 · 3d_or_other | 2/44 (4.5%) | 0/71 (0.0%) | 10/53 (18.9%) | 0/39 (0.0%) | 0/33 (0.0%) | 0/53 (0.0%) |
| 模态 · 未知 | 0/44 (0.0%) | 21/71 (29.6%) | 0/53 (0.0%) | 8/39 (20.5%) | 7/33 (21.2%) | 12/53 (22.6%) |
| 贡献 · method | 42/55 (76.4%) | 125/156 (80.1%) | 57/79 (72.2%) | 51/86 (59.3%) | 57/98 (58.2%) | 82/133 (61.7%) |
| 贡献 · mixed | 13/55 (23.6%) | 24/156 (15.4%) | 18/79 (22.8%) | 27/86 (31.4%) | 34/98 (34.7%) | 48/133 (36.1%) |
| 贡献 · analysis_diagnosis | 0/55 (0.0%) | 2/156 (1.3%) | 0/79 (0.0%) | 2/86 (2.3%) | 1/98 (1.0%) | 3/133 (2.3%) |
| 贡献 · benchmark_evaluation | 0/55 (0.0%) | 5/156 (3.2%) | 4/79 (5.1%) | 6/86 (7.0%) | 6/98 (6.1%) | 0/133 (0.0%) |
| 贡献 · 未知 | 0/55 (0.0%) | 0/156 (0.0%) | 0/79 (0.0%) | 0/86 (0.0%) | 0/98 (0.0%) | 0/133 (0.0%) |
| 训练 · training_free | 12/44 (27.3%) | 23/71 (32.4%) | 21/53 (39.6%) | 14/39 (35.9%) | 15/33 (45.5%) | 12/53 (22.6%) |
| 训练 · calibration_only | 1/44 (2.3%) | 3/71 (4.2%) | 0/53 (0.0%) | 2/39 (5.1%) | 3/33 (9.1%) | 3/53 (5.7%) |
| 训练 · projector_only_tuning | 0/44 (0.0%) | 0/71 (0.0%) | 0/53 (0.0%) | 2/39 (5.1%) | 0/33 (0.0%) | 0/53 (0.0%) |
| 训练 · compressor_training | 4/44 (9.1%) | 25/71 (35.2%) | 3/53 (5.7%) | 6/39 (15.4%) | 7/33 (21.2%) | 17/53 (32.1%) |
| 训练 · end_to_end_finetuning | 4/44 (9.1%) | 13/71 (18.3%) | 5/53 (9.4%) | 10/39 (25.6%) | 4/33 (12.1%) | 15/53 (28.3%) |
| 训练 · rl_or_post_training | 1/44 (2.3%) | 1/71 (1.4%) | 3/53 (5.7%) | 3/39 (7.7%) | 2/33 (6.1%) | 2/53 (3.8%) |
| 训练 · mixed_modes | 2/44 (4.5%) | 6/71 (8.5%) | 1/53 (1.9%) | 2/39 (5.1%) | 2/33 (6.1%) | 4/53 (7.5%) |
| 训练 · 未知 | 20/44 (45.5%) | 0/71 (0.0%) | 20/53 (37.7%) | 0/39 (0.0%) | 0/33 (0.0%) | 0/53 (0.0%) |
| 主桶 · 01-pruning-selection | 14/55 (25.5%) | 31/156 (19.9%) | 27/79 (34.2%) | 19/86 (22.1%) | 17/98 (17.3%) | 17/133 (12.8%) |
| 主桶 · 02-merging-clustering | 5/55 (9.1%) | 8/156 (5.1%) | 5/79 (6.3%) | 5/86 (5.8%) | 3/98 (3.1%) | 1/133 (0.8%) |
| 主桶 · 03-pooling-aggregation | 10/55 (18.2%) | 3/156 (1.9%) | 5/79 (6.3%) | 6/86 (7.0%) | 2/98 (2.0%) | 4/133 (3.0%) |
| 主桶 · 04-resampling-latent | 2/55 (3.6%) | 18/156 (11.5%) | 5/79 (6.3%) | 5/86 (5.8%) | 4/98 (4.1%) | 19/133 (14.3%) |
| 主桶 · 05-transform-coding | 0/55 (0.0%) | 2/156 (1.3%) | 1/79 (1.3%) | 0/86 (0.0%) | 0/98 (0.0%) | 3/133 (2.3%) |
| 主桶 · 06-hybrid | 13/55 (23.6%) | 9/156 (5.8%) | 10/79 (12.7%) | 4/86 (4.7%) | 7/98 (7.1%) | 9/133 (6.8%) |
| 主桶 · 07-input-acquisition | 11/55 (20.0%) | 56/156 (35.9%) | 26/79 (32.9%) | 30/86 (34.9%) | 43/98 (43.9%) | 54/133 (40.6%) |
| 主桶 · 08-analysis-benchmark | 0/55 (0.0%) | 29/156 (18.6%) | 0/79 (0.0%) | 17/86 (19.8%) | 22/98 (22.4%) | 26/133 (19.5%) |
| 主桶 · 未知 | 0/55 (0.0%) | 0/156 (0.0%) | 0/79 (0.0%) | 0/86 (0.0%) | 0/98 (0.0%) | 0/133 (0.0%) |

四会旧库 M1.4 仅直接转换 image-only 和 both。already-image、transferable、idea-only 记录的是图像证据来源或可迁移性，暂不强行赋模态。图像任务没有 Video 标签也不足以排除单独的 3D 输入。

### H1 分布距离

总变差距离 TV ∈ [0,1]，0 表示可判类别在该切片的占比相同。逐轴排除未知，合并组按论文数加权。只描述选定池，会议、年份、检索与编码人员均可能混杂。

| 轴 | ICCV↔CVPR | ICCV+CVPR↔ML 三会 | ICCV↔ECCV |
| --- | --- | --- | --- |
| 狭义位置 | 0.237 | 0.103 | 0.278 |
| 全池主桶 | 0.437 | 0.151 | 0.256 |
| 全池贡献 | 0.083 | 0.192 | 0.051 |
| 狭义贡献（敏感性） | 0.188 | 0.187 | 0.086 |
| 狭义主桶（敏感性） | 0.355 | 0.089 | 0.259 |

全池贡献轴存在有方向的纳入差异。08 分析与评测桶在 ICCV、ECCV 分别为 0/55、0/79，旧四会为 94/473。例如 ICCV 的 HRScene 研究高分辨率区域利用，因未直接比较压缩器而列为邻近；旧 CVPR 切片将多图拼图诊断纳入 08。这会改变全池贡献角色和主桶分布；共同的 01–06 口径下，三个轴均未呈现 H1 所预期的距离排序。[ICCV 筛选理由](../data/iccv2025-screen-decisions.jsonl) · [CVPR 拼图诊断正文](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhu_Will_Multimodal_Models_Be_Dazzled_by_Multi-Image_Visual_Puzzles_CVPR_2026_paper.pdf)

### H3 狭义压缩的展示层级与位置

H3 给前端的定义仅含视觉编码器与投影前，M1.1 的前端合计还包括 projector。层内或 KV 操作也可能利用二维空间；这里只核可识别的位置。

| ICCV 2025 位置 | 录用池样本 | Poster | 高层展示占比 |
| --- | --- | --- | --- |
| 视觉编码器／投影前 | 10 | 9 | 1/10 (10.0%) |
| 层内／KV | 11 | 11 | 0/11 (0.0%) |
| 其余已知 | 15 | 14 | 1/15 (6.7%) |
| 未知 | 8 | 8 | 0/8 (0.0%) |

## C4 跨届漂移

M4.1 的旧底座限定为本方法只在固定 576-token LLaVA-1.5 测试。M4.3 的 0 级仅有 token 或 FLOPs；单报总体时间、峰值总显存或流式 FPS 的证据另列。M1.3 任一密集任务命中计 1。每列使用逐项可判分母。

| 截稿序列 | 正文子样本 | 仅旧底座 | 仅 token/FLOPs | M4.3≥2 | 密集任务 |
| --- | --- | --- | --- | --- | --- |
| ICCV | 6 | 0/6 (0.0%) | 1/6 (16.7%) | 0/6 (0.0%) | 6/6 (100.0%) |
| CVPR | 6 | 0/5 (0.0%) | 2/4 (50.0%) | 0/4 (0.0%) | 6/6 (100.0%) |
| ECCV | 6 | 0/6 (0.0%) | 0/5 (0.0%) | 0/5 (0.0%) | 6/6 (100.0%) |

各届从狭义 01–06 取 SHA-256('C4v1|' + 稳定论文 ID) 升序前六篇。ICCV、ECCV 来自完整目录漏斗，CVPR 来自既有四会切片。M4.3≥2 仅计正文已核的完整指标组合，例如总体显存不能代替 KV 字节。其他墙钟边界保留原指标；适用性不足、另见补充材料而本轮未核都排除。样本内比例无法确定 ICCV 2027 的拒稿阈值。

| C4 正文样本 | 核查位置（PDF 页） | 可核证据与边界 |
| --- | --- | --- |
| [R2-CVPR-37652](https://openaccess.thecvf.com/content/CVPR2026/papers/Ouyang_FocusUI_Efficient_UI_Grounding_via_Position-Preserving_Visual_Token_Selection_CVPR_2026_paper.pdf) | p.5 §4.1；p.7 Tables 4,6 | Qwen2.5-VL / Qwen3-VL；ScreenSpot-Pro，推理时间和峰值总显存，TTFT/KV未拆。 |
| [R2-CVPR-38288](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Geometry-Guided_3D_Visual_Token_Pruning_for_Video-Language_Models_CVPR_2026_paper.pdf) | p.6 §4.2；p.8 §4.5 Fig.4 | Video-3D LLM 基于 LLaVA-Video；Fig.4 横轴为 token 减少比例。 |
| [R2-CVPR-39417](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_Hybrid_Token_Compression_for_Vision-Language_Models_CVPR_2026_paper.pdf) | p.2 §2；p.5 §5.1；p.6 Table 1 | HTC-VLM 跟随 VoCo-LLaMA 设置，576 输入；单凭此描述无法辨认 LLaVA-1.5 独占。TextVQA；效率动机为理论计算缩减。 |
| [R2-CVPR-40251](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_Towards_Streaming_Referring_Video_Segmentation_via_Large_Language_Model_CVPR_2026_paper.pdf) | p.6 §§3.6,4.1；p.7 §4.3；p.8 Fig.5 | InternVL2.5，流式实例分割报告全数据集平均 FPS。 |
| [R2-CVPR-38214](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhou_SAMTok_Representing_Any_Mask_with_Two_Words_CVPR_2026_paper.pdf) | pp.6–8 Tables 1–8 | Qwen2.5-VL、Qwen3-VL 的区域掩码接口；以定位/分割质量为主，M4.3 加速等级不适用。 |
| [R2-CVPR-37644](https://openaccess.thecvf.com/content/CVPR2026/papers/Tang_Scenes_as_Tokens_Multi-Scale_Normal_Distributions_Transform_Tokenizer_for_General_CVPR_2026_paper.pdf) | p.5 §4；p.6 Table 1 & Implementation Details | PTv3 点云编码器配 LLaVA-1.5 语言端，非固定 576-token 图像基座；评测为 3D 理解。 |
| [ECCV26-05912](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/5912.pdf) | p.14 §4.4 Table 6 | Qwen3-VL 视频定位；首 token 时间含筛选，并拆剪枝与前向。 |
| [ECCV26-14146](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/14146.pdf) | pp.9–12 Tables 1–4 | Qwen2.5-VL 测独立筛选、prefill、总推理及峰值总显存；图像 TextVQA 与视频。 |
| [ECCV26-01977](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/1977.pdf) | pp.13–14 §5.5 Tables 5–6 | LLaVA-Video 视频；LLaVA-1.5 实测 prefill、端到端和 FLOPs。 |
| [ECCV26-11363](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/11363.pdf) | p.10 §5.1；pp.13–14 §5.4 Table 4 | Qwen3-VL 与 InternVL3.5；分别报告总延迟、输出长度、TPS 和总显存；含 TextVQA。 |
| [ECCV26-00567](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/567.pdf) | p.10 实验设置；p.12 Table 1 | 多种视频底座。正文解释 profiling FLOPs 和不同后端，墙钟比较另见补充，未在本次抽核内读取。 |
| [ECCV26-01896](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/1896.pdf) | p.11 Table 2 与 Implementation Details；p.14 Fig.5 | Qwen2.5-VL 测在线 3D，报告 TTFT、端到端及总显存。 |
| [ICCV25-08320](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_FALCON_Resolving_Visual_Redundancy_and_Fragmentation_in_High-resolution_Multimodal_Large_ICCV_2025_paper.pdf) | pp.6–8 Tables 1–4 及寄存器数消融 | 高分图分块 FALCON，OCR/DocVQA。正文给出输入 token 数与训练时间，未定位推理墙钟。 |
| [ICCV25-04873](https://openaccess.thecvf.com/content/ICCV2025/papers/Hyun_Multi-Granular_Spatio-Temporal_Token_Merging_for_Training-Free_Acceleration_of_Video_LLMs_ICCV_2025_paper.pdf) | pp.5–6 Tables 1–4 | LLaVA-Video、OneVision 和 Qwen2-VL 的视频 TTFT；可分辨视觉输入规模。 |
| [ICCV25-07008](https://openaccess.thecvf.com/content/ICCV2025/papers/Chatterjee_Streaming_VideoLLMs_for_Real-Time_Procedural_Video_Understanding_ICCV_2025_paper.pdf) | p.6 §§4.1–4.2；p.8 流式 FPS/Memory 表 | 流式程序视频 QA、描述与步骤检测；ProVideLLM 报告 FPS 和总显存。 |
| [ICCV25-01835](https://openaccess.thecvf.com/content/ICCV2025/papers/Zheng_One_Trajectory_One_Token_Grounded_Video_Tokenization_via_Panoptic_Sub-object_ICCV_2025_paper.pdf) | pp.6–7 Fig.6、Table 4 | 轨迹编码接 VideoLLM；有轨迹生成开销的推理时长和显存曲线。 |
| [ICCV25-09121](https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_FOLDER_Accelerating_Multi-Modal_Large_Language_Models_with_Enhanced_Performance_ICCV_2025_paper.pdf) | p.5 Evaluation Models；p.8 Table 6 | 多种图像与视频底座，以及 batch>1 吞吐、峰值显存；正文表未完成压缩器全拆。 |
| [ICCV25-11908](https://openaccess.thecvf.com/content/ICCV2025/papers/Choi_Representation_Shift_Unifying_Token_Compression_with_FlashAttention_ICCV_2025_paper.pdf) | pp.5–6 视频理解实验与 MSR-QA/MSVD-QA 表 | UMT-B/L 视频问答；RTX A6000 上报告 vid/s 及 FLOPs。 |

## WP4 预印本公开时间

主表四个互斥月份桶。Highlight 和 Oral 分开计；层级不可判的条目排除出层级分母。已核完整底座清单的条目才进入底座数均值。

| v1 月份 | 篇数 | Highlight | Oral | 宿主配置均值 / 中位数 | 仅随机 Poster |
| --- | --- | --- | --- | --- | --- |
| ≤2024-09 | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 1.00 / 1 (n=2) | 1.00 / 1 (n=2) |
| 2024-10 至 2025-01 | 16 | 0/16 (0.0%) | 0/16 (0.0%) | 3.00 / 2 (n=6) | 3.40 / 2 (n=5) |
| 2025-02 至 2025-04 | 12 | 0/12 (0.0%) | 0/12 (0.0%) | 2.50 / 2.5 (n=4) | 2.50 / 2.5 (n=4) |
| ≥2025-05 | 19 | 2/19 (10.5%) | 0/19 (0.0%) | 1.43 / 1 (n=7) | 1.40 / 1 (n=5) |
| 未知 | 2 | 1/2 (50.0%) | 0/2 (0.0%) | 2.00 / 2 (n=1) | — (n=0) |

按稳定 ID 连接 [WP2 正文编码](../data/wp2-coding.jsonl)。尺寸、词表和自建宿主变体按主文配置各计一次；同家族可占多项。仅随机海报列排除了定点海报和所有高展示项。未逐一核全实验矩阵的任务数、预算数与交叉覆盖，两组有选择性缺测，均值比较只描述已核子样本。

两整月组在有完整宿主清单的随机海报中的均数差为 0.90 个配置，固定组大小穷举 126 种日期标签分派的双侧描述性置换 p=0.563。该计算假设标签可交换，未控制算子、模态或日期缺测。

H6 的精确日历窗（2025-03-07 提前 2–6 个自然月，含端点）覆盖 16/53 (30.2%)。另有 2 篇日期未知；对全部录用样本赋予两种极端情形，区间为 16/55 (29.1%) 至 18/55 (32.7%)。此窗区别于上表的整月桶。预印本公开时间无法识别先前投稿、被拒或首次投稿。

[ICCV 2025 官方截稿日](https://iccv.thecvf.com/Conferences/2025/Dates) · [ICCV 2027 官方日期页](https://iccv.thecvf.com/Conferences/2027/Dates)

## 复算

在本目录运行 `python scripts/analyze_taste.py --check` 逐字校验。省略参数输出 Markdown，传入 `--write` 更新本报告。

### WP3 拒稿内按投稿去重的计数

每份投稿每种理由至多计一次，同一投稿可有多种理由。AC 列须能回到对应的元评审。

| 理由 | 审稿人提及 | AC 负因 |
| --- | --- | --- |
| K01 | 6/21 (28.6%) | 4/21 (19.0%) |
| K02 | 10/21 (47.6%) | 4/21 (19.0%) |
| K03 | 16/21 (76.2%) | 3/21 (14.3%) |
| K04 | 17/21 (81.0%) | 4/21 (19.0%) |
| K05 | 5/21 (23.8%) | 0/21 (0.0%) |
| K06 | 12/21 (57.1%) | 3/21 (14.3%) |
| K07 | 2/21 (9.5%) | 1/21 (4.8%) |
| K08 | 20/21 (95.2%) | 7/21 (33.3%) |
| K09 | 4/21 (19.0%) | 1/21 (4.8%) |
| K10 | 21/21 (100.0%) | 18/21 (85.7%) |
