# 弹性频空接口 · 最终状态

## 2026-12-02 已完成

本路处置 **已完成**。Tier 1–2 研究执行至 Phase 4；用户另行授权的 MLLM 正式摄入已验收。**研究所得**：保留 20%–60% 的视觉行时，单权重的直接频空混排和先还原粗空间格再分配细槽均值得用同一套对照检验。现有原页分别支持直接读系数、同权重多档训练和同预算选槽。工业精密读数或缺陷召回上的同协议质量—时延收益仍待实验。见[导读](../../literature/READABLE-GUIDE.md)与[待检验问题](../../designs/04-RESEARCH-OPPORTUNITIES.md)。

| 进度轴 | 本次验收 |
|---|---|
| Literature | 52 篇去重的方法卡，另有 17 篇局部机制补读及 16 项工业主记录。深度以各篇实际页段为准。152 条宽筛记录含跨域外围命中。 |
| Code | [静态资产](../../literature/03-QWEN-ADAPTATION-AND-INDUSTRIAL-DATA.md)核过 8 个官方权重快照、4 套宿主实现、12 项方法资产，11 项定位到固定版本核心路径；只在相应路径上标 `core-path-verified`。CondenseVLM 的正式论文已核，公开作者仓尚未定位。 |
| Resources | `requirements-listed`，指定成品权重缺失的臂为 `blocked`；单卡容量、输入长度与服务收益均待验证。 |
| Execution Milestone / Latest Run Outcome | `not-run / n/a`。本轮只运行文档、PDF 与结构检查。 |
| MLLM | 10 篇 S084–S093 由一名 gpt-6.2-sol / high 负责原件与唯一页，全数 `read / complete`。按用户新授权在源库独立执行并协调所有权；主进程在共同互斥体下更新登记、3 个主题、共享索引和批次日志。[逐篇入口](../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md) |
| 复用 | 截至本路验收：DynamicViT (S061，complete)、TokenLearner (S062，complete)、Cambrian-1 (S077，complete)、LLaVA-UHD (S082，complete)。既有研究种子另见下表。其他路线的状态由原认领者维护。 |
| VTC 总索引 | 原任务指定三路全部结束后由总协调者串行更新总索引。本方向交付入口及处置以本页为准。 |

### 阶段与关键审查

| 阶段 | 验收范围与审查结论 |
|---|---|
| 0 种子摸底 | 核对六个来源页、registry 与前作三项，明确一手原页、二手线索及静态实现的界线。 |
| 1 全景 | [两路线与工业证据](../../literature/01-ELASTIC-INTERFACE-LANDSCAPE.md)。A1 独立原页复核核心 11/11，主清单剩余 43/74，扩展口径剩余 45/79。保留下表纠错与抽样页。 |
| 2 机理 | [四类接口、五臂协议](../../literature/02-DATA-STRUCTURES-AND-ROUTING-ANALYSIS.md)。A2 核验常量重现、物理行/旋转位置、因果 mask、样本支持集及同权重反事实。 |
| 3 资产与候选 | A3 核对固定提交、模型许可、MMAD 版本与独立标注轨道、实体分组、14 个候选的身份及认领关系。 |
| 4 终审 | A4 独立回读机会所依据的原页，确认开放的两条路线、测速口径及工业基准评分规则。六份报告的正文链接已查。 |
| 追加正式摄入 | MLLM 下 10 篇身份、归档字节、来源页、实际阅读范围、索引和双向整合已核。独立 G/H 和主进程验收，重要勘误见下。Obsidian 内显示未测。 |

主进程在本会话中由宿主提供，未暴露可再核验的精确模型自标。依计划，W1 三路、W2 路由、W3 两路与 A3 用具名 sol/high，W2 接口与 A1/A2/A4 独审用具名 astra/high。正式摄入沿用用户指定的 sol/high 单写者，G/H 由独立审查承担。

### 改变结论的纠错（已定向回核）

- **Braco**。主表 25 行是 16 骨干+9 残差，骨干先 iDCT；三个更低档直接读系数。稀疏空间汇聚未给每个输出槽定义单点。区分图 5a 的 9 槽配比与图 5b 的 16 槽 PE 消融。
- **Fourier 与 VisionWeave**。Fourier 表 3 的多数基线转引原论文，图 5 为 TTFT 与 KV，144 行 TTFT 为 63.6 ms。VisionWeave 表 6 固定每图粗块数、打乱图内位置；跨图打乱配比检验另一个决策。
- **Qwen 与协议**。Qwen3 的同值时间锚可能在特定后端触发误分段，生成入口还会重置传入的 position_ids，需显式维护样本/因果边界和旋转轴。图级 oracle 余量仅约束图级策略，逐题余量需另算。源信息相同的 iDCT 会同时改变行值与坐标，用独立 PE 与算子对照拆因。
- **工业任务**。MeasureBench 的读数与单位需在同一候选有效区间内同时成立；有点真值的仪表才直接报告 MAE。MMAD 论文和更新后的问答数不同，框标注另有评测分母。TRODO 的机械滚轮表示里程数字。
- **正式来源页**。ElasticTok 默认编码依赖预算掩码，一次编码属另行消融。其正文和表注对固定模型的 50%/100% 说法并列保留，VAE 下游问答与 FSQ 的重建搜索分开。ToMe v2 附录 F 已有扩散实验，复制合并值回成员位置需保存归属。RoPE-ViT 的 FFT 诊断定位到 §3.3。原件、页码与修订结论均在各唯一页。

## SEED-INVENTORY

| 只读种子 | 已核内容与在本方向的用途 |
|---|---|
| MLLM/wiki/index.md、maintenance/source-registry.json | 索引列出 S001–S055。登记含稳定身份键、原件版本及唯一页。Phase 3 以执行时的两份文件复查候选。 |
| MLLM/wiki/papers/efficiency/context-compression/{Braco, MQT-LLaVA, Matryoshka-Multimodal-Models}.md | 系数直读/逆变换、嵌套 query、同样本多尺度损失分别提供接口与训练对照。 |
| 同目录 HTC-VLM、QueCC、PPE | 核对连续/离散混合和瓶颈 mask 版本、问题条件压缩、合并后多位置旋转。 |
| [既有 I3](../../../../archive/freq-spatial-hybrid-vtc/IDEAS.md) | 接续固定总预算五臂协议，复核 CondenseVLM、PromPrune、Foveated、Bifocal 的选择单位与计时边界。 |
| [任意预算 V2](../../../../candidates/fourier-any-budget-native-res/literature/01-V2-DELTA-LANDSCAPE-V2.md) | 嵌套表示、同教师压缩训练与缓存先例。该课题聚焦多页渐进读取，本方向聚焦单图同 K 分配。 |
| [Qwen 和实现底账](../../../../projects/fourier-backbone-landscape/designs/reproduction-playbook.md) | 按已定位的版本检查各代 merger、位置和 DeepStack。 |
| 立项缘由 | 2026-12-02 导师汇报中“路 1 · 弹性预算”。与块内频空、频域对特征金字塔两方向并行。 |

## MLLM 入库结构验收

在完成状态下，重算 10 份原件的 SHA-256、字节数和页数，逐一检查唯一身份、页码范围、索引行、正文回链及单条批次日志，均通过。本次全库 strict 快照仍报 46 项，涉及旧断链、历史维护文件及原件哈希、早期 frontmatter 的外部来源链接；本批十篇未命中。共享主题中已有的 VisionTrim 外部 URL 仍被校验器报告。其余历史问题未随本批改动，故结论限定为本批局部验收。

## 最小恢复点

未来若授权 Tier 3，先固定底座权重、像素和组拆清单，对同一图并排测试 direct 与 iDCT 的两个档位，保存各档逐题预测，再训练路由器。没有启动任何训练、推理或跑分任务。下列抽查详情只描述文献核验。

| 原件 | 原页与核查边界 |
|---|---|
| Braco arXiv:2609.35232v2 | pp5–7、9 Fig.5、16 App.G、18 I.2、20 Table 4。频率坐标的 Fourier 特征经可训练投影和标量门控；空间槽以 sparsemax 汇聚原网格，Eq.34 是理论残差。9 槽比例扫描与 16 槽 PE 对照分属 Fig.5a/b。25 槽用 16+9、骨干 iDCT。 |
| Fourier Compressor arXiv:2508.06038v3；ECCV 正式原件 | v3 p9 §5.2，pp10–11 Tables 3–4/Fig.5；正式 PDF p8 Alg.1、pp11–13。低频裁切后重建粗网格。Table 3 LLaVA 原报告均值 64.6，256 槽后 64.6，TextVQA 58.2→56.0；基线转引，只有 MQT TextVQA 例外。Table 4 六任务含 TextVQA，不含 DocVQA / OCRBench。图 5 是 TTFT、KV；无 decode 分账。 |
| MQT，NeurIPS 2024 正式版 | pp4–5 §3.1/T1，pp14–15 App.C/T3。SFT 抽单一配置；基础查询前缀已固定，每个长度重算 Transformer；未见 77 槽均值58.3。 |
| M³，ICLR 2025 正式版 | pp5–6 Eq.3/T1，p10 T9/11，p16 T13，p17 T14。五尺度平均损失；576→144 的 58.1→19.5 ms 是 V100 roofline。 |
| CondenseVLM，EMNLP 2026 正式版 | pp22–24 §E.4 Eq.33/T14–18，特别是 p24 两同表。context 最佳静态对动态 +0.1/+1.7/+2.5/−0.1（GQA/ChartQA/OCRBench/RefCOCO），+1.8 ms 是配额增量。表内渐进固定配置未给总体 K、宿主四列一一对应。 |
| PACE arXiv:2608.27206v1 | p6 T1、p17 T9、p19 T11。固定像素设置 20% 的 DocVQA 86.84、TextVQA 81.66；单 RTX4090 对应 TTFT 352.45→138.53、375.46→137.34 ms。50% 时两任务 1.68×/1.67×；计入 APC 和预缩放。 |
| Foveated arXiv:2610.07729v2 | p6 §3.4/4.2，pp7–8 T1–2/§5。20.99% 预算，oracle 82.73，selector 69.61；固定九格选址、单图粗细槽数相同。去问题 69.80 对表2配对复测完整 selector 69.77（主表完整 selector 为另一随机种子）；19.82% 整图缩放 OCR 67.00 对 selector 58.40。无墙钟。 |
| PromPrune arXiv:2603.14892v1 | p8 Eq.6、p10 T1、p12 T4。T 固定，特征谱统计分给 coverage/saliency；每基准平均配额静态对动态 93.6%→96.1%，VQAT/SQA 各 −0.1。 |
| MMAD arXiv:2410.09453v3 / ICLR 2025 | p2 38 类、8366 图、39672 多选；p7 T2 七任务及正常/缺陷平衡，GPT-4o 74.92，定位55.62，物体分类94.98。定位题答文字；另核 HF 13e5c0e403fb9c9a09babfab20027bc03736fb97 README 的39670题、5076有掩膜 query 和10450框，正常误报另测。 |
| MeasureBench，CVPR 2026 正式版 | pp2–3 T1/§2.2–2.3，pp4–5 T2，p7 §4.2/T5（印38550）。同一候选内数值入区间与单位匹配；Qwen3-VL-8B 的 real 完全正确15.3%、单位94.0%，合成训练 Qwen2.5-7B 到真实14.6→19.7。 |
| TRODO，Data in Brief 38 (2021), 107321 | [PMC 出版 PDF](https://pmc-oa-opendata.s3.amazonaws.com/PMC8424208.1/PMC8424208.1.pdf)，pp2–3 §1/Fig.1，p5 §§2.1–2.2。2613→2389，858 机械、1531 数字，13 类覆盖字符/显示区域，能问显示类型和真实里程；无法据此测速度/转速/灯态。 |

## 非核心抽样逐项定位

每项斜线后为本次定向核过的证据。下列全部来自 PDF；非 VTC 架构只复核其接口逻辑。

- 17 个补充项：VLMo p3 Fig.1 / 共享注意力和模态前馈；NaViT p4 §2 / 可变分辨率与 packing；ViT p3 Fig.1 / patch/position；BEiT-3 p3 Fig.2 / shared attention 和 multiway FFN；CoCa pp5–6 §§3.2–3.3 / 对比、描述两类 pooling；ALBEF p3 Fig.1 / 图文对齐、动量监督；MiniGPT-4 p4 / 线性投影及冻结；mPLUG-Owl p4 Fig.2 / 学习槽 abstractor；InstructBLIP p3 / 指令微调 Q-Former；DeepSeek-VL2 p4 §2 / 384 tile、原始729行；FastVLM p5 / 编码耗时、槽数与分数；LLaVA-Mini pp5–6 Fig.4 / 压缩分支、文本预融合分别处理原视觉并于 LLM 入口串接；EmbedLens p3 §3.1 / input embedding 最近邻；CoverPruner p4 Fig.2/§3.4 / 首层需求和覆盖；CDPruner p4 §§3.2–3.4 / 条件 DPP；FEATHER pp4–5 Figs.2–3 / 定位敏感及选址偏置；Rescuing Your Pruning pp3–4 Fig.2 / 剪枝位置、CAPT 和 mask。
- 11 个接口与先例：Flamingo p5 §2.1/Fig.4 / Perceiver、gated cross-attention；BLIP-2 p3 Fig.2 / learned query、任务 attention mask；Qwen-VL p4 §2 / 256槽、Q/K二维位置和图像边界；Qwen2-VL pp4–5 Fig.3 / 2×2 merger 及 T/H/W；Qwen3-VL p3 §2 / DeepStack、Interleaved MRoPE；HTC-VLM 扩充 v2 pp10、13 T4/T9 / 不同保留率定义及478/52/61ms；VisionWeave v1 p12 §4.1 T6 / 同一输入粗块数不动、图内置乱，4B/27B平均降2.31/5.36，去ScreenSpotV2降1.30/1.53；VisualBERT pp3、6 §3/NLVR2 / 两张图独立段标识；ViLT p4 Fig.3 / Modal-type embedding；LLaVA-UHD ECCV正式 p9 §3.3 / 逗号分同排、换行分行；Eagle p5 §2.4/T4 / sequence append 与 channel concat 的长度和融合差异。
- 11 个路由与速度样本：Bifocal v2 p28 T10 / 128层均槽 TTFT70.61ms；Carry v1 pp8–9 §4.5/T7 / 长尾令 burst71→124s；VisionZip CVPR p7 T4 / 2880→160，prefill218→27.8ms；FastV ECCV p12 T4 / K=0/50% 的单A40实测；mmVB v1 p6 Fig.3 / 固定整组预算与均匀按图分配；PruneSID v1 p10 T7 / 相同均值的动态总K；TrimTokenator 正式 p17 T13 / 50% OCRBench与TextVQA；StepPrune v1 p12 T5 / 128槽、E2E107.23ms、prefill50.08ms；ST-Pruner v1 p19 TS5 / 640槽、POPE87.0、272.1/309.9ms；RUTA v1 p11 Fig.6 / 同均值70槽，跨样本打乱总预算与固定70；E-AdaPrune v2 pp6–7 效率表 / 628→781、近似SVD660秒。
- 6 个工业样本：Real-IAD 正式 pp3–5 T1/Figs.2–3 / 151050图、99721/51329、五视角；Howells CVPRW 正式 pp5–7 Fig.5/T1–4 / 实物六表、36背景、独立7条测试视频；León-Alcázar WACV 正式 pp4、7 / 由 GoPro 采同一物理表、重标 meter_a；Dynamic Gauge v3 pp3–4 / 54段三类实表、10个人工关键帧的200ms插值；EVAD v1 p6 T1、p7 T2–3 / 同 MMAD 的81.4及同区域数消融；UFPR-ADMR pp2–4 §III / 真实机械累计表、每张图多个指针。
