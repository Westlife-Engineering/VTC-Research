# 只算部分窗口时，正常工件能替代多少现场信息？

2026-12-27（北京时间访问） · Q2 · Tier 1 · [E001 研究树](../experiments/E001-budgeted-evidence/TREE.md) · [早期文献核查](visual-evidence.md)

**独立判断（workspace-inference）。** [StreamDelta](https://arxiv.org/html/2612.28013v1#S4.SS3) 已在同系列视觉塔上描述了变化窗口的查询读取全图键值。[STC-Cacher](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Accelerating_Streaming_Video_Large_Language_Models_via_Hierarchical_Token_Compression_CVPR_2026_paper.pdf#page=4) 已用参考帧和固定比例做选择性计算。因此，把计算图画成短 Q、全 K/V，或只保留部分窗口，均不足以说明独立贡献。值得检验的是**在没有前后帧的产线上，能否只用合格正常工件替代看不到的背景，同时保住检出、误报和实际耗时**。尤其需要排除同一批正常件既提供上下文、又充当检索标准带来的偏差。

下表均为原文局部核查（`partial`）。原文栏为 `primary-paper`，迁移与取舍栏为 `workspace-inference`。年份按所链版本记录，预印本不推定录用。未核外部代码或复跑论文，代码和资源 `unchecked`，执行 `not-run`，最近结果 `n/a`。本次不裁决优先权。

## 视觉塔内有哪些直接先例？

| 原文与版本定位 | 原文核到的操作 | 对 E001 比较的限制 |
|---|---|---|
| [StreamDelta: Computing Only What Changes in Streaming Video LLMs，2026-12-17 arXiv v1，PDF pp.4–5 图3、§§4.1–4.3 式2–3](https://arxiv.org/pdf/2612.28013v1#page=4) | Qwen2.5-VL-7B 按 112 像素窗口处理。逐 patch 像素绝对差取平均，再取窗口最大值，超过 8/255 即刷新，参考随区域更新。按变化位置覆盖 K/V，相应 Q 读全图。保留原状态的区域无法接收新全局信息。式3以全局塔说明，随后另述窗口塔。 | 同一视频的旧区域有时间连续性。独立工件上固定模板有位姿、光照和个体差异。只有输入逐值相同的完整局部窗才有前七块同值的依据，低于非零刷新阈值不推出同值。 |
| [Accelerating Streaming Video Large Language Models via Hierarchical Token Compression，CVPR 2026 会议版，PDF pp.4–5，印刷 pp.18526–18527，§3.3 图5、式1–7](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Accelerating_Streaming_Video_Large_Language_Models_via_Hierarchical_Token_Compression_CVPR_2026_paper.pdf#page=4) | STC-Cacher 间隔性完整编码参考帧并保存各层状态。当前 K 对参考 K 的余弦相似度最低的固定数量 token 入选，更新计算结果再写回。 | 当前 K 的生成和逐层选择都有费用。改成在第一个块之前固定整窗，已是迁移。图文冲突见下。 |
| [Eventful Transformers: Leveraging Temporal Redundancy in Vision Transformers，ICCV 2023，arXiv v1 PDF pp.4–6 图3–5、式6、Top-r policy](https://arxiv.org/pdf/2308.13494v1#page=4) | 逐 token 保存上次更新的状态，以变化的 L2 范数控制更新。Q 改变影响分数矩阵的行，K 改变影响列，增量更新两者。 | K15 不需要未选查询的输出，不能把两者等同。可把激活变化的 L2 排序迁移成一个直接对照。 |
| [SparseViT: Revisiting Activation Sparsity for Efficient High-Resolution Vision Transformer，CVPR 2023，arXiv v1 PDF p.3 图2、§3.2](https://arxiv.org/pdf/2303.17605v1#page=3) | 用窗口激活的 L2 范数排序，选中窗执行注意力、FFN 和层归一化，散回后未选位置保留原特征。各阶段内共享选择。 | 固定选择开销很低。应把无需参考的范数排序放进同布局比较。原文还做训练适配，不能把冻结塔上的单一排序归作原论文整体。 |
| [MixFormer: End-to-End Tracking with Iterative Mixed Attention，CVPR 2022 接收，arXiv v1 PDF pp.3–4 图2、§3.1 式2](https://arxiv.org/pdf/2203.11082v1#page=4) | 模板只读模板，搜索区 Q 读搜索区与模板的联合 K/V。模板不受当下搜索区反向影响。 | 提供静态上下文的先例。模板附加到搜索区，K15 则用同坐标正常状态填入缺失位置。若直接追加整张模板，必须单列更多的键数及 softmax 分母变化。 |

**STC 的版本问题（primary-paper）。** [会议版图5](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Accelerating_Streaming_Video_Large_Language_Models_via_Hierarchical_Token_Compression_CVPR_2026_paper.pdf#page=4)写动态重算 Q、V。[同版式4–6](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Accelerating_Streaming_Video_Large_Language_Models_via_Hierarchical_Token_Compression_CVPR_2026_paper.pdf#page=5)上文写 Q、K，式4列 Q、V，称更新 K 的式5实际写 V，式6用更新的 K 和当前 V。[2025 年 arXiv v1 §3.3](https://arxiv.org/html/2512.00891v1#S3.SS3)也有该分歧。实施前需核官方代码具体版本。本项目可明确选择 Q、K、V 都只覆盖入选行的定义，署名为受 STC 选择规则启发的适配。

## 哪些工作涉及正常参考或跨图缓存？

| 原文与版本定位 | 原文核到的操作 | 应怎样比较 |
|---|---|---|
| [Visual Cache Reuse for Efficient Multimodal Inference，2026 arXiv v1，HTML §§2.1、3.1–3.3 图2、4](https://arxiv.org/html/2610.25136v1#S3.SS1) | VisMemo 在历史请求中按图像编码结果先粗筛再逐位置匹配，按熵和注意力选择视觉预填阶段的 K/V 复用与重算。 | 跨图相似缓存已有直接先例。这里关注视觉编码阶段本身。若在线用完整图的中层特征找供体，前面的省算须扣回。 |
| [Learning Unified Reference Representation for Unsupervised Multi-class Anomaly Detection，arXiv v1 PDF p.7，MLKA 式7–9](https://arxiv.org/pdf/2403.11561v1#page=7)（[v2 记 ECCV 2024 接收](https://arxiv.org/abs/2403.11561v2)） | 正常样本训练出的参考表示供 K，当前状态供 Q、V，以邻域掩码减少重建捷径。 | 正常 K 与当前 V 的组合已有先例。只用正常 K 填缺失窗还需说明 V 从何而来。取真实缺失 V 只能用于昂贵诊断。 |
| [AnoPrune: Training-Free Normality-Guided Token Pruning for Industrial Anomaly QA，2026 arXiv v1，HTML 图3、§§3.1–3.3](https://arxiv.org/html/2612.05432v1#S3.SS1) | 从编码器中层构建正常库，用相对偏离筛查询。实际删 token 在视觉编码之后、语言模型之前。 | 正常引导的选择有直接先例。需给出同一视觉塔、同一查库支持下，提早选窗相对中层再选的质量及费用。问答分数不能代替工业报警。 |
| [Keep the Needle, Prune the Haystack: Defect-Preserving Token Pruning for Efficient Zero-Shot Anomaly Detection，2026 arXiv v3，HTML 图3、§§3.1–3.2](https://arxiv.org/html/2608.03681v3#S3.SS1) | KeepAD 先训练稠密异常检测器，再冻结检测器，学习第 8、12 块选择器。 | 同样涉及塔内计算点和缺陷保留。训练暴露、视觉骨干和输入条件不同。可比较先完整读几层再选的思路，不借用其精度或速度。 |

## U22 能保证哪一个判决？

- **置信退出（primary-paper）。** [BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks，2017 arXiv v1，PDF p.3 §III-C 图2](https://arxiv.org/pdf/1709.01686v1#page=3)在中间分类器输出熵低于阈值时返回类别。该条件没有约束以后层能改变多少分。
- **已有模型的剩余界（primary-paper）。** [Instance-Adaptive Lazy Inference for Tree Ensembles via Stability Surrogates and Residual-Capacity Certificates，Mathematics 2026，14(13) 2343，2026-07-02 出版版，HTML §3.3 命题1、推论1](https://www.mdpi.com/2227-7390/14/13/2343)从每阶段加性项的取值范围累加余量。二分类当前有符号间隔的绝对值严格大于剩余上界，即能返回**原集成**的同一标签。这里引用的是提升树的界，不能套到随机森林的后验推断或任意深层网络。
- **改造评分后精确短路（workspace-inference）。** [U22 的 reference、forward](../experiments/E001-budgeted-evidence/decision/sequence.py)定义三步全算值。令 $C(y,x,r)=\min(x+r,\max(x-r,y))$，则 $s=C(C((z_{12}+z_{20})/2,z_{12},1),z_8,1.5)$。对严格报警 $s>t$，从外到内，若 $x-r>t$ 就报警，若 $x+r\le t$ 就不报警，其余情况只需比较下一层与同一个 $t$。最后才算未截断均分。该等价式要求同一精度、有限输入和相同边界约定。它不恢复原均分，不提供提前停止件的完整连续分，更不保证在新产品上守住误报率。[U22 登记](../experiments/E001-budgeted-evidence/results/runs/20261226T220145Z-gpu39-4e274a5efc704bfa9d25468d642c2c73.json)
- **三层比较各自回答不同问题（workspace-inference）。** 同界同阈值的全算逐件检查报警与相等边界。与无界均分交叉使用两个正常阈值，区分评分和换阈值。最后与同品同退出次数的打乱策略和近等时固定深度比较，计查库、同步、均时和 P95。[正常池重分](../experiments/E001-budgeted-evidence/results/pools/REPORT.md)已显示阈值敏感，排序与报警需要分开。若交付还要求完整热图或排序，另计补算。

## 先隔离选择，再检验上下文

**本地协议（local-measurement）。** [K15 登记](../experiments/E001-budgeted-evidence/results/runs/20261226T221528Z-gpu39-6540df0acd64414ca084039cfa475689.json)和 [X01 汇总及父运行](../experiments/E001-budgeted-evidence/results/runs/20261226T223149Z-gpu39-cf7599f26d214c899b56d8f4a9d583aa.json)链接命令、环境、原始目录和快照。限定 gpu39、Qwen2.5-VL-7B-Instruct 视觉塔 `cc594898137f460bfe9f0759e9844b3ce807cfb5`、Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde` 的六品 C1 开发工件。392² 的 [Bridge.run](../experiments/E001-budgeted-evidence/earlywin/bridge.py) 在本图全量投影后，逐参考算同位 patch 余弦距离的窗内均值，取八参考最小值作为排序分。第 8、16 块前，对八件正常的**隐状态按位置先求均值，再归一化、投影并给 K 加旋转位置编码**。[Cached.kv_step](../experiments/E001-budgeted-evidence/earlywin/cached.py)保留 384 个现场 Q，在 784 个位置上以实时 K/V 覆盖已选行。未选处不产生供报警的缺陷分。逐件平均投影后的 K/V 是另一种干预。

**数值核查（local-measurement）。** [X01 第23块逐臂结果](../experiments/E001-budgeted-evidence/results/overview/X01-memory.csv)中，同品正常、遮蔽未选键、只置换未选 V、位置编码后成对置换、先移动内容再赋位置的微小 m14 分别为 .617、.474、.202、.617、.341。同品与成对置换的微小报警分别为 117、116，误报均为 11。[干预定义](../experiments/E001-budgeted-evidence/xcontext/change.py)区分了成对次序与内容位置。

**交叉反证（local-measurement）。** [X02 登记](../experiments/E001-budgeted-evidence/results/runs/20261226T223634Z-gpu39-53b56df65fdd43d2b78b69104b06b57c.json)在同批工件上将同样的选窗强制应用于正常库。[第23块交叉表](../experiments/E001-budgeted-evidence/results/overview/X02-factor.csv)中，同品相对异品的 m14 差，从完整库 .394、完整库限制可见位置 .372，降到查询和库采用相同受限路径的 .029。相对遮蔽三者为 .143、.149、.024。[逐查询重建正常库](../experiments/E001-budgeted-evidence/xcontext/matched.py)有额外开销。这削弱了将 X01 全部差距归于正常语义的解释。以下新问题另行交叉正常件的身份。

**解释（workspace-inference）。** 假设未选列共用同一掩码且随置换同步，任意成对置换矩阵 $P$ 满足 $\mathrm{softmax}(QK^\top P^\top)PV=\mathrm{softmax}(QK^\top)V$。成对置换应当是数值检查，报警计数有差时先查逐件差、正常极值和阈值附近的并列，尚未定位差异根因。只换 V 会破坏配对。键全零仍参与归一化，把 V 置零也保留注意力分母。应保留真正屏蔽键的对照。

**可执行的迁移比较（workspace-inference，未执行新试验）。**

1. 用事前顺序的一件正常工件初始化，每个待检件重置，严禁跨查询更新。另将其余正常件逐一作为模板，只报告敏感性。先按 [StreamDelta 式2](https://arxiv.org/html/2612.28013v1#S4.SS2)记 8/255 触发的实际刷新量，再按同分排序固定行数。二者分列。固定行数时用[相同配额](../experiments/E001-budgeted-evidence/earlywin/core.py)，四个 64 行窗、四个 32 行窗，16 行角窗无机会。完整图须作为盲区对照。
2. 同一供体下比较最大 patch 像素差、窗均差、投影余弦偏离、投影 L2 范数和固定中央。若做 STC 式选择，单列第一个块入层 K 与模板 K 的余弦排序和整图投影代价。分别锁住同一选窗，对比遮蔽、单件供体与八件隐状态均值。整图真实缺失 K/V 只作昂贵诊断，切勿当成可部署收益上界。
3. 每臂复用相同检索支持、相同预算和独立的 16 件训练正常重估标尺。报告微小 m14、逐品报警增减、正常误报、G02 可见性配对和定位。m14 衡量超过同品开发正常中抽取 14 件最高分的机会，不作为实际校准。再用共同阈值核漂移，保留固定深度和近等时小图。费用包括选窗、缓存更新与读取、查库和判决，另报每品缓存字节及建库摊销。单件对照若已相当，优先保留简单方案。

## 两个有反例的后续问题

以下为 `workspace-inference`，提出时尚未执行，后续以[研究树](../experiments/E001-budgeted-evidence/TREE.md)为准，不改变 [PLAN](../experiments/E001-budgeted-evidence/PLAN.md) 的边界。

**一、上下文的供体是否在帮助后续查找它自己？** 锁住八件共同给出的窗口和完整库编码路径。把 extra8 对半分成 A、B，以四件构成背景、四件构成检索库，交叉测 AA、AB、BA、BB。比较同源两臂均值与异源两臂均值，边际上两组供体和检索库出现次数相同。全遮蔽时背景应无影响。可枚举全部 35 个无序对半拆分，按工件汇总，不能把重复拆分计作新样本。若同源特别压低正常峰、异源仍保住 G02 和定位却丢掉排序收益，说明存在供体与检索的耦合。若异源也稳胜同库遮蔽，且同异源差近零，这一解释被削弱。四件库的结论须单列，尤其不能声称八件库也有同样强度。

**二、缺失区域需要逐个键值，还是只需要正确的注意力份额和少量代表？** 先在第 8 块每个查询、每个头上把全局输出精确拆成 $(1-a)y_{现场}+a y_{正常}$，两个 $y$ 分别在各自集合内归一化，$a$ 为正常键总权重。保持准确的 $a$，将正常部分换成与查询无关的均值。再反过来，固定训练正常估出的每头份额，保留真实的 $y_{正常}$。若后者保住检出而前者崩溃，撤回只校正份额的方案。诊断仍需全量键。只有诊断通过后才另测每个缺失窗压成一个或少数代表的真实开销，比较等代表数随机采样、均值与附加 $\log n$ 权重。按数量修正已有 [Token Merging: Your ViT But Faster，2022 arXiv v1 PDF p.4 式1](https://arxiv.org/pdf/2210.09461v1#page=4)（[ICLR 2023 录用记录](https://arxiv.org/abs/2210.09461v3)）先例，只在同键复制等条件下精确，异质键压缩必须实测。

## 检索记录与盲区

2026-12-27 通过 Web 关键词检索、原论文题名反查及 [StreamDelta §2.2](https://arxiv.org/html/2612.28013v1#S2.SS2) 顺查。先核 [跨课题索引](../../../../knowledge/research-reuse.md)、[已归档的分层视觉 KV](../../../archive/prefix-compatible-tiered-visual-kv/STATUS.md) 与 [按需展开方案](../../../archive/coarse-to-fine-feature-expansion/IDEAS.md)。检索词包括 `cross-image visual KV cache reuse across requests`、`ViT token reuse vision encoder static background`、`STC Cacher streaming video`、`asymmetric template search attention`、`SparseViT activation window pruning`、`normal keys values industrial anomaly detection`、`industrial anomaly reference token pruning`、`lossless early stopping tree ensemble`。来源优先 arXiv 指定版、CVF 会议版和期刊正刊。HTML 按章节与公式定位，不补猜页码。

本次按问题选读。未逐一核专利、闭源系统、各论文所有修订版和实际内核。[OpenReview R6d86jMO74](https://openreview.net/pdf?id=R6d86jMO74) 访问停在验证页，只记 `screened`，不据摘要判断其覆盖。现有材料无法证明跨独立工件的固定正常模板此前无人做过，也无法从视频或多模态预填结果推算本项目节省的毫秒数。
