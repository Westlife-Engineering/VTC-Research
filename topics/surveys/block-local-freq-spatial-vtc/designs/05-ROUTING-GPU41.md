# 工业图像中，哪些区域值得多留 token？

2026-12-14 · Tier 1 选读与 Tier 2 只读核查 · 研究设计草案。新增实验均为 `not-run`，没有分配实验编号或启动作业。下文论文原表为 `primary-paper`，本组历史结果及服务器快照为 `local-measurement`，判断与拟议设计为 `workspace-inference`，资源规划为 `estimate`。外部页面及代码核查日均为 2026-12-14。

**先做一个选择题。** 正常拉丝表面有强边缘，旁边有一道很浅的划痕。如果只给全图三分之一的 token，按纹理复杂度多给的名额，究竟落在拉丝还是划痕上？读里程表也有相同问题。找到显示窗之后，还要保住最容易读漏的小数点。第一轮固定总量和表示，逐步替换选区规则，观察选中了什么、答案怎么变、实际省了多少时间。

## 先读哪几篇

只读三篇就按下表前三行。读每篇时画出同一张图的三张图层，分别标出区域配额、实际保留的位置、出现错误的目标。这样可以区分预算分错、区内选错和信息保住后模型仍答错。

| 顺序与原文定位 | 读时要回答的问题 | 带回本课题的对照 |
|---|---|---|
| 1 · [S²Prune: Spatially Structured Visual Token Pruning for Multimodal Large Language Models](https://arxiv.org/pdf/2609.01224v1#page=4)，v1，WACV 2027 已接收，§4、[图 7 / 表 4](https://arxiv.org/pdf/2609.01224v1#page=8)、附 A，PDF pp.4–5、8、11–12 | 谁决定一个区拿几行，谁决定具体留下哪一行？Laplacian 响应的方差分配名额，递归切成子格，首个语言层前后特征变化的 L2 范数（ERC）选代表。表 4 固定配额，TextVQA 上随机为 44.9，末词注意力为 53.8，ERC 为 55.2。 | 最适合直接改代码。图 7 对应换分配器，表 4 对应换选点器。先复用这两个控制变量。 |
| 2 · [Foveated Compression: Selective High-Resolution Preservation for Token-Efficient VLMs](https://arxiv.org/pdf/2610.07729v2#page=5)，2026 预印本 v2，§§3–4、[附表 A5](https://arxiv.org/pdf/2610.07729v2#page=16)，PDF pp.5、7–8、16 | 已知最佳选区时还剩多少提升空间？九区选一的学习选择器比随机高 1.622 个宏平均点，比相近预算缩图低 1.378 点。事后选最佳区比学习选择器高 13.124 点。 | 同时放随机、缩图、事后最佳动作。只在小开发集枚举动作，估算学习选择器有没有上升空间。其问句消融仅差 −0.031 点。 |
| 3 · [HiFRA-AD: High-Frequency Residual-Aware Sparse Refinement for Unsupervised Industrial Anomaly Detection](https://www.mdpi.com/2073-8994/18/11/1922)，Symmetry 2026 正式 HTML，表 10、17 | 如果首轮粗看完全漏掉了缺陷，后面的精读还能补多少？默认选四个区域，对小且响应弱的缺陷，平均覆盖面积仅 28.5%，达标覆盖召回为 33.3%。 | 工业异常检测的失败分析。分开报覆盖和最终检出，按大小、初始响应分层。该文覆盖率的分母是缺陷面积。 |
| 4 · [Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs](https://arxiv.org/html/2610.18399v2)，2026 预印本 v2，图 3、§4、[表 4](https://arxiv.org/pdf/2610.18399#page=12)，PDF pp.5–9、12 | 找到目标后还要留下什么？读指针需要轴心、刻度、单位。关注表 4 在一级 224 行、二级规则固定时，怎样划分粗上下文、图像细节和问题细节。 | 当定位好、转录差时，检查粗上下文与细节各占多少。表 4 的 RefCOCO+ 与本组 RefCOCO 分开读。 |
| 5 · [How Far Should a VLM Rely on the Query?](https://arxiv.org/pdf/2612.10361v1#page=3)，ReCaP，2026 预印本 v1，图 2 和 §4.1，PDF p.3 | 在没有缺陷的图上询问划痕，会把路由引向相似纹理吗？文中同一个 DPP 关闭或打开问题权重，对目标存在和缺失两组出现相反方向。 | 固定给模型的真实问题，只换路由器读到的文本。正常件、异常件分列误报与漏报。这一工业假设尚待检验。 |

四路调研中，[第 2 路](../literature/02-BLOCK-MECHANISM-AND-ROUTING.md)最适合作主线，因为能用框和掩码直接检验哪块拿到了预算。[弹性配比](../../elastic-freq-spatial-interface/SYNTHESIS.md)用于下一步问不同图该花多少，[金字塔](../../freq-vs-feature-pyramid-vtc/SYNTHESIS.md)用于检验细节是否早在末层前丢失，[小波](../../wavelet-geometric-vtc/SYNTHESIS.md)留到固定选区后比较纹理表示。先做原[研究机会](04-RESEARCH-OPPORTUNITIES.md)的第 3 项，再按结果接第 1 或第 4 项。

## 之前两项复现到底留下了什么

[12 月 8 日计划末段](../experiments/PLAN.md)记录了顺序调整。首批改做两项作者发布路径，原拟在 gpu39 做的 TRODO 四臂延后。质量与后续测速均已有结果。旧文件未完整列出当时四臂的运行配置，下文另列本次四臂设计。

| 已验收的对照 | 观察 | 对后续有什么用 |
|---|---|---|
| Bifocal，LLaVA-1.5-7B，576 → 前 16 层 224、后 16 层 32，层均 128 | RefCOCO testA 64.416% → 65.706%，541 条变对、468 条变错。OCRBench 314 → 224 / 1000，8 题变对、98 题变错。压缩档低于论文 262 共 38 分，短答提示在百题诊断中改变结果，原始分差仍未定位。 | 提供保留整体布局与局部细节的参照。两库是不同样本，需在同一张表上配对记录显示窗覆盖、各字符覆盖和整串得分，才能定位故障。 |
| S²Prune，Qwen2.5-VL-7B，首层读 576，后续 27 层各 64 | MMBench EN dev 87.387% → 84.546%，80 题变对、203 题变错。论文压缩档 84.6%，dense 88.7%。POPE adversarial 全部 3,000 题，F1 从 83.48% 降到 74.10%，TP 从 1,109 降到 904，FP 从 48 降到 36。 | 已有物理删行、缓存和 M-RoPE 验收路径。存在性问答中少了 12 次误报，同时少了 205 次正例命中。工业筛查要单看漏检，尤其是小、弱目标。 |

来源为[逐题质量对账及运行路径](../experiments/REPORT-GPU41.md)、[延迟与完整 POPE 质量](../experiments/REPORT-GPU41-LATENCY.md)。TextVQA 上 Bifocal 层均 128 的 prefill / 首 token 时间（TTFT）加速为 2.52× / 1.79×。POPE 上 S²Prune 64 为 3.31× / 1.32×，192 为 1.66× / 1.16×。各取同卡同任务 dense 配对，计时题各 100 道。测速只出一个 token，完整读数需另测自然生成。两者的宿主、任务、分辨率和删行时点不同，无法据此排优劣。

还有一组可以省下的工作。[E003 已在 LLaVA 上做过 MQT、TokenPacker、VisionZip 和 CDPruner](../../../projects/fourier-backbone-landscape/experiments/E003-llava-baseline-comparison/DIAGNOSTICS-REPORT-GPU39.md)。其中 VisionZip 与 CDPruner 原版在标准 UNC val 的定位得分只有 3.89% 和 4.38%，应结合 E004 的位置映射诊断看。单卡 3090 计时也已[归档到 c15e656](https://github.com/Westlife-Engineering/VTC-Research/commit/c15e656446aef6deeb6354e79fc19b307aba5b21)。这次新增的是 Qwen 宿主与路由诊断。MQT、TokenPacker 和 Fourier 的适配权重留在独立系统比较。

## 外部 baseline 怎样选

优先选能回答不同机制问题，且有两个独立团队明确在同宿主重跑的方法。这里的“重跑”指团队自行执行，未要求对齐原论文每一分。引用次数、GitHub 星数和转录表格均不计。以下三项均免训练。

| 排序及论文 | 能检验什么 | 可核的第三方执行 |
|---|---|---|
| 1 · [DivPrune: Diversity-based Visual Token Pruning for Large Multimodal Models](https://arxiv.org/pdf/2503.02175v1#page=4)，CVPR 2025，核 v1 §3、算法 1，PDF pp.3–4 | 按余弦距离贪心最大化最小距离，不看问句或显式空间格。检验视觉特征多样性本身能保住多少异质小目标。 | 下列 IWP、ST-Pruner 均重跑。另有作者仓库列出的 MMTok 移植和 EADP 公开实现。 |
| 2 · [Beyond Attention or Similarity: Maximizing Conditional Diversity for Token Pruning in MLLMs](https://arxiv.org/pdf/2506.10967v2#page=5)，CDPruner，NeurIPS 2025，核 v2 §§3.2–3.4、4.5，PDF pp.4–6、8 | 用问题加权的行列式点过程（DPP）选互补证据。比较 CDPruner 与同一 DPP 的全 1 权重，才可估计问题贡献。直接和 DivPrune 比还换了选集目标。 | IWP、ST-Pruner 均重跑。第三方另报告 [OCRBench 和 TextVQA 未对齐](https://github.com/Theia-4869/CDPruner/issues/13#issuecomment-3099597495)。 |
| 3 · [An Image is Worth 1/2 Tokens After Layer 2](https://arxiv.org/pdf/2403.06764v3#page=7)，FastV，ECCV 2024，核 v3 §4.1、表 1，PDF pp.7–9 | 语言层注意力做全局 Top-K。只在需要回答“语言模型看过两层后能否追平空间规则”时追加。 | IWP 明确重跑。[S²Prune 表 3、S1、S2](https://arxiv.org/pdf/2609.01224v1#page=13)有实测计时、跨预算选点统计与质量行。后者可证运行，未确认整张质量表的每格来源。 |

两组独立重跑的出处如下。

- Lee 等，[IWP: Token Pruning as Implicit Weight Pruning in Large Vision Language Models](https://arxiv.org/pdf/2604.00757v3#page=7)，2026，核 arXiv v3，PDF pp.7–8，§6.1 Implementation Details 明确重跑所有基线，表 4 是 Qwen2.5-VL-7B 图像表。三种方法均在，使用 FlashAttention 2 与 lmms-eval。
- Shin 等，[Don’t Ask the LLM: Visual Token Pruning with Spectral Structure and Semantic Relevance](https://arxiv.org/pdf/2610.38303v1#page=7)，WACV 2027 已接收，核 v1，PDF p.7 表 4 及紧随正文明确说明 1008² 同设置重跑，含 DivPrune、CDPruner。任务为 GQA、SQA、POPE。两组证据支持选作常用对照，672² 和工业数据上的表现待测。

## 代码核对中发现的影响

下列链接锁定本次静态核读的上游版本。主比较复用同一套 Qwen 输入和解码，按原始方法移植选点，标注为本组适配。逐项复现论文表分另设协议。

1. [DivPrune 官方 LLaVA 路径](https://github.com/vbdi/divprune/blob/799e2d950aa01ba7860907f5a6d86061f885dca6/LLaVA/llava/model/llava_arch.py#L152)的 `DivPrune` 先找最近邻距离最大的点，再逐轮取离已选集合最远的点。调用处写死前缀 35；Qwen 从真实 image token 掩码定位。优先按 [EADP 的 DivPruner.divprune_core](https://github.com/SJTU-DeepVisionLab/EADP/blob/e1a08801461c181871b9ff1cb0803b8e9966f083/Qwen_vl/model/divpruner.py#L36)用 merger 输出打分并按原位置排序，记录重复和并列。[MMTok](https://github.com/Ironieser/MMTok/blob/8e2686836ed5bbe05d064f1d1c20e50c73c70b94/mmtok/qwen/modeling_qwen2_5_vl_mmtok.py#L65)用 merger 前四行均值打分，再[取合并后的行](https://github.com/Ironieser/MMTok/blob/8e2686836ed5bbe05d064f1d1c20e50c73c70b94/mmtok/qwen/qwen2_5_VLmodel_mmtok.py#L162)，另有防重复掩码。两种特征空间分开记。
2. [CDPruner 官方 encode_images](https://github.com/Theia-4869/CDPruner/blob/9541616c40fcd5625de1cdb8ea6c33c129eb7864/llava/model/llava_arch.py#L141)走 LLaVA，相关性取负。[作者解释](https://github.com/Theia-4869/CDPruner/issues/9#issuecomment-3067742257)明确此反转只用于 LLaVA 的 CLIP。Qwen 按式 5 用投影视觉向量与指令词嵌入均值的正向余弦，再按论文归一化并做 DPP。[EADP 的 CDPruner.forward](https://github.com/SJTU-DeepVisionLab/EADP/blob/e1a08801461c181871b9ff1cb0803b8e9966f083/Qwen_vl/model/cdpruner.py#L64)对 Qwen 也取负，[生成入口](https://github.com/SJTU-DeepVisionLab/EADP/blob/e1a08801461c181871b9ff1cb0803b8e9966f083/Qwen_vl/VLMEvalKit/vlmeval/vlm/qwen2_vl/model_fixed_res.py#L393)只显式传重组嵌入和 mask。按[作者位置说明](https://github.com/Theia-4869/CDPruner/issues/10#issuecomment-3067757043)保留原坐标。小样本单独切换符号、位置，检查分数范围退化、非有限数及选择变化。
3. [FastV 的 LlamaModel.forward](https://github.com/pkunlp-icler/FastV/blob/d1659729b5bf1be225e99ee15783deeea80f63b1/src/transformers/src/transformers/models/llama/modeling_llama.py#L728)物理删行分支按上一层末词注意力的多头均值选点，论文 §4.1 描述为来自其他 token 的平均。若追加，按代码版在两层后删，记录冷启动和缓存行为。原 in-place 分支注明不支持 KV cache，Qwen 多步生成需单验。
4. [CDPruner 表 4](https://arxiv.org/pdf/2506.10967v2#page=8)和[作者预处理说明](https://github.com/Theia-4869/CDPruner/issues/13#issuecomment-3093402242)为补方后 1008²、1296 → 512 / 256 / 128，Torch 2.7.0、Transformers 4.51.3、VLMEvalKit。[EADP 依赖](https://github.com/SJTU-DeepVisionLab/EADP/blob/e1a08801461c181871b9ff1cb0803b8e9966f083/Qwen_vl/requirements.txt)为 2.8.0 / 4.57.1 / flash-attn 2.8.3。服务器现有 S²Prune 环境适合共用协议。若要对原表，另建隔离环境，先验 1296 dense 与 OCRBench，再做 512。这个扩展不计入下述首轮。

## gpu41 现场与可复用范围

2026-12-14 00:24:59、00:31:02 及 00:36:09（UTC+8）只读 SSH。8 张 RTX 3090，均为 1 / 24576 MiB、0% 利用率，驱动 620.70.06。共享盘 /home 可用 890 GiB，/tmp 所在分区仅 5.6 GiB。缓存、日志及临时文件放 /home。开跑前重查，空闲快照不预留卡。

| 本人目录下的资产 | 查到什么 | 对这次的意义 |
|---|---|---|
| `~/vtc-envs/block-local-official/s2prune` | Python 3.10.18、Torch 2.4.1+cu121、Transformers 4.49.0、Accelerate 1.0.1、PyArrow 17.0.0 | 首选环境。可沿用 Qwen 手写前向和本地评分器，新选择器接口待写。 |
| 同级 `bifocal` 与 `~/vtc-envs/fourier-llava/env` | 前者 Torch 2.11.0 / Transformers 4.54.0，后者 2.5.1+cu124 / 4.40.2。另有 e007-train 与 e008-train/site，后者含 Transformers 4.51.3 | 保持隔离。E008 是额外包目录，不能据版本号推定 CDPruner 原环境齐备。 |
| `~/vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct` | 5 片和索引，沿用[资产锁](../experiments/ASSETS.md)的 `cc594898137f460bfe9f0759e9844b3ce807cfb5` | 7B 有原实测和外部重跑证据，优先校准。 |
| `~/vtc-assets/models-by-rev/` | Qwen2.5-VL-3B-Instruct@66285546d2b821cf421d4f5eb2576359d3770cd3、Fourier-Qwen2.5-VL-3B-0.67@efa34af7f4a8a63503d700e5e8595235960f8a67，各两片。另有 LLaVA-1.5 7B/13B、CLIP-L/14@336、Fourier-LLaVA 7B 四档与 13B-144、MQT-7B、TokenPacker-7B-144 | 3B 是工业落地复核宿主。其 36 层、宽度 2048，7B 为 28 层、宽度 3584，须重新验位置与缓存。适配权重单列。 |
| `~/vtc-assets/baseline-sources/gpu41-official/` | [S²Prune](https://github.com/yuanyuanjia71-spec/S2Prune/tree/de3e6d497bc03e286c29fd79a3e443d76864a140) 的 `s2prune/{allocation,qwen,data,metrics}.py` 和 [Bifocal](https://github.com/EIT-NLP/Bifocal/tree/e50d76571ac933e641d8259f0f5e6c80953d9d85) 的 `bifocal/selection.py` 等。两个 checkout 各有三份跟踪文件改动。读取时 `git diff | sha256sum` 分别为 `a5dae6389d3247afbf6a6e9e4ef283976c888ff4702723f8bc271f88323bbd12`、`804bacbc5bc13567f8acdfbae3fc6a3e35811adf4649fb1abb347f875ee0fd97` | 先保存实际补丁，保留原入口。此次核对目录、分片、配置和源码，未重算所有权重哈希或加载模型。 |

**数据与评分。** 服务器原记录位于 `~/vtc-runs/block-local-freq-spatial-vtc/`，下表的历史验收只适用于旧配置。新实验的每个数据接口都要经过样本 ID、分母、标签和评分单测。

| 数据位置和版本 | 可以回答的问题及缺口 |
|---|---|
| `gpu41-latency-20261209/data/verified.json` 下记录的 TextVQA val，`lmms-lab-encoder/textvqa@9c0699cd19768ac5ab97568f6b3cbac4c0062884`，3 片，v0.5.1 标注 5,000 问 | 文字细节代理。需将 parquet 图按 ID 对齐本机 loader。用 S²Prune `score_sample / vqa_soft_score` 的 min(匹配数/3,1)，标清本地口径。 |
| 同目录 POPE adversarial，`lmms-lab-encoder/POPE@4db1276663dfa5eb8ad16a52d24c31a09e470896`，500 图 × 6 问 | 用 `POPE-native` 的[官方题文](https://github.com/RUCAIBox/POPE/blob/08d957b917e5a378a2f99d35b6293c536a66298b/output/coco/coco_pope_adversarial.json)和已核图像。镜像有 57 条转录差异。用 `pope_statistics`，另报无效答案数及把无效计错的分组准确率。 |
| `~/vtc-assets/block-local-official/` 的 MMBench EN dev 4,329 问和 RefCOCO testA 5,657 条表达，版本见[固定清单](../experiments/ASSETS.md) | MMBench 用作者 `extract_choice` 做旧分回归。RefCOCO testA 可做定位扩展，Qwen 需另验坐标解码和映射。 |
| `~/vtc-assets/datasets/fourier-llava-snapshots.json` 和 `cache/hf-hub` | 已有 OCRBench test、DocVQA validation、GQA testdev balanced 图及问、ScienceQA-IMG test。OCRBench 冻结作后续读字检查，复用[锁定的评分器](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/a863517758764b2da7be0b5649d68fa744ab73e6/lmms_eval/tasks/ocrbench/utils.py)，其余暂不扩量。 |
| 工业源 | 已查的本人资产与 HF 缓存中未找到 TRODO、KolektorSDD2、RealGauges、MVTec、VisA 或 MMAD 成套目录。工业文件、许可适用范围、分组与评分尚待验收。 |

**状态。** 本次各论文均为 `partial`，实读部分见页码。S²Prune 与 Bifocal 旧协议为 `core-path-verified / ready / bounded-repro-verified / passed`，依据为上方两份旧报告。DivPrune、CDPruner 和备选 FastV 已静态核到上述核心实现，新增 Qwen 接口尚未实现，状态为 `core-path-verified`（仅链接的源码） / `requirements-listed / not-run / n/a`。新配额消融、3B 迁移和通用数据新接口为 `unchecked / requirements-listed / not-run / n/a`。三个工业源的新评分器均为 `unchecked / blocked / not-run / n/a`。拟议命令均为 `unverified`。

## 首轮计划，把路由拆开测

**共同协议。** 冻结 Qwen2.5-VL-7B-Instruct，沿用 S²Prune `prepare_input` 的 RGB 双三次直接缩放到 672²，配额仍按未缩放原图计算。单图、B1、BF16、eager、seed 42。固定 `format_prompt` 和 Qwen 聊天模板，TextVQA 短答，POPE 仅 yes/no，MMBench 仅选项字母。贪心、作者停止规则、生成上限 1024，单独记录实际长度。每臂独立进程。主档 192/576 = 33.3%，第二档 128/576 = 22.2%，64/576 = 11.1% 只作压力参照。

| 组别 | 比较 | 结论范围 |
|---|---|---|
| 0 · 先验收 | 原生 dense ↔ 手写 dense，有旧预测的 MMBench 和 POPE 用 S²Prune 64 ↔ 冻结预测。另将图像无重复地错配给其他问题。 | 每任务取 8 条已有 ID。核预处理、首词 logits、前 8 步有缓存与无缓存解码、所有视觉行和 KV 长度。错图对照在开发集上若无下降，先检查任务与接线。 |
| 1 · 首层后的空间选择 | A 全局 ERC 前 192。B 在 9×9 区内均分 192，递归细分并以 ERC 选点。C 原版 S²Prune，Laplacian 分配 + 同样的递归与 ERC。D 复用 C 每区配额，区内直接按 ERC 取满。 | 全部首层看 576，后 27 层看 192。C−B 衡量按复杂度分配的收益，C−D 衡量强制子格覆盖，C−A 是整体效果。B 每区 2 个、余 30 个用预定图像 ID 哈希顺序分配，避免余数固定偏向左上。 |
| 2 · 入口删行 | E DivPrune、F 无条件 DPP、G CDPruner，均用同一批 merger 输出，入口及全部层留 192。 | G−F 检验问题权重。路由只看问题正文，模型仍用相同完整提示。附加同图换问或打乱路由文本。与组 1 只比较完整系统的质量、时间和分层预算。 |
| 3 · 扩展条件 | 仅在组 1 / 2 有可重复的取舍时，保留 dense、C、最佳外部对手和最有信息的控制项，补 128 档。若关注语言层注意力再引入 FastV。 | S²Prune 默认 128 同时换到 8×8，预算因果分析另锁 9×9。确定部署价值时增加等实测 TTFT 的缩图。 |

**抽样和验收。** 手写 dense 也跑同一开发集。先从 TextVQA val 选 64 张图、POPE adversarial 选 32 张图，各取同图全部问。按原图分组，去除回归组及其同图样本，用 SHA-256(seed、来源、图 ID) 排序取前缀，固定文件清单；POPE 应有 192 问。既往见过的基准作开发诊断。各臂 ID、参考答案、位置和输出顺序逐项对齐。记录选点、区域配额、真实 K、M-RoPE 三轴位置、前后各层 KV、逐题转移及按图聚类区间。若候选重复、错位、出现 NaN、dense 不能对齐，停止该臂。若信号不清，先查逐题差异与区间，再决定扩量。正式表分另跑完整 split，不能将切片外推。

**只供授权后使用的旧入口检查命令**（`unverified`）。需外部设置空闲卡号 GPU 与全新目录 RUN，首条只做 MMBench 入口检查，不代替分组抽样。新增 A/B/D/E/F/G 和工业评分器仍需实现。

```bash
cd "$HOME/vtc-assets/baseline-sources/gpu41-official/S2Prune" || exit 1
DATA="$HOME/vtc-assets/block-local-official"
CUDA_VISIBLE_DEVICES="${GPU:?}" "$HOME/vtc-envs/block-local-official/s2prune/bin/python" \
  scripts/evaluate.py --model-path "$DATA/Qwen2.5-VL-7B-Instruct" \
  --dataset MMBench --data-root "$DATA/MMBench" --split dev --mmbench-lang en \
  --budget 192 --device cuda:0 --seed 42 --max-images 8 --max-new-tokens 1024 \
  --output-dir "${RUN:?}/mmbench-192-check"
```

## 工业验证，先看原模型能否看清

先做 **TRODO 读数和 KolektorSDD2 缺陷**，用同一批工业图将通用筛查里的关键对照移到 3B。先在 7B 和 3B 各做 dense，若 3B 看不清而 7B 能完成，就保留 7B 研究路由，单列 3B 的能力缺口。给原图、等比例补方和标注裁剪分别做诊断，标注裁剪只估计读出上限。工业主协议在开发集锁定一种几何映射，按原坐标逆映射掩码，报告落在补边上的名额。

- [TRODO v1](https://data.mendeley.com/datasets/6y8m379mkt/1)，CC BY 4.0，[论文 §2.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8424208/)给出显示框、逐字符框、小数点及 X 类。先按仪表实体或可核模板留组，按机械滚轮、数字屏各取至多 32 张开发图。固定提示只转录里程，保留前导零和小数点。逐字符框与里程标签冲突先登记，另报不可判定数。统计字符覆盖、整串准确率、字符错误率和小数点遗漏率。空输出判错。
- [KolektorSDD2 官方划分](https://vicos.si/resources/kolektorsdd2/)，CC BY-NC-SA 4.0。只从 train 取最多 32 正、32 负做排查，按可核工件、近重复分组。独立保留 test 的 110 正、894 负。用固定“表面是否存在缺陷”问题，比较 Yes 与 No 完整候选串对数似然差，报图级 AUROC 和按开发集正常件标定阈值的召回及实际误报率。独立正常件不足时只报原始计数和区间。用掩码算目标区域与保留网格的面积交集占比，另报强反光、正常纹理、弱响应小缺陷。图级判断、选区覆盖、逐实例检测分列，后者需要独立检测输出。
- [RealGauges](https://www.jjcvision.com/projects/gauge_reading.html) 作为指针表后续验证。按实体留表，核对[读数修订与分组](../literature/03-QWEN-BLOCK-INTERFACE-AND-INDUSTRIAL-DATA.md)，报告逐表返回率、容差内率和物理单位 MAE。TRODO 的整串准确率只代表滚轮和数显。

**接回 block + freq 的四臂。** 在 24×24 个 merger 后视觉位置上分 36 个 4×4 块，选 4 块各留 16 行，其余 32 块各留 4 行，合计 192。固定原始空间锚点和行序。四臂为「均匀分散选区 / Laplacian 选区」×「余块四象限均值 / 局部正交 DCT 留左上 2×2 系数再逆变换、取同四个锚点」。均匀规则每象限一块，具体位置由图 ID 固定。四臂共享同批特征和读出，DCT 在各通道的 4×4 空间网格上做。另设随机选区、真值覆盖最大选区和等 TTFT 缩图作诊断。真值只给覆盖上界。要测学习路由时，先固定余块编码，按同一数据和训练量比较规则与轻量头，不使用终评标签。

**如何决定继续方向。** 若目标覆盖低、真值选区能救回答案，优先做路由训练。若覆盖高、压缩后仍错，检查坐标与余块表示。若 full dense 也错、裁剪能救回，转向更高输入分辨率或局部取源。若 DCT 在两种选区下都没有稳定改善，优先保留更便宜的空间表示。若相近时延缩图追平，当前方案缺少部署优势。

## 资源与交付边界

- 第一轮只含通用开发集上的组 0–2。建议最多 4 张当时空闲的 3090，每卡一臂，质量 OOM 转双卡分层并把对照同步改为同映射。每臂约数百问，参考旧机 576/192 单题约 0.47/0.40 秒到首词，外加加载与自然解码，估每臂 5–15 分钟、两批约 10–30 分钟纯评测。旧单卡测速 192 档 NVML 为 17.528 GiB，考虑生成与路由临时张量，先按单卡 18–23 GiB 预留，首轮量峰值。建议软提醒 2 GPU·h，硬上限 3 GPU·h、墙钟 60 分钟、新增 5 GiB，先到即停。只存索引、分数、少量示例与日志，首轮不缓存全部特征。软件适配工时、工业下载、全量和训练另计。
- 正式计时单卡独占、同卡交替，固定 10 题预热、100 题计时；测内存 RGB 至首 token、完整自然回答、视觉塔、路由、prefill、生成长度、P50/P95、峰值显存。CUDA 同步，profiler 另起进程，单卡 OOM 留档跳过。等时缩图只用开发集搜索，若没有可匹配点，报告相邻点。缓存特征的离线试验不用于部署计时。
- 启动前按[复现规范](../../../../protocols/reproducibility.md)登记实验并确认范围。逐次保存命令、软件锁、源代码及补丁哈希、数据清单、逐题预测、选点与失败证据，写入 gpu41 本人新的 run 目录。静态复核已确认两组第三方重跑，修正了“全局 ERC 对完整 S²Prune 能单独证明配额收益”的归因，加入 B、D。新增接口、同图位置对齐、工业分组和实测成本仍待验证。
