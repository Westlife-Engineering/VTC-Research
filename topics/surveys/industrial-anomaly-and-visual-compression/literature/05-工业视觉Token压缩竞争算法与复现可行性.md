# 工业视觉 Token 压缩竞争算法与复现可行性

2026-12-17 · Tier 1 文献调研与 Tier 2 静态核查 · [专题入口](../README.md) · [现有对照协议](04-竞争方法与实验对比协议.md) · [研究假设](../../../projects/industrial-visual-routing/IDEAS.md) · [E006 草案](../../../projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/PLAN.md)

**对 E006 威胁最大的是三个不同的先例。** 在工业任务上，AnoPrune 附表 C 已经做过单图、无位置提示、按正常库偏离度选点的 VisA 报警。在数学形式上，ST 从第二步起是以异常度为重要性的最大边际相关性选择（MMR），IDPruner 已将它用于视觉 token。在视觉塔内，ADoRe 已经用图内正常参照和跨层秩平均做免训练剪枝。若只能优先补一个工业比较，选 **PatchCore 热图驱动的同预算选点**，与专用 PatchCore224 和 DINO192 分列。若要主张新的选点公式，优先补 **同一异常分、不同首点和归一化的 MMR**。

**当前 score 算照搬 KeepAD 吗？** 从公开算法和现有实现看，没有足够依据认定抄袭，两套规则在打分输入、对已选集合的依赖和选点粒度上都不同。KeepAD 第 12 层确有“视觉分＋带权异常分”，第 8 层也保护局部覆盖。它学习原型和打分器，按块保留证据。我们用到已选集的最小距离、到正常库的距离，逐点更新，并只撤回邻近重复证据的异常加分。两者对相邻点甚至可能作出相反决定。**原创性压力更大的是 ST 的 MMR 结构和 AN16 的正常库排序。** 写论文应明确归因这些来源及 KeepAD 的覆盖思路。算法对照能判断机制相似性，文字、代码来源和引用行为需要各自的证据。

阅读时可从 [§1 竞争总表](#map) 跳至 [§2 公式与查新](#score)、[§3 AnoPrune 全部异常对照](#ano)、[§4 工业直接竞品](#industry)、[§5 检测器和视频原作](#variants)、[§6 可复现性](#code) 或 [§7 E006 分级](#recommend)。

<a id="map"></a>
## 1　竞争方法总表

先区分三个决策。**语言模型看哪些行**，**视觉塔在哪一层停止算哪些位置**，**检测器和语言模型各自负责什么**。同一方法可能在选题上直接竞争，却无法在同一列填上 192 行的成绩。

| 原作或实际比较行 | 位置、信号与输出 | 训练和正常信息 | 预算与首要证据 | 对 E006 的裁决 |
|---|---|---|---|---|
| AnoPrune · MMAD | 全视觉塔后，中层偏离 × 参照相似度，保留原行和坐标 | 冻结，按类正常库＋一张输入参照 | 双图各留 5%–25%，可加位置提示 | 最直接的工业 MLLM 竞品。AP192 只迁移查询分 |
| AnoPrune · VisA-D&R | 同一插点，直接取偏离最高的查询行 | 冻结，有库，无输入参照 | 单图动态，均值 1,246→89 | **最接近 AN16 的公开实证**，见附表 C |
| PatchCore map selector | 外部异常图给查询行排序，语言侧仍看原行 | AnoPrune 自行适配，外部正常库 | 原表沿用 AnoPrune 的逐图预算和参考裁剪 | 直接对手，现有纯检测行未覆盖 |
| SETS 两行、LAVIDA 一行 | 同位差分硬选，或密度中心融合 | AnoPrune 移植视频模块，未带原训练 | 同表 3，参考图角色不同 | SETS 是廉价参照对照，融合需另评 |
| KeepAD | CLIP 第 8/12 层，局部保底、原型风险、整块剪枝，稀疏坐标回填 | 训练头和选择器，跨域 | 分层、自适应，六个工业库 | 工业早剪和局部完整性直接竞品 |
| ADoRe | ViT 连续三层，截尾均值偏离、累计秩，退出位置置零 | 剪枝免训练，宿主及校准另计 | 总剪除 50%–80% 等，图/像素指标 | 无目标库选点的强对手，A3 查新必读 |
| Fast-ZSAD | 视觉塔按 patch 早退，校正深层幸存特征 | 跨库蒸馏路由器 | 30% 深算，其余走浅层 | “只把算力给可疑格”的直接先例 |
| VMAD / LTC | 视觉投影器下采样，局部跨层注入，另接 SAM | 训练投影器、结构对齐及 LoRA | 表中 576→114 行，语言 TPS | 学习型工业压缩接口直接竞品 |
| S³AD / SGSA | 重建网络内选 query，稀疏更新后回填 | 正常样本教师–学生训练 | 稳态一半 query，K/V 全长 | 专用检测内部加速，单列 |
| Triad / EG-RoI | 专家热图选原图局部，池化后与全局拼接 | 微调，多种专家和正常参考设置 | 最多四块，部分版本追加输入 | 高清重读直接竞品，非固定长度剪枝 |
| PatchCore、AnomalyDINO | 正常库检索，直接输出图分与异常图 | 冻结骨干，需目标产品正常样本 | 原作没有语言 token 预算 | 工业质量与代价参照 |
| AnomalyDINO Map Selector | 迁移异常图，选原 Qwen 行 | 外部 DINOv2，复用正常图 | E006 的 DINO192 | 本项目派生系统，未在 AnoPrune 表中出现 |
| DivPrune、IDPruner、ZOO-Prune、AnchorPrune | 最远点、加法 MMR、乘法加权、保护后扩展 | 通用视觉或文本条件，部分需要学习的评分头 | 通用 VQA，不具备统一工业结果 | 分别约束 D、ST/λ、D2、D3 的原创性 |
| EAGLE、MMAD PatchCore-BBox、ViPDA | 额外提示、框图、注意力干预或答案校正 | 专家或适配器 | 可能增加输入 | 评估外部证据和读出，单列 |

下文论文正文、表和附录为 `primary-paper`，官方源码为固定快照静态核查。跨论文归类、推导、优先级及新移植方案均为 `workspace-inference`。本地历史结果标 `local-measurement`。原文的百分比依各自分母解读，pp 表示百分点。论文表中其他团队的行只按该表转述。

<a id="score"></a>
## 2　把 score 拆到能够逐项比较

### 2.1　ST 与 MMR 的精确关系

以 [E005 的 select、_anomaly、_neighbors](../../../projects/industrial-visual-routing/experiments/E005-divprune-anomaly-routing/selector.py) 和 [E006 实现说明 §2–4](../../../projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/IMPLEMENTATION.md) 为准。$x_i$ 是单位化 merger 行，$M$ 是同产品正常库，$S$ 是已选集合，$N_i$ 是八邻域。对未选位置有

$$
D_i^0=1-\max_{j\in S}x_i^\top x_j,\quad
A_i^0=1-\max_{m\in M}x_i^\top m,\quad
C_i=\max_{j\in S\cap N_i} A_j^0[x_i^\top x_j]_+,
$$

$$
s_i=D_i(S)+\lambda[A_i-\beta_i(S)C_i]_+ .
$$

空邻域的 $C_i=0$。首点的 $D_i^0$ 用它离**其余候选格**的最近距离。V 只用多样性分，AN 只取异常分前 K，ST 用 $\lambda=4,\beta=0$，DY 用 $4,1$。表中单独名为 D 的历史对照指全留 576 行。

**对任意非空 S，ST 的排序等价于** $\arg\max_i\{\lambda A_i-\max_{j\in S}\cos(x_i,x_j)\}$。这正好可以写成 IDPruner 的 $wI_i-(1-w)\max_j\cos(x_i,x_j)$。若直接用同一原始 $A$，则 $w=\lambda/(1+\lambda)=0.8$。若 $I=(A-A_{\min})/R$，$R=A_{\max}-A_{\min}>0$，则 $w=\lambda R/(1+\lambda R)$。所以**固定 4 在归一化坐标上对应随图变化的权重**。上式采用理想 min–max。若分母加 $\epsilon$，折算 w 时把 R 换成 $R+\epsilon$。常数图应回退多样性并记录。这个恒等式要求同一 S、特征、单步更新和并列规则。IDPruner 先选最重要的点，ST 首点还看孤立度。不同首点足以改变整条轨迹。

| 先例 | 核心机制与实证定位 | 创新风险 |
|---|---|---|
| [DivPrune，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Alvar_DivPrune_Diversity-based_Visual_Token_Pruning_for_Large_Multimodal_Models_CVPR_2025_paper.pdf#page=4)，PDF pp.4、6，印刷 9395、9397，算法 1、表 1 | 最大化最小余弦距离。LLaVA-1.5-7B 表中 3.228→0.512 TFLOP，GQA 61.96→56.85、POPE F1 85.84→86.02 | V 继承原始多样性规则，任务条件可能改变收益方向 |
| [IDPruner: Harmonizing Importance and Diversity in Visual Token Pruning for MLLMs，2602.13315v1](https://arxiv.org/pdf/2602.13315v1#page=4)，2026 作者稿，pp.4–6 §3.3、§4.1–4.3、算法 1、表 1 | VisionSelector 学习重要性，min–max 后做 MMR。Qwen2.5-VL-7B 保留 25%，通用图像任务表列相对均值 95.18%，DocVQA 94.90→93.16 | ST 的加法结构已有直接先例。以异常分代入是可解释的任务改造 |
| [ZOO-Prune: Training-Free Token Pruning via Zeroth-Order Gradient Estimation in Vision-Language Models，CVPR 2026](https://aim-skku.github.io/ZOO-Prune/)，[作者稿 v4](https://arxiv.org/pdf/2509.24837v4#page=5) pp.5–6 算法 1、表 1–2 | 投影器双侧扰动，求差商向量范数均值，归一化敏感度乘最小距离，空集距离置 1。原作也测 Qwen2.5-VL-7B，留 20%/10% 表列相对均值 96.2/90.8，工业移植见 §3.2 | D2 已有乘法近邻，换异常秩及保留加性项需分解 |
| [AnchorPrune，ECCV 2026 录用表](https://eccv.ecva.net/Conferences/2026/AcceptedPapers)，[v5](https://arxiv.org/pdf/2607.07033v5#page=8) pp.5–8 式 21–24、p.12 表 3 | 按相关性排序与新颖性自定保护数，初始化 $S=S_{\rm rel}$，再最大化 $p_iD_i(S)$。Qwen2.5-VL-7B，1,296→256/64，七任务相对成绩 93.5/80.8，DivPrune 91.9/80.0 | D3 若仅讲“重点＋上下文”已有高度重合。两池各自去重与单一集合延伸可直接比较 |

### 2.2　逐维判断与最小反证

| 研究项 | 已覆盖到什么程度 | 最有价值的判别 |
|---|---|---|
| D1 残差方向 | 近邻残差与子空间残差已有检测传统。距离大小和方向多样性使用的信息不同 | 同一 k、同 A 比原向量、残差方向和只用残差范数。$k=1$ 时 $\lVert x_i-m_i\rVert^2=2A_i^0$，仅换范数无法带来新排序。查极小残差的方向不稳定 |
| D2、D3 | 加权最远点和保护再补点已见上表，KeepAD 也先给覆盖底线 | D2 对纯乘法和 ST，D3 对同高池配额的直接截取与从保护集合继续全局去重。保持总行数相同 |
| A1、A2、A3 | PatchCore、AnomalyDINO 占据近邻路线。AnoPrune 已扫中层。ADoRe 已跨层平均秩 | 近邻数、patch 到格聚合和层深分别对齐。A3 在固定全图上融合两层，ADoRe 的排名母集会随层缩小 |
| A4、A5 | SubspaceAD 已用正常 PCA，位置条件统计可追至 [PaDiM](https://arxiv.org/pdf/2011.08785v1#page=3) v1 PDF pp.2–3 §III 的逐位置多元高斯。A5 用留一近邻距离的局部标量标准化 | 分开位置约束、白化方式和参考数量。转动或错位产品上检验误报。PCA 和局部标准化单独作贡献说服力弱 |
| λ | IDPruner 权衡重要性和冗余。KeepAD 的可学习门控也调节异常分 | E006 固定 4，不能据此声称找到了通用权重。记录每图异常分极差和 D 尺度。不同秩映射也会改变实际竞争强度 |
| β | 固定弱扣分、随步数、按局部数量，均只调异常项。已有方法另有逐层调量、逐图分配与局部支持度 | 配对比较相同名义均值、实际累计扣分相近的固定策略。若同样有效，复杂调度的必要性很低 |
| C | KeepAD 保相邻结构，AnoPrune 用八邻域相关性调**整图预算**，Fast-ZSAD 用局部密度与一致性**校正特征**。这里是已选邻居的最大加权相似度，决定下一个候选 | 强扣分的边界已有 E005 负证据。需区分已选集合的全局冗余与局部惩罚是否重复，记录何时扣掉了更清晰的缺陷核心 |

**两个容易忽略的公式近邻。** [AngelSlim 的 TransformerScorer.forward](https://huggingface.co/AngelSlim/Qwen2.5-VL-7B-Instruct-Selector/blob/7619e15cbcbe97d13ecb79edbd732fd5a2def115/selector_scorer.py#L34) 对 $QK^\top/\sqrt h$ 按 key 维取均值。由线性性，每行等于 $q_i^\top\bar k/\sqrt h$，与 KeepAD 式 1 的视觉打分同形。我们用的是对**已选**位置求最大相似度。更早的 [Soft-NMS，作者稿 1704.04503v2，p.4](https://arxiv.org/pdf/1704.04503v2#page=4) 也会在选出目标后用 $\exp(-\mathrm{IoU}^2/\sigma)$ 逐次衰减其他框的分数。它提供空间去重的机制参照。这里改为八邻域的最大异常加权相似度，在原异常分上做截断减法，并留下 D。若主张 β 的价值，可另比较逐次乘性衰减和一次取最大值，保持同一 A、邻域和预算。

**可保留的研究问题**是何种情况下，已有邻居仍不足以解释同一缺陷，需要继续保留相似格。扣分为 $\lambda\min(A_i,\beta_iC_i)$，它至多拿走异常加分，D 保留。若所有已选格与候选的余弦都相同，调换一个已选格的空间位置，使它进入八邻域，ST 分不变，DY 可翻转下一点。这个可检验差异比“融合多样性与异常”更具体。检索范围内未在单篇原作核到完全相同的局部更新与低误报评测组合。创新强度仍取决于它能否击败简单替代，并在独立图像上复现。

[E005 计划](../../../projects/industrial-visual-routing/experiments/E005-divprune-anomaly-routing/PLAN.md) 的提交 `d5ed14bb53c6c240659e3717cb019a2e2bb9840c` 已明确 DivPrune、PatchCore 和 AnoPrune 的关系。论文相关工作应再补 KeepAD、ADoRe、IDPruner、ZOO-Prune 和 AnchorPrune。AP192 直接使用 AnoPrune 的查询评分，应在表名中注明移植。

<a id="ano"></a>
## 3　AnoPrune 如何比较，结果究竟支持什么

[So 等，*AnoPrune: Training-Free Normality-Guided Token Pruning for Industrial Anomaly QA*](https://arxiv.org/abs/2612.05432v1)，2026-12-03 预印本 v1。[PDF](https://arxiv.org/pdf/2612.05432v1) 与 [HTML](https://arxiv.org/html/2612.05432v1)。核读 §1–5、图 1–6、表 1–6、附 A–C 的算法、表 A–J、失败说明及图注。下面页码均指此版 PDF。

### 3.1　从正常训练图到语言入口

1. **正常库。** 完整冻结视觉塔。Qwen2.5-VL 取第 16/32 块，InternVL3 取第 12/24 块。按品类汇集全部正常训练图的单位 patch，排除 LOCO 验证图。用 128 维高斯随机投影加速最远点 coreset，留 10%，正式检索仍用原维半精度。每类均匀取 60 张训练正常图，排除余弦大于 0.9995 的自匹配，跨类合池标定预算锚点。这里校准的是长度，E006 校准的是报警阈值。[pp.11–12 A.1、算法 A/B](https://arxiv.org/pdf/2612.05432v1#page=11)
2. **查询排名。** $a_i=1-\max_{m\in M_c}\cos(q_i,m)$，$r_i=\max_j\cos(q_i,f_j)$，$f_j$ 属于当前正常参照。对形成第 t 个语言入口位置的 patch 集合 $P(t)$，分别取 $A_t=\max_{i\in P(t)}a_i$、$R_t=\max_{i\in P(t)}r_i$，再算 $T_t=A_t(0.5+0.5R_t)$。两个最大值可来自不同 patch。乘子优先保留既偏离正常分布、又能在参照中找到相似结构的格。查询取 Top-K，保持原嵌入、次序和位置。$R$ 查全参考图，和 SETS 的定点相减不同。[pp.4–5 式 1–6](https://arxiv.org/pdf/2612.05432v1#page=4)
3. **逐图预算。** 对合并前的偏离图做八邻接 Moran's I。令 $z_i=a_i-\bar a$，$W=\sum_{ij}w_{ij}$，则 $E=\mathrm{clip}(\frac nW\frac{\sum_{ij}w_{ij}z_i z_j}{\sum_i z_i^2},0,1)$。用 $\rho=0.05+0.20\,\mathrm{clip}((E-Q_{75})/(Q_{95}-Q_{75}),0,1)$，查询、参考各取 $\mathrm{round}(\rho N)$，半整数取最近偶数。高自相关意味着相邻偏离较一致，正常结构同样可能触发。偏离方差为零时 I 置零，取最低保留率。InternVL3 用局部拼图算 E，排除缩略图，参考预算再按行数比例用最大余数法分给局部和缩略图。
4. **参考和提示。** 参考图按 $g_h=\mathrm{round}(\sqrt{K_R H/W_{\rm grid}})$、$g_w=\lceil K_R/g_h\rceil$ 取网格中心，等步去冗余。可从最高 **A** 的 5% 查询行取九宫格众数，在查询图后加约 16 个文本 token。应保存提示命中、文本长度和视觉长度。无参考单图版本直接用 A，不加方位提示。

**复建尚需固定的细节**包括 coreset 投影种子、首点、同分顺序、参考裁剪去余起点、锚点重合或正常图不足 60 张时的规则，以及精确权重、数据、提示和解码版本。推断的处理方式须列为实现假设。

### 3.2　表 3 的全套选择器与附表 D

[pp.6–7 图 4、表 3–4](https://arxiv.org/pdf/2612.05432v1#page=7) 与 [pp.11–13 A.2–4](https://arxiv.org/pdf/2612.05432v1#page=12)。Qwen2.5-VL-7B，MMAD 无领域知识、无位置提示。各选择器共享同图 K 和均匀参考子集，固定组另测 10%、18.4%、25%，动态组另测均值 18.4%。这里摘出同均值的两列。格召回、微小图全漏仅对应动态组。

| 论文中的行 | 在这张表里实际做了什么 | 固定 13.4% 五项均分 | 动态均值 13.4% 五项均分 | 缺陷格召回 % | 微小图零命中 % ↓ |
|---|---|---:|---:|---:|---:|
| 完整输入 | 双图全留，100% | 66.41 | 66.41 | — | — |
| Random | 随机，五种子均值 | 58.70 | 59.01 | 15.7 | 55.1 |
| Uniform grid | 等距网格 | 59.19 | 59.78 | 15.8 | 48.6 |
| Token norm | 入口嵌入 L2 范数 | 60.44 | 60.49 | 28.5 | 37.1 |
| FastV | 早层末文本注意力排序，重新 prefill | 59.47 | 60.29 | 29.7 | 44.5 |
| VisionZip | 最后全注意力视觉块均值，仅主导行 | 59.89 | 60.84 | 32.8 | 35.0 |
| SparseVLM | 高视觉注意力文本行再平均，去渐进回收 | 58.67 | 59.66 | 29.2 | 44.9 |
| DivPrune | 入口余弦贪心 k-center | 62.27 | 62.08 | 23.7 | 23.4 |
| ZOO-Prune | 64 个方向，步长 0.01，敏感度乘多样性 | 62.78 | 62.67 | 29.3 | 21.0 |
| LAVIDA 移植 | 仅查询，k=8 高密度中心＋反向注意力融合 | 52.71 | 54.06 | 融合 | 融合 |
| SETS (DINOv2) 移植 | 同位 L1，DINOv2 resize 到匹配网格 | 62.69 | 62.54 | 41.3 | 43.4 |
| SETS (VLM) 移植 | 同位 L1，改用宿主视觉嵌入 | 63.14 | 62.99 | 36.1 | 28.2 |
| AnoPrune | 正常库和当前参考联合排序 | 66.98 | **67.33** | **81.4** | **1.8** |
| PatchCore map selector，**附表 D** | 外部热图替换查询排名，K 仍由 AnoPrune 决定 | 未列 | **67.27** | 未列 | 未列 |

**真正接近的是最后两行。** [pp.14–15 B.3、表 D](https://arxiv.org/pdf/2612.05432v1#page=15) 的 0.06 pp 差没有配对不确定性支撑排名。PatchCore 行的判别、分类、定位、描述、分析为 71.81/57.17/61.13/66.02/80.24，分类及描述还高于 AnoPrune 无提示。两者平均均为 327 行，prefill 均为 89 ms，总时间 467 对 422 ms。额外约 41 ms 来自专家图，预算依赖的约 33 ms 偏离计算仍在。固定 K 的独立实现可以省去后一项，不能从原表直接相减当作实测提速。

**覆盖与答案有不同分母。** 真值最近邻缩到每格 4×4 采样，任何采样点落入掩码即计入 G。只对 $G\ne\emptyset$ 的异常图逐图平均 $\lvert S_Q\cap G\rvert/\lvert G\rvert$，微小组按 $\lvert G\rvert/N_Q\le1\%$。表 4 全量组删除真值格使异常图均分下降 13.96 pp，同量随机非缺陷格增加 0.09 pp。无提示剪枝组相应为 −13.31/+0.06 pp。附 C.3 p.17 和图 G p.22 中，异常图错答的 98.8% 至少留一格，其中 78% 全量也错。一个占 17% 的大缺陷在预算上限只留 128/174 格，全量答对、压缩答错。这里的 1.8% 衡量几何零命中，无法代替报警漏检率。

### 3.3　为什么单图附录比主表更接近 E006

[pp.14–15 B.2、表 C](https://arxiv.org/pdf/2612.05432v1#page=14) 的 VisA-D&R 走官方单图自由回答。作者按文件内容检查正常训练库与问答图无重复。检测用类别平均分，推理题另用 ROUGE-L、SBERT 和 Qwen3-32B 代替 GPT-4 裁判。无模板故没有 SETS，随机对照为三种子。

| 查询方法 | 平均行数 | Acc % | Precision % | Recall % | F1 % |
|---|---:|---:|---:|---:|---:|
| 全量 | 1,246 | 61.42 | 94.34 | 38.10 | 46.67 |
| DivPrune | 89 | 57.84 | 77.60 | 33.50 | 42.38 |
| ZOO-Prune | 89 | 58.15 | 89.23 | 30.40 | 41.07 |
| LAVIDA 移植 | 89 | 45.22 | 60.00 | 4.90 | 8.54 |
| AnoPrune 只按 A | 89 | 69.49 | 91.42 | 51.00 | 61.39 |

首轮/复杂推理的裁判分从 1.28/5.10 变为 1.69/5.35。检测召回升、精度降，下一步应查**同一误报约束下**收益还剩多少。AN16 采用同类 A，删去预算控制并改小库。AP192 用一张库内模板辅助排名，对应 MMAD 的 T。两者都应保留，分别检验正常性和参照乘子的价值。

### 3.4　把整套实验拆成可复核的结论

[pp.5–8 表 1、2、5、6](https://arxiv.org/pdf/2612.05432v1#page=5) 与 [pp.13–17 附表 A–J](https://arxiv.org/pdf/2612.05432v1#page=13)。MMAD 四源为 MVTec AD、LOCO、VisA、GoodsAD，38 类。原始七任务 8,366 图、39,672 问，删去两类物体问答后 8,326 图、27,355 问，其中判别 8,297 问。每题单独生成，先取随机模板列表第一张，再查询图与问题。贪心输出取最后匹配选项，失败后按选项文本匹配。判别取正常和异常准确率均值，每任务四源等权，再五任务等权。

| 追问与定位 | 原文证据 | 设计含义 |
|---|---|---|
| 提示有多强，表 1、J | 全量无/有提示 66.41/67.90，压缩无/有提示 67.33/68.93。压缩组无、中心、随机、证据提示的定位分别 61.26/67.43/54.23/70.75，分类从全量 56.51 降至完整方法 55.55 | 做 2×2 交叉，分列中心偏置。加领域知识时全量＋提示 72.54 还略高于压缩＋提示 72.35 |
| 外部证据替代，表 1、A.2 | MMAD PatchCore-BBox 和 EAGLE 为 67.12/67.17，2,714/3,195 行，2,721/1,728 ms | 都加证据，非热图选行。前者改成全部正常训练图建库，原 MMAD 路径只用单模板 |
| 增益主要来自哪一步，表 5 | 仅 $1-R$ 为 64.90，换 A 为 66.88，加相似乘子 67.23，动态 67.28，压参考 67.33，再加提示 68.93 | 前三步保留完整参考，均值约 56.5% 总行。顺序消融不能拆出独立主效应 |
| 参考图应留多少，表 6、I | 固定查询、无提示，参考全留/均匀/随机/不输入为 67.28/67.33/67.21/62.76。参考侧 LAVIDA、SETS-DINO、SETS-VLM 为 66.82/66.73/66.79。完整输入 1→8 参照从 66.41→65.98，690→3,061 ms | 表 I 只改参考选点。删参考行要分清选点时是否仍读了模板 |
| 中层和分数，图 A、表 F–H | 每类 1/8 张正常图为 66.38/67.46。固定 13.4%，块 8/16/32 为 67.09/68.60/64.71。固定预算序列与提示，$R,1-R,A,A+R,T$ 为 57.28/65.27/68.65/65.98/68.93 | A2 的层扫描已有先例。T 比 A 高 0.28 pp，$A+R$ 的差例不能外推到 $A+D$ |
| 回填和预算，表 E、H、图 6 | 随机加回相当于查询总长 0/10/25/50% 的行，均分 68.93/68.61/68.37/67.90。改范围后 9.2%–18.4% 平均保留对应 68.66–69.26 | 检验定向补邻居相对同量随机补点，固定总量时还要说明挤掉哪些行 |
| 迁移，表 2、B | Qwen 3B、InternVL3 8B/2B、LLaVA-NeXT 7B 全量→完整法分别 62.38→64.93、64.72→67.12、56.59→61.40、51.58→56.64。五宿主无提示增益仅 0.24–1.52 pp | 重建库与锚点。跨骨干的方位提示效应不可归入视觉排序 |

**成本复核。** 论文 A.1/A.4、B.5 记 Qwen 每图 64–1,280 行、BF16、FA2、PyTorch 2.5.1、Transformers 5.14.0、FlashAttention 2.8.3。A6000 单卡，一次一题，四源各 50 图，热身 30，重复 10–20，先逐图再跨图取中位数。7B 无领域知识全量→完整法平均双图行数 2,432→327，prefill 404→90 ms，预处理后到答案 logits 690→422 ms，48.8→23.3 TFLOPs。只在末位置计词表头。38 类离线提取与 coreset 分别 0.86、4.05 GPU·h，每类库中位 465 MB，范围 75 MB–1.3 GB。1.64× 仅适用于该计时边界。


<a id="industry"></a>
## 4　工业直接竞品逐篇审查

### 4.1　KeepAD 的“覆盖”保护什么

[*Keep the Needle, Prune the Haystack: Defect-Preserving Token Pruning for Efficient Zero-Shot Anomaly Detection*](https://arxiv.org/abs/2608.03681)，2026 预印本，撤回标记属于 v2，本文用 [v3 pp.3–6](https://arxiv.org/pdf/2608.03681v3#page=3) §3–4，式 1–6、表 1–4 和 [pp.10–12 附 A、B](https://arxiv.org/pdf/2608.03681v3#page=10)。

**动机与训练。** 早层语义弱，全局 Top-K 容易把位置集中在显著的正常结构。冻结 CLIP ViT-L/14@336，实际输入 518²，共 37² 格。先用拼贴裁切合成异常、图级交叉熵及像素 focal/Dice 学正常与异常原型。再冻结检测器，用硬选短序列、软掩码传梯度，训练两个选择器共 1.97M 参数，10 epoch。损失由检测、计算正则和证据保护组成，后者含源域掩码、高风险保护和稠密 L12 对 L8 的蒸馏。附 A.6 明载第二阶段使用源域 test split，关闭合成增强 CAA。MVTec 与 VisA 互作训练源，其余工业库用 VisA 权重。零样本指跨到目标域。

- **L8。** 视觉分 $v_i^\ell=(W_q^\ell x_i)^\top W_k^\ell\bar x^\ell/\sqrt h$，$\bar x^\ell$ 为当前幸存行均值。无异常原型。每个非空 2×2 块保一个最高分，先得 361 个代表。余量中至多 16 个取自不同 8×8 粗网格单元的最优点，其余按全局分数补足。prune30/50/70 的 L8 实际目标是 958/684/411，训练时另用 425。
- **L12。** $\alpha_i=\sigma(q_i^\top(k_a-k_n)/\sqrt{h_c})$，$r_i=v_i+\tanh(\gamma)\alpha_i$，$\gamma$ 从零学起。按图标准化再过 sigmoid，以离散度和最高 3% 尾部相对均值的强度各占一半生成 E。附式 11–12 给出更精确的尾部归一化。目标是 $\mathrm{round}(N_{12}[0.25+0.25\sigma((E-0.55)/0.04)]^{0.65})$，再按存活块的平均风险整块累加。未取整目标约为当前存活数的 40.6%–63.7%。最后一块可多出三行。
- **读出。** L21 退出，图分只看物理幸存证据。像素图复制空间最近幸存位置的响应，DTR、CMR 在回填前按每张异常图的真实幸存集合计算。该文 CMR 面向异常图整体，AnoPrune 的 tiny miss 另有微小条件。

| 表 1 工作点 | 六工业库图/像素 AUROC 均值 % | VisA 图/像素 % | RTX 5090 前向图/秒 |
|---|---:|---:|---:|
| Dense | 94.1 / 95.2 | 88.8 / 95.8 | 27.8 |
| prune30 | 93.9 / 94.1 | 88.5 / 95.1 | 36.1 |
| prune50 | 93.3 / 93.7 | 87.7 / 94.6 | 38.3 |
| prune70 | 92.2 / 93.0 | 86.1 / 94.3 | 41.1 |

另四库为 BTAD、KSDD2、DAGM、DTD-Synthetic。计时为 FP32、B1、前向。稠密计时跑到 L24，剪枝组止于 L21，表 1 的加速同时含早退。表 3 的 prune70 两个迁移方向最终只留 14%/18%。表 4 MVTec→VisA，把 L8 改成全局 Top-K 后，DTR 56.12→59.69，CMR 却由 0.42→4.00，像素 AUROC 94.3→85.5。**多留一些缺陷格与少漏整件之间可能存在取舍。** 反向迁移时 L12 逐点 Top-K 的 CMR 为 0.48，整块为 0.95，保块也有失败边界。

与本项目最像的是式 3 外观，最不同的是分数对 S 的依赖。KeepAD 的视觉分查全体均值，门控权重来自训练，随后按块均分排序。我们的 D 查已选最近点，A 查正常库，C 使用邻居自身的 A。E006 可以借用“每 2×2 格先保一个”的结构做简化对照，在 24² 上先取 144 格再补 48 格，明确标名 **KeepAD 启发的覆盖对照**。它不能验证原模型的早剪加速。

### 4.2　ADoRe 的身份、公式和复验边界

**身份已核到原稿。** [OpenReview TnLtRd28Q1](https://openreview.net/forum?id=TnLtRd28Q1)，ICLR 2027 匿名投稿 #20664，题名 *ADoRe: Normality-Guided Token Pruning for Efficient Anomaly Detection*。[原始 PDF 入口](https://openreview.net/pdf?id=TnLtRd28Q1) 此次返回浏览器验证。通过 Open Text Detector 的 `iclr/2027` 目录，按同题名和文件名 `TnLtRd28Q1.pdf` 取得 [20 页投稿 PDF 快照](https://opentextdetector.com/backend/v1/pdf-reader/45d7f71de42ddbbc7f23dd50/file)。首页匿名在审，元数据日期 2026-09-26，990,565 字节，SHA-256 为 `45d7f71de42ddbbc7f23dd50cbb694cfcb20e21b8fc40474e78fd2329246e236`。**最新修订和录用决定未核实**。按稿件 ID 区分同名论文，和有署名的 AnoPrune 分列。此前 [02 册 §1.2](02-工业多模态大模型与视觉压缩.md) 只核到第三方摘要，此处更新为直接阅读原文。

**原文机制。** [pp.4–6 §3–4，命题 1、式 3–5](https://opentextdetector.com/backend/v1/pdf-reader/45d7f71de42ddbbc7f23dd50/file#page=5)。可以提前退出的是已能判为正常的 patch。作者分开讨论移除正常误响应和改变幸存特征两项效应。命题依赖只剪正常、幸存分不变、被剪分不增、异常图最大值落在异常 patch 等假设，真实编码会改变分数。

1. 对第 $\ell$ 层存活集合 $K_\ell$ 求均值，暂时排除离均值最远的 20% 来估计截尾均值 $\bar\mu_\ell$。给**所有**存活点算 $a_i^\ell=1-\cos(x_i^\ell,\bar\mu_\ell)$。排除只用于估计中心，最偏离点正是要保护的候选。
2. 在第 m 个剪枝层保留累计分 $R_i^m=m^{-1}\sum_{k=1}^m\mathrm{rank}_{P_k}(a_i^{P_k})/(\lvert K_{P_k}\rvert-1)$ 最大的 $\lfloor\rho\lvert K_{P_m}\rvert\rfloor$ 个。秩从 0 起。总目标剪除 p，三层各留 $\rho=(1-p)^{1/3}$。退出位置图分响应置零，剩余 token 继续编码。
3. 用外域 100 张正常图，看早层一次剪枝能保住多少末层高偏离位置，选择连续三层。附 B pp.15–17，CLIP-L/14 输入 518² 选 9–11 块，DINOv2-g/14 输入 672² 选 15–17 块。视频 AI-VAD 只动外观支路，改用过去帧参照。剪枝无训练，AnomalyCLIP 和 FAPrompt 有跨域已训提示，SubspaceAD 用带 registers 的 DINOv2 giant、多层平均和增强后单张正常参照拟合 99% 方差 PCA。

| 原稿位置 | 结果和对照 | 对 E006 的价值 |
|---|---|---|
| p.7 表 1，近似等编码计算量，对 EViT、ToMe、ATS、GTP-ViT | VisA，AnomalyCLIP 全量/剪 60%/剪 80% 的图 AUROC 82.0/83.7/84.0，像素 93.9/95.8/94.7，编码器 80.0/39.1/32.4 ms。MVTec 剪 70%，图/像素 91.6/88.2→92.1/88.6 | 2.47× 对应 VisA 编码器。表还报图 AP 和像素 AUPRO，附表 S6 在 L40S、B1 另列编码后开销 |
| pp.18–19 表 S2、S3、S6 | VisA 剪 60%，按所有相交 patch 汇总误删 4.3%，EViT 13.5%。剪 80% 时只置零的像素 AUROC 变化 −0.2 pp，真正重编码再加 1.0 pp。S6 剪 70% 时完整计时 81.6→38.1 ms | 单次最终选点无法复刻视觉塔内重编码效应 |
| p.20 表 S10 | MVTec 剪 70%，面积 20%–40% 和 40%–100% 两组 18/40 张，像素 AUROC 分别损失 3.21/8.79 pp | 固定预算会迫使部分缺陷格被删。仅留 410/1,369 时，49 图缺陷格数超过容量，汇总误删率下界 12.1%，实测 31.1% |

[作者回复镜像](https://acceptodds.com/papers/iclr2027-20664)为 `secondary-relay`。11 月回复补充按 20% 单剪、首个 $\phi\ge0.95$ 选起点，并列 AnomalyDINO 1-shot、ViT PatchCore full-shot、Dinomaly。它们属于后续回复，本次 20 页原稿附表止于 S10。尤其不要把 ViT PatchCore 当作本项目 WR50，也不要把对 AnomalyDINO **编码器**剪枝写成 AnomalyDINO 热图选 **Qwen 输入**。

**可迁移版本。** 保持 Qwen 完整编码，在相同 576 格上做图内截尾偏离 Top-192，对 AN 检验目标类正常库的价值。再做多层等权秩合并，对 A3。必须标成 ADoRe 分数移植。原作复验还需校准层段、保持 CLS/register、恢复网格、适配原宿主中间层输出，并做只置零与实际早剪的配对。

### 4.3　Fast-ZSAD 与 S³AD 把计算花在什么地方

**[Fast-ZSAD: Patch-wise Adaptive Inference for Efficient Zero-Shot Anomaly Detection](https://openreview.net/forum?id=QiYD616GNr)**，[ICLR 2027 匿名投稿快照](https://opentextdetector.com/backend/v1/pdf-reader/16f43607eaa13f4d9769dfb9/file)，32 页，决定未核。SHA-256 `16f43607eaa13f4d9769dfb99a9617ca13c60858eec5c573c7ea5cb59087af5c`。pp.5–7 §3.2–4.1 取路由层异常响应最高的 30% 继续深算，其余复用浅层预测。路由器蒸馏全深度输出，加入 $L_{\rm compact}+L_{\rm sep}$。在深算候选中以 $S_i=(\delta_i+c_i)/2$ 汇集局部候选密度和浅特征一致性，结合跨深度变化校正表示。这里相邻支持度服务于**选后融合**，与 β 按邻居数**选前扣分**方向不同。

518²，VisA 训练、其余域测试，评 VisA 时反向用 MVTec。路由器训练 10 epoch，A6000。pp.8–9 表 1–3 对 ATS、DToP、Cropr，四工业库 MVTec/VisA/BTAD/MPDD 和 MedAD。图和像素 AUC、AP、F1 六项均值为 mScore。AACLIP 在 VisA 为 64.24→64.55、1.70×，表中五组平均 70.58→70.61、1.69×。另测 AD-DINOv3、RareCLIP。对 E006，若局部邻居越多反而越有利，可考虑保护连续证据的对照。

**[S³AD: Efficient industrial anomaly detection via selection, space, and scale](https://doi.org/10.1016/j.patcog.2026.113868)**，Pattern Recognition 179，2026，113868。[刊版 PDF](https://xzz81.github.io/assets/papers/s3ad.pdf) pp.4–6 §3.2–4.2 式 3–7、表 1，pp.7、10 表 4、9。ResNet-34 教师，正常图训练学生，以逐位置 MSE 重建，结合几何位置编码和多尺度交换。SGSA 的分数是归一化的跨头平均最大注意力与 query 特征范数的加权和，权重 0.7/0.3，采样比由 0.8 降至 0.5。完整 QK 后只取共享 Top-K query 的注意力行做 AV，再回填。它保留全长 K/V 和输出网格。

MVTec、VisA、MPDD、Real-IAD 多类检测。VisA 图/像素 AUROC 和 PRO 为 94.9/99.0/92.3。表 9 的 RTX 4090 对照，256² 普通注意力→SGSA 为 108.45→99.01 ms，GFLOPs 11.40→12.03，1024² 为 167.77→143.72 ms。表 4 的 S³AD-tiny 31.72 ms，ViTAD 9.18 ms。不同表的配置分列。源码回填时点和论文 FFN 描述有差异，见 §6。

### 4.4　VMAD / LTC 与 Triad 改变视觉接口

**[VMAD: Visual-Enhanced Multimodal Large Language Model for Zero-Shot Anomaly Detection](https://doi.org/10.1109/TASE.2025.3591656)**，IEEE T-ASE 23，2026，3607–3618。[作者稿 2409.20146v2](https://arxiv.org/pdf/2409.20146v2#page=6) pp.4–7 §III、式 21–23，pp.8–10 表 I–IV。CLIP ViT-L/14 经局部卷积和可变形注意力下采样，低分辨率 query 读对应高分辨率区域，$V_\ell=\mathrm{softmax}(Q_{\downarrow,\ell}K_\ell^\top/\sqrt d)V^{\rm high}_\ell$，拼接四层后线性投影，再残差加回低分辨率表示 $I_v^\ast=I_{v\downarrow}+V_{\rm att,all}$。取 $\rho=2$。另做缺陷结构对齐，以分割标记接 SAM ViT-H。视觉侧冻结，LLaVA-7B-v1-1 用 LoRA，训练 10 epoch，训练记忆含每类正常、异常样本各 1/20。跨数据集时用 RIAD 训练，在 MVTec、VisA、WFDD 测试，RIAD 另做跨类测试，报告图和像素 AUROC、PRO 等。

[刊版 PDF p.10，印刷 3616，表 V](https://openreview.net/pdf/1d0e2abda05cf7a404232f0d79224c10e7772415.pdf#page=10) 和作者稿表 IV 均列 MVTec 的 LTC **114 行**、26.8 TPS、图/像素/PRO 为 95.8/96.1/91.2。MLP 576 行、5.5 TPS、91.4/92.6/87.2，均值池化 144 行、31.6 TPS、94.9/95.6/91.9。LTC 没有赢下池化的吞吐和 PRO。刊版 Resampler/LDP-v2 为 21.7/22.8 TPS，作者稿为 28.7/29.8。前几行 144 与最终 114 的形状差仍需代码解释。[勘误 DOI](https://doi.org/10.1109/TASE.2026.3685023) 已核题名，勘误正文未核。TPS 是语言吞吐。同宿主局部池化可测信息损失，复验 LTC 要匹配训练、分割支路与投影权重。

**[Triad: Empowering LMM-based Anomaly Detection with Expert-guided Region-of-Interest Tokenizer and Manufacturing Process](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_Triad_Empowering_LMM-based_Anomaly_Detection_with_Expert-guided_Region-of-Interest_Tokenizer_and_ICCV_2025_paper.pdf#page=4)**，ICCV 2025，PDF pp.4–5、8，印刷 21920–21921、21924，§3.5、表 1、6。训练用真值区域和随机正常区域，推理用 MuSc、AnomalyCLIP 或 April-GAN 等热图，归一化阈值 0.9 后取原像素框，合并重叠、上限四块，经池化与全局拼接。LLaVA-1.6 替换 AnyRes，OneVision 还可追加区域。另有制造流程上下文和微调，评 MVTec、WFDD 等。无额外上下文的 MVTec、LLaVA-1.6-Mistral-7B 表 6，微调 AnyRes→EG-RoI，小缺陷判对 90.9→95.5，正常判对 **82.9→72.8**，总准确率 79.8→85.0。小目标受益可能伴随大量误报。若推进原图重读，应同时匹配像素、总行数、专家成本和误报。


<a id="variants"></a>
## 5　检测器、视频选择器和作者适配版的谱系

### 5.1　同一张 PatchCore 图有四种用法

[**PatchCore**，*Towards Total Recall in Industrial Anomaly Detection*，CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf#page=4)，PDF pp.3–5、7，印刷 14320–14322、14324，§3、算法 1、表 5。冻结 ImageNet 特征，融合局部邻域和多层信息，在正常库上做近似 k-center coreset。patch 分主要由 $a_i=\min_{m\in M}\lVert f_i-m\rVert_2$ 决定。论文对最大异常 patch 结合最近正常样本在库中的邻域重加权。MVTec AD 表 5，库留 100%/10%/1% 的图 AUROC 为 99.1/99.0/99.0，平均 0.60/0.22/0.17 s。这里压的是**库**，查询仍逐格检索。

| 名称 | 谁做的，读了什么 | 输出与公平比较 |
|---|---|---|
| PatchCore224 | E006 按公开 WR50 实现改全画面 224²，同库，layer2/3、窗口 3、1024 维、10% coreset、1-NN | 最大原始 patch 分报警。无语言入口，与 AnomalyDINO672 比工业效用 |
| PatchCore map selector | AnoPrune 附 A.2/B.3，WR50、10% coreset、5-NN、全部正常训练图，查询不裁边 | 用热图给原行排序。原文未核到热图转网格的完整插值、池化细则，需声明假设。区别于表 3 的两个 SETS |
| PatchCore-BBox | MMAD 示例在 AnoPrune 中改用上述大库，取至多两个框 | 总是追加画框图和文字。输入扩张，见 §3.4 |
| EAGLE | 专家先判，文本提示，触发时附框图，内部注意力引导 | 原文有自己的门限与模板设置，不能拿表 1 的移植行代表所有宿主 |

[**EAGLE**，*Expert-Augmented Attention Guidance for Tuning-Free Industrial Anomaly Detection in Multimodal Large Language Models*，2602.17419v4](https://arxiv.org/pdf/2602.17419v4#page=3)，2026 作者稿 pp.3–7 §3、表 1–3。以建库中未抽中的正常 patch 估计分布，避免自匹配导致的低估。原表 1 的 1-shot+ Qwen2.5-VL-7B，VisA 平衡准确率 76.0→86.5、F1 69.4→83.3，同表 PatchCore 单独已有 88.0/85.4。外部专家的独立读出是必须保留的反证。

### 5.2　AnomalyDINO 原作与 DINO192

[**AnomalyDINO: Boosting Patch-Based Few-Shot Anomaly Detection with DINOv2**，WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf#page=4)，PDF pp.4–7，印刷 1322–1325，§3、表 2–3。冻住 DINOv2，按产品决定是否使用 PCA 前景掩码与正常图旋转增强。单位 patch 做余弦 1-NN，图分是高分 1% 的均值，用于减少单点噪声。1-shot S/14、短边 672，MVTec AD 图 AUROC/AP、像素 AUROC 为 96.6/98.2/96.8，VisA 为 87.4/89.0/97.8，另报 F1-max 和 PRO。参考样本、长宽比和增强会改变结果。

[E006 外部对照定义](../../../projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/IMPLEMENTATION.md) 将同一批正常图直接缩放到 672²，关闭掩码和旋转。AnomalyDINO672 用 48×48 中最高 23 个分的均值。**DINO192** 用同次前向、平滑和上采样以前的距离图，2×2 取最大得到 24²，取 192 个原 Qwen 行。选点规则可写为 $S=\mathrm{TopK}_{192}\{\max_{p\in P(t)}a_p^{\rm DINO}\}$。比较 AN16 检验外部打分路径的收益，骨干和网格映射均需计入，比较 AnomalyDINO672 检验是否值得再付 Qwen 成本。后者同时改了聚合和判决，不能单独归因为语言推理。

这与 **SETS (DINOv2)** 的同坐标 L1、**ADoRe** 对检测器编码过程的剪枝均不同。若迁移 PatchCore，建议同样截取平滑前 patch 图，按覆盖原图的规范坐标映射至 24²，预先固定最大/均值和边界策略。WR50 特征网格与 48² 不同，直接照搬 2×2 索引会错位。

### 5.3　两篇视频原作怎样变成三个静态图对照

**[VA-GPT，*Aligning Effective Tokens with Video Anomaly in Large Language Models*](https://openaccess.thecvf.com/content/ICCV2025/papers/Chen_Aligning_Effective_Tokens_with_Video_Anomaly_in_Large_Language_Models_ICCV_2025_paper.pdf#page=4)**，ICCV 2025，PDF pp.3–7，印刷 22697–22701，§3.2–4、表 1、3、5，[补充 pp.1–2](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Chen_Aligning_Effective_Tokens_ICCV_2025_supplemental.pdf)。

- 原作要从长视频里找变化。SETS 以 $\lVert f^{\rm DINO}_{t,i}-f^{\rm DINO}_{t-1,i}\rVert_1$ 排名，取前 50% **CLIP patch**，再由 LLaMA-VID 接口形成每帧一个内容和一个文本条件上下文 token。50% 在投影池化前。TETG 用标注训练三层 MLP，把异常时间范围写入文本。Vicuna-7B 底座，两阶段指令微调及视觉语言对齐。
- UCF-Crime 总/时序准确率，未微调且无两模块 14.83/26.70，仅加 SETS 24.83/27.20，完整 30.69/35.00。XD-Violence 完整 26.20/31.02。完整收益混有训练和时间提示。
- AnoPrune 把前帧换成正常参照，分别用对齐的 DINOv2 或 VLM 网格，不取时间提示和视频训练。E006 宜先移植 VLM 版，同一张模板与 AP192 配对。位置错开时 L1 可能主要反映姿态差，需列固定工位与可移动产品。

**[LAVIDA，*No Need For Real Anomaly: MLLM Empowered Zero-Shot Video Anomaly Detection*](https://openaccess.thecvf.com/content/CVPR2026/papers/Dai_No_Need_For_Real_Anomaly_MLLM_Empowered_Zero-Shot_Video_Anomaly_CVPR_2026_paper.pdf#page=4)**，CVPR 2026，PDF pp.4–8，印刷 35651–35655，§3.4 式 3–4、表 1–2、图 7，[补充 pp.2–5](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Dai_No_Need_For_Real_CVPR_2026_supplemental.pdf)。

- 以重复背景为聚合中心。论文 $\rho_i=k/\sum_{j\in N_k(i)}\lVert z_i-z_j\rVert_2^2$，高密度取中心，其他位置归最近中心，簇内用负点积 softmax 提高异质特征的权重。中心坐标保留、内容改变。原做法在视频中压重复背景，移植到单图容易优先表示正常纹理。
- Qwen2-VL-7B LoRA、冻结 CLIP 文本塔和 SAM2 视觉骨干，训练 projector 和掩码解码器，借外部分割数据构造伪异常，八帧，10 epoch。UBnormal/ShanghaiTech/UCF-Crime 帧 AUC 76.45/85.28/82.18，XD-Violence 帧 AP 90.62，UCSD Ped2 像素 AUC 87.68。保留 20% 时显存为全量 54.1%，补表 4 仅 LLM 前向为 31.71→26.96 ms/帧。
- AnoPrune 仅取查询图、k=8、高密度＋融合。附 B.3 中反取低密度可到 62.14，另报去融合 51.42。原文未展开完整的方向×融合四格。移植需同时说明密度公式和反向注意力，不能拿 54.06 评价原视频模型。

**沿引用链补查。** [ESOM，2604.07772v1](https://arxiv.org/html/2604.07772v1#S3.SS4) §III-D、[PDF p.8 表 V](https://arxiv.org/pdf/2604.07772v1#page=8) 用跨帧局部最小余弦差排变化，帧内再合并。流式 Qwen3-VL-8B 上启用 IIM 后表列 token 比值 0.44→0.22，prefill 0.865→0.381 s，UCF-Crime AUC 85.75→86.18。可借鉴带搜索窗口的对应策略。它出现在 AnoPrune 相关工作 [30]，没有进入表 3。

### 5.4　覆盖到缺陷却未报警时，还要面对哪些先例

| 邻近工作与原文定位 | 已有机制和结果 | 与本课题的边界 |
|---|---|---|
| [ViPDA v1](https://arxiv.org/pdf/2612.18297v1#page=3)，2026-12-11，[作者注明 AAAI 2027 录用](https://arxiv.org/abs/2612.18297v1)，pp.3–7 式 4–11、17–18、表 5、图 5 | 冻结 Qwen2.5-VL-7B，双图差分经学习查询摘要，附加前缀并校正答案 logits。表 3、5 的 MMAD 七任务已见和未见域合计 71.58→84.06，语言空间校正已有 82.05。单看留出的 GoodsAD 为 67.57→77.64。图 5 另作域内诊断，111 张有掩码异常图中面积 <1% 的 71 张召回增 19.7 pp | 原双图仍在，适配器用答案监督。检验 A 的信息是否到达读出端 |
| [ActiveInspect，Sensors 2026](https://www.mdpi.com/1424-8220/26/15/4932)，HTML §3.3 式 9–10、表 8–9 | Qwen2.5-VL-7B 监督微调与 GRPO，学习局部放大、正常模板和停止。单图 MMAD 83.04%，其 AgentIAD 对照 82.21% | 适用于原图重读。多传感的停止消融不能直接移到单图 |
| [IndusAgent v3](https://arxiv.org/pdf/2605.20682v3#page=22)，2026，pp.22–24 表 12、14、附 D.1 | Qwen3-VL-8B 直出/关闭外部专家/完整为 0.84/1.13/1.46 s，含两轮工具流程的完整模型在禁止裁图后 VisA 平衡准确率 76.8→68.6 | 同一图第二次看哪里，以及多花的时间值多少 |
| [GLLS 双流工作 v1](https://arxiv.org/html/2607.03817v1)，[ECCV 2026](https://eccv.ecva.net/Conferences/2026/AcceptedPapers)，§3.3、§4.3 表 5 | 限预算搜索局部裁块与正常参照，Qwen3-VL-8B 直出、0/1-shot 系统为 0.77/1.31/1.68 s | 工具调用预算与入口行数分开 |
| [ADClaw v1](https://arxiv.org/pdf/2611.34591v1#page=8)，2026，§3、p.8 表 8 | MMAD 2,000 图、上限 12 步，证据足够即停为 4.40 步、27.40 s，对照 5.24 步、31.20 s | 94.00% 指工作流完成率。分母与缺陷召回不同 |

这些路线值得在 [设计建议](../designs/01-工业视觉压缩论文实验设计建议.md) 所述高清重读阶段比较，本轮不扩展 E006 的输入权限。


<a id="code"></a>
## 6　复现审查，哪些能从官方实现起步

**本轮没有一项获得“原样复现成功”结论。** 能沿作者代码和评测器复建的优先选 PatchCore、AnomalyDINO。具备工业系统公开权重及评测入口的重点看 Triad-ov、S³AD。AnoPrune、ADoRe 的选择器有足够公式进行独立重写。KeepAD、VMAD 的整套模型需要额外训练或等作者发布。下面按 2026-12-17 可访问的公开版本记录，所有外部方法和数据本轮均为 `not-run / n/a`。

### 6.1　源码、权重和评分入口

代码列中 **核** 为 `core-path-verified`，只覆盖写出的符号。**文** 为 `docs-browsed`，含对仓库树和发布说明的核查。**缺** 为 `unchecked`，无可核算法或本轮未进入实现。资源 **列** 为 `requirements-listed`，**阻** 为 `blocked`，针对原作复验。除另标 `screened`，文献轴为 `partial`，具体读到的章节与表格见上。没有把可见的文件指针当成已下载或已验证可加载的权重。

| 方法 · 代码 / 资源 | 版本、入口与实际核到的逻辑 | 复验裁决 |
|---|---|---|
| AnoPrune · 文 / 阻 | [作者站 Code](https://aim-skku.github.io/AnoPrune/) 标待发。与作者站同组织的 [AIM-SKKU/AnoPrune @ 78bfaba16bf71d6505d10c37aad86a4f8fe6ddda](https://github.com/AIM-SKKU/AnoPrune/tree/78bfaba16bf71d6505d10c37aad86a4f8fe6ddda) 默认树只有 README 标题，没核到作者站指向可运行代码 | 无需新的选择器权重。缺官方建库、预算、prompt、各表适配和打分脚本。按 §3 复写，不能登记为作者代码结果 |
| KeepAD · 文 / 阻 | [7HHHHH/KeepAD @ e980fcc82aa5362c627d72ebb94b367ad56c2c21](https://github.com/7HHHHH/KeepAD/tree/e980fcc82aa5362c627d72ebb94b367ad56c2c21) 默认树仅 LICENSE、README，Important 列出待发实现、权重和说明 | 缺原型头、两层选择器、蒸馏和评测。只加载 CLIP 无法验表 1 |
| VMAD · 文 / 阻 | 刊版首页指向 [denghuilin-cyber/VMAD @ 8519f26f95281b9005becf8216bd77d14578438e](https://github.com/denghuilin-cyber/VMAD/tree/8519f26f95281b9005becf8216bd77d14578438e)，默认树只有 README 标题 | 缺 LTC、结构对齐、LoRA、分割权重及 TPS 入口。还需锁定 RIAD 切分和行数 |
| ADoRe、Fast-ZSAD · 缺 / 阻 | 按题名、forum ID 和公开稿未核到匹配的完整实现。宿主 [AnomalyCLIP @ 3911738c0867544f545a076ad78f3f11d9ecbfdf](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/test.py#L67) 的 `test` 加载 `prompt_learner`，`encode_image` 后分图/像素评分，宿主这段为核 | 该宿主 SHA 与匿名稿运行版本的关系待核。ADoRe 需嵌入视觉塔，Fast-ZSAD 还需训练路由器 |
| PatchCore · 核 / 列 | [amazon-science/patchcore-inspection @ fcaa92f124fb1ad74a7acf56726decd4b27cbcad](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/patchcore.py#L155) 的 `_fill_memory_bank`、`_predict`、`PatchMaker.score`。[common.py](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/common.py#L332) 的 FlatL2 取邻距均值，图级取最大，图后处理另有 Gaussian 平滑 | [建库评测](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/bin/run_patchcore.py#L114) 默认 MVTec。用 torchvision 预训练 WR50，FAISS 返回平方 L2。独立校准要在测试集 min–max 之前取值 |
| AnomalyDINO · 核 / 列 | [dammsi/AnomalyDINO @ dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/run_anomalydino.py) → [run_anomaly_detection](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/src/detection.py#L166) → [mean_top1p、eval_classification、eval_segmentation](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/src/post_eval.py#L306)。归一化 FlatL2 除以 2，保存原网格 `.npy` 和后处理 `.tiff` | [DINOv2Wrapper](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/src/backbones.py#L96) 用 Torch Hub，默认短边缩放。MVTec/VisA 有数据路径，KSDD2、同库清单、全图方形及接 Qwen 要适配 |
| VA-GPT · 缺 / 阻 | [第一作者同题名仓 carolchenyx/AETVA](https://github.com/carolchenyx/AETVA) 为空仓，无提交 SHA。[Video-Bench @ 8b2101d1f80370121c754caefa3f1cf8b6b979ca](https://github.com/PKU-YuanGroup/Video-Bench/blob/8b2101d1f80370121c754caefa3f1cf8b6b979ca/Eval_QA/Ucfcrime_QA_new.json) 有四选一题和 [T5 匹配](https://github.com/PKU-YuanGroup/Video-Bench/blob/8b2101d1f80370121c754caefa3f1cf8b6b979ca/Step2_T5_judge.py#L8) | 未核到完整适配权重、TETG、Temporal 子集和跨域题单。可按式重写静态 SETS |
| LAVIDA · 核 / 阻 | [VitaminCreed/LAVIDA @ 56b30589ea2c8a9e28e812bcd0f1282c0243b187](https://github.com/VitaminCreed/LAVIDA/blob/56b30589ea2c8a9e28e812bcd0f1282c0243b187/model/LLM.py#L462) 的 `visual_token_sampling`、`token_reduction`、`temporal_token_reduction`。[train_acc.py](https://github.com/VitaminCreed/LAVIDA/blob/56b30589ea2c8a9e28e812bcd0f1282c0243b187/train_acc.py#L461) 有 `eval_only` 与 `validate` | 选择器可独立阅读。完整权重未定位，入口和论文差异见下 |
| Triad · 核 / 列 | [tzjtatata/Triad @ 7e50dfd93b3403f1ad95c49166678c197933b1c8](https://github.com/tzjtatata/Triad/blob/7e50dfd93b3403f1ad95c49166678c197933b1c8/LLaVA-NeXT/llava/mm_utils.py#L387) 的 `get_bboxes_from_mask`、`process_randomroi_image`、`process_anyres_max_9_randomroi_image`，按极差阈值和轮廓次序截框，无掩码/框时可走随机裁块。[评测脚本](https://github.com/tzjtatata/Triad/blob/7e50dfd93b3403f1ad95c49166678c197933b1c8/eval_1shot.sh#L20) 调 `llava_eval/evaluate.py` 和 `collect_acc.py` | [OV 0-shot](https://huggingface.co/CSshihao/Triad_ov/tree/b5dc472dee6a95cfe4508381f9743957da05e59f)、[OV 1-shot](https://huggingface.co/CSshihao/Triad_ov_1shot/tree/d20fa18656f4150ff48bbb4cd791205e675ca4c4)、[评测包 Traid_eval_data](https://huggingface.co/datasets/CSshihao/Traid_eval_data/tree/565f9a870ce8b25e903ccc49a9865218cc3c24ea) 文件清单可查。另需 SigLIP 和真实专家框，表 6 的 LLaVA-1.6 不能用 OV 权重代替 |
| S³AD · 核 / 列 | [CreatedTRYNA/S3AD @ 110710d4a48fef72ba654bc593d22a6ce6730f48](https://github.com/CreatedTRYNA/S3AD/blob/110710d4a48fef72ba654bc593d22a6ce6730f48/model/S3AD.py#L325) 的 `SGSA.forward`、`ToProxy2_SGSA.forward`、`S3_Block.forward`。[run.py](https://github.com/CreatedTRYNA/S3AD/blob/110710d4a48fef72ba654bc593d22a6ce6730f48/run.py#L16) test → [trainer.test](https://github.com/CreatedTRYNA/S3AD/blob/110710d4a48fef72ba654bc593d22a6ce6730f48/trainer/s3ad_trainer.py#L55) 生成异常图、逐类评分 | [发行标签](https://github.com/CreatedTRYNA/S3AD/releases/tag/checkpoints-img-auc-best-v1) 指向 `fe26c425606f89d71ae864755b3a5814017d2bad`，可见四库 pth。作者[说明](https://github.com/CreatedTRYNA/S3AD/blob/110710d4a48fef72ba654bc593d22a6ce6730f48/README.md#L91) 依测试集图 AUROC 选权，不能当独立确认或默认论文最终权重 |
| EAGLE · 核 / 列 | [shengtun/Eagle-Anomaly-Detection @ 6675b8dacdb8ee296225bda53c6b4359e8c0e9d0](https://github.com/shengtun/Eagle-Anomaly-Detection/blob/6675b8dacdb8ee296225bda53c6b4359e8c0e9d0/qwen_eval.py#L281) 的 `ExpertModel_PatchCore` 与 [Connector.threshold_selection](https://github.com/shengtun/Eagle-Anomaly-Detection/blob/6675b8dacdb8ee296225bda53c6b4359e8c0e9d0/Eagle/bin/models/connector_sort.py#L29)，`summary.py` 本地汇总 | 入口有作者绝对路径。参数默认 `real_label`，示例 [qwen.yaml](https://github.com/shengtun/Eagle-Anomaly-Detection/blob/6675b8dacdb8ee296225bda53c6b4359e8c0e9d0/qwen.yaml) 用 k-sigma 且开领域知识。须核实际配置和阈值来源，另建专家库 |

**三个复验中容易漏掉的细节。**

- PatchCore 的 [预建 MVTec 目录](https://github.com/amazon-science/patchcore-inspection/tree/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/models/IM224_WR50_L2-3_P01_D1024-1024_PS-3_AN-1/models/mvtec_bottle) 实际有 LFS 指针，尽管 README 的下载位置仍有占位符。抽查 bottle 的 `nnscorer_search_index.faiss` 指针为 `sha256:2048ed120f215b7819055be91ebbd11bed8f8bf64c4f4b4a85d49012229dcbea`。[读取入口](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/bin/load_and_evaluate_patchcore.py#L75) 可查。未取大对象。E006 需按授权清单重建库，不能复用全库索引。
- LAVIDA 源码以 $d=\mathrm{cdist}/\sqrt C$，再算 $k/\sum_{j\in N_k(i)}\max(d_{ij},d_{j,(k)})$，与论文平方距离和不同。视频路径另有首帧相对的时间筛减。`train_acc.py` L24 导入的 `AvenueDataset` 未在 [dataset](https://github.com/VitaminCreed/LAVIDA/blob/56b30589ea2c8a9e28e812bcd0f1282c0243b187/dataset/__init__.py) 导出，L102 读 `reduction_k`，[样例](https://github.com/VitaminCreed/LAVIDA/blob/56b30589ea2c8a9e28e812bcd0f1282c0243b187/train/train_para.yaml#L77) 给 `lof_k: 8`、ratio 0.5 和 8 epoch。L231 将首个字符串与列表比较，XD 可能误走 AUC。应分别标识论文、公开代码和 AnoPrune 移植的密度定义，最后一项的确切实现未公开。
- S³AD 论文 §3.2 式 6 描述稀疏 FFN 后回填。代码在 L346 形成完整注意矩阵，L368 gather query 行，L473/497 已 scatter，L518–528 的后处理仍在全网格。可认定 AV 和输出投影有稀疏路径。整个 FFN 节省多少仍需实测。

### 6.2　通用算法与宿主评测

| 核验路径，均为核 / 列 | 迁移前要检查的行为 |
|---|---|
| [DivPrune @ 799e2d950aa01ba7860907f5a6d86061f885dca6](https://github.com/vbdi/divprune/blob/799e2d950aa01ba7860907f5a6d86061f885dca6/LLaVA/llava/model/llava_arch.py#L152) 的 `DivPrune` | 首步第二小排除自身，后续取最小，LLaVA 路径。核重复向量与平分顺序。E005 的 V 属于同规则移植 |
| [Tencent/AngelSlim @ 9f3a890737f4cd9988aa65418cfdbcc7e2e181c6](https://github.com/Tencent/AngelSlim/blob/9f3a890737f4cd9988aa65418cfdbcc7e2e181c6/angelslim/compressor/token_compressor/algorithm/idpruner.py#L63) 的 `idpruner`、[评分头加载](https://github.com/Tencent/AngelSlim/blob/9f3a890737f4cd9988aa65418cfdbcc7e2e181c6/angelslim/compressor/token_compressor/algorithm/utils/vision_selector_utils.py#L100)、[评测](https://github.com/Tencent/AngelSlim/blob/9f3a890737f4cd9988aa65418cfdbcc7e2e181c6/tools/run_token_pruning_evaluation.py#L103) | 默认 `mmr_lambda=0.5`、`parallel_k=1`。[作者文档 §4](https://angelslim.readthedocs.io/zh-cn/latest/features/token_compressor/idpruner.html) 的 `selector_path` 对应 [7B 评分头 @ 7619e15cbcbe97d13ecb79edbd732fd5a2def115](https://huggingface.co/AngelSlim/Qwen2.5-VL-7B-Instruct-Selector/tree/7619e15cbcbe97d13ecb79edbd732fd5a2def115)，有 config、模型定义与 safetensors。纯异常分替换版应标 MMR-A |
| [AIM-SKKU/ZOO-Prune @ c7d05ca3a12a23f3138efd9c021445e2939d8d4f](https://github.com/AIM-SKKU/ZOO-Prune/blob/c7d05ca3a12a23f3138efd9c021445e2939d8d4f/LLaVA/llava/model/llava_arch.py#L156) 的 `select_tokens_sads`、L422–480 及 [评测脚本](https://github.com/AIM-SKKU/ZOO-Prune/blob/c7d05ca3a12a23f3138efd9c021445e2939d8d4f/run_zoo_prune.sh) | 首点取最高敏感度，后续乘最小距离。用 Qwen merger 时另定扰动前后张量、随机种子，计入额外投影成本 |
| [MULTI-cau/AnchorPrune @ 0e0098b591133433f787e870383ca7ad406e2486](https://github.com/MULTI-cau/AnchorPrune/blob/0e0098b591133433f787e870383ca7ad406e2486/anchorprune/selection.py#L78) 的 `adaptive_relevance_anchor`、`importance_weighted_expansion` 与 [Qwen 分支](https://github.com/MULTI-cau/AnchorPrune/blob/0e0098b591133433f787e870383ca7ad406e2486/anchorprune/qwen.py#L266) | `_get_image_features_patched` 和 `_igfps_continue_with_presel` 接完整塔输出。原相关性与替换成 A 的版本分名，核当前 Transformers 接口，隔离补丁进程 |
| [MMAD @ 49db95b39b49acd344c7b915d0b422b09d303102](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/Transformers/internvl_query.py#L189) 的 `generate_answer`、[caculate_accuracy_mmad](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/helper/summary.py#L14) | 原生示例的模板和末字母规则可读。汇总会处理无效选项，另按题单左连接，缺答计错。修订七任务 39,670 问与原版有差异。对照 [03 册](03-Benchmark与评价指标.md) 固定文件、选项和分母 |
| [VisA-D&R @ d85bec0eefdbd31be15ddbec2acc035ca96687cb](https://github.com/honda-research-institute/Anomaly-OneVision/blob/d85bec0eefdbd31be15ddbec2acc035ca96687cb/scripts/eval/test_detection.py#L76) 的 `eval_model` → [cal_metrics](https://github.com/honda-research-institute/Anomaly-OneVision/blob/d85bec0eefdbd31be15ddbec2acc035ca96687cb/scripts/eval/calc_accuracy.py#L5) | `VisA/test_data.json`，逐图贪心生成，响应中出现 Yes 或 yes 判阳性，按类算四指标再平均。推理题生成另走 `test_reasoning.py`，AnoPrune 的 Qwen3-32B 裁判适配仍缺。与首位 logit 阈值不等价 |

[Qwen2.5-VL-7B-Instruct @ cc594898137f460bfe9f0759e9844b3ce807cfb5](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) 的五片索引与[本地资产记录](../../../projects/industrial-visual-routing/ASSETS.md)相符。HF [dinov2-small @ ed25f3a31f01632728cabb09d1542f84ab7b0056](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) 有权重清单，作者代码走另一条 Torch Hub 加载路径，仍要锁上游提交与实际文件哈希。未检查本机或服务器的可运行环境。

**其他边界。** [ESOM @ a3374e520bbf2e21b6c45f111e29c3db2d75c47b](https://github.com/Kamino666/ESOM_OpenDef-Bench/tree/a3374e520bbf2e21b6c45f111e29c3db2d75c47b) 仅 README 和 LICENSE，[双流仓 @ 2b3eb4242d75c03abb0e4e80d75ed07a7ad060fd](https://github.com/Y-M-Zhong/dual_stream/tree/2b3eb4242d75c03abb0e4e80d75ed07a7ad060fd) 为稿件资料，均文 / 阻。[ViPDA 所列入口](https://github.com/guangpintao/ViPDA) 本轮未取得公开实现。ActiveInspect、IndusAgent、ADClaw 仅核论文所列比较，代码缺、资源 `unchecked`。表 3 通用注意力移植的作者脚本随 AnoPrune 一并待发，部分原作固定版本见 [04 册 §2](04-竞争方法与实验对比协议.md)。


<a id="recommend"></a>
## 7　面向 E006 的分级与公平比较

**版本说明**　本节保留调研时的 53＋3 项草案、估算及建议。随后 [E006 §1.2](../../../projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/PLAN.md) 采纳五类对照，增补 6 个单宿主和 2 个外部配置。执行以更新后的 59＋5 项清单和计划 §4 为准。

### 7.1　名单与主张绑定

**调研时的草案可回答组件是否改善历史问题。** [单宿主矩阵](../../../projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/matrix.csv) 共有 53 行，含 7 个对照、13 个 D 变体、19 个 A 变体和 14 个 β 变体。[工业表](../../../projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/industrial.csv) 另有 3 行。以下“补”均为当时的评审建议。是否必须做取决于准备发布的结论。

| 档位 | 具体方法 | 理由及应报告的名称 |
|---|---|---|
| **必须纳入 · 草案已有** | D 全量、V、AN、ST、DY、AN16、AP192 | 全量给上界参照但可能被超过。V 隔离库，AN 防止复杂策略输给简单选点，ST/DY 固定 β 端点，AN16/AP192 隔离中层分与模板乘子。后两者均标 AnoPrune 受控变体 |
| **必须纳入 · 工业比较已有** | PatchCore224、AnomalyDINO672、DINO192 | 前两项回答能否直接报警，后一项回答外部异常图能否让同一 Qwen 读得更好。外部骨干成本不可隐去 |
| **必须纳入 · 声称优于工业异常选点时补** | PatchCore Map Selector 固定 192 移植 | 附表 D 最强外部近邻，现有 PatchCore224 只判图。建议用同图同库、同一热图同时报直接判决与 Qwen 判决。保留 1-NN 同源版，另列 5-NN 论文近似版。两者均非附表 D 原样 |
| **必须纳入 · 主张评分创新时补** | MMR-A，D2/D3 再加异常权重乘最远距离、AnchorPrune 式保护后扩展 | 先做等价式核对，已有 ST 可覆盖严格等价轨迹。单独改变首点，再用预先固定的归一化权重检查尺度效应。只对不同轨迹新增判分。若主张超越原算法，另跑其原始信号与默认配置 |
| **建议纳入** | SETS-VLM 同位 L1、ADoRe 单层截尾/跨层秩、KeepAD 式局部保底、Uniform 与 Random、多样性乘异常分 | 依次排查单模板差分、无需目标库、局部连贯性、简单空间采样和乘法替代。Random 固定多种子，报告波动。优先补能区分当前成功变体的那一项 |
| **建议纳入 · 扩展任务才需要** | SETS-DINOv2、ZOO-Prune、原版 AnchorPrune、完整 AnoPrune 双图和 VisA-D&R 分支 | 有外部编码预算时测 SETS-DINOv2。主张通用性时正面对照通用强法。主张超过 AnoPrune 原系统时，其相同任务、正常权限、动态预算、提示交叉比较升为必选 |
| **仅作辅助参考** | KeepAD/ADoRe/Fast-ZSAD 原视觉塔，S³AD、VMAD/LTC、Triad、ViPDA、EAGLE、BBox、高清重读工作 | 必须在相关工作解释，当前不放进固定 192 同宿主主表。若转为早剪、适配接口或二次读取，就把相应原系统升级为直接比较对象 |
| **暂不纳入** | VA-GPT、LAVIDA、ESOM 完整视频系统，LAVIDA 静态融合主榜，未核权重的替代模型 | 时间上下文、伪异常训练、聚合语义或资产不匹配。若未来研究融合，另做密度方向×是否融合，统计被吸收证据和输出失真 |

### 7.2　什么条件下可以说“更好”

**起点为历史实测。** [E005 报告 §1–2](../../../projects/industrial-visual-routing/experiments/E005-divprune-anomaly-routing/REPORT.md)、[质量表](../../../projects/industrial-visual-routing/experiments/E005-divprune-anomaly-routing/results/quality.csv)、[执行配置](../../../projects/industrial-visual-routing/experiments/E005-divprune-anomaly-routing/results/execution.json)、[证据位置](../../../projects/industrial-visual-routing/experiments/E005-divprune-anomaly-routing/README.md)，`local-measurement`，成果源 `a04c1660b6ab3034b7cfba34777ab947ebdf761c`。VisA 微小组 ST、DY 均命中 709/722，选全 284→87，检出 275→250，误报 55→50 / 962。DY 救回 26、丢失 51。AN 检出 281、误报 59，D 全量检出 287、误报 47。故仅超过 DY 或提高格召回，无法支持压缩方法改善判决。

| 比较问题 | 固定条件和能成立的结论 |
|---|---|
| 同一宿主的哪一步有用 | 同 Qwen2.5-VL-7B、672²、SDPA、相同精度和输入哈希，完整塔 2,304 patch→576 merger 行，保留 192 个原行及 M-RoPE（33.3%，超出 AnoPrune 默认 5%–25% 区间），恢复原序。统一第一答案位 Yes−No logits。AN→AN16 同时改层和聚合，AN16→AP192 只增加库内首张参考图相似度，AN16→A2-16 检查加多样性。A2 有秩映射，核并列与首点 |
| 适配者获得了多少额外信息 | 分开单图无库、单图可用同类库、库内一张模板参与选点、额外参考图入语言模型、外部专家、适配或跨域监督。给能用库的方法相同 ID、产品身份、训练图数、参考顺序和数据权限。另报每图行数、特征维数、库字节、构建与检索时间。不得用异常掩码挑模板或配额 |
| 固定误报下哪些图真正改变 | 草案正常库 876 张，KSDD2 开发 631，独立正常校准 11,508，三库测试 4,891。按库、产品、配置单独取正常校准第 $\lceil0.95n\rceil$ 小值，严格大于才报警。保留实际 FP/N、阈值同分、同图救回与丢失、逐产品及宏 AUROC/AP。ROC 上 5% FPR 插值只作描述 |
| 是否值得复验 | 按草案，VisA 原图面积 <0.25% 的 722 图，对 ST 和 AN **各自**净增检出，分别最多净增 9 个 FP、宏 AUROC 最多降 0.5 pp。完整报 11 个代表点和所有档位，优先相邻两档都过的区间。同组配对重抽，校准组独立重抽并重定阈值，2,000 次、seed 42。MVTec 单列，KSDD2 微小仅 8 张。历史数据参与选题，最终确认仍需独立样本 |
| 匹配成本是否真有收益 | 视觉塔内报逐层实际幸存数、末层数、原图重编码和回填。入口压缩报查询/参考/附图/提示分项、实际分布。单图冷启动和多问复用分开。独占同卡同后端、B1、同热身，分开读图、视觉、建库摊销、在线检索与排序、prefill 到 logits、完整生成及输出长度，报峰值、均值和尾延迟。缓存图只用于诊断，不据此宣称上线加速 |
| 超过整套工业 QA 方法 | MMAD 原题版本、四源、五任务/七任务分列，逐图和逐题 ID 对齐。重建 T、A、PatchCore 排名时固定同一批逐图 K；重建系统时各跑自身预算策略，再匹配总成本。加减模板和提示正交。严格遵守 [MMAD 主榜规则](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/LEADERBOARD.md#main-track-rules)，用母库正常样本建库的结果单列扩展轨 |

**先做哪项比较。** 若只评审现有草案，先读 AN16、AP192 与 A2 第 16 块的配对结果，再读 β 曲线。若后续补工业对手，先用 PatchCore224 同次前向输出的原始热图选点，并保留其单独报警分。若两种外部图都能提升几何覆盖，而报警不升，下一阶段应优先查证据读出和原像素尺度。若只有 ST 类方法胜出，先用 MMR-A 排除首点与尺度效应，再判断局部抑制的贡献。

**数据与资源。** MVTec AD 2019、VisA 20220922、KSDD2 沿用[资产表与许可记录](../../../projects/industrial-visual-routing/ASSETS.md)，各库 `requirements-listed`。MMAD、VisA-D&R 原始题单与作者实验版本对应仍 `blocked`。除核标注版本，需按母图文件哈希、重编码近重复图、同一工件和多问分组隔离。已看过 VisA 或 MVTec 测试结果后，再在其衍生问答上调试不构成独立确认。

[计划 §4](../../../projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/PLAN.md) 的 `estimate` 仅适用于已规划单宿主，按 E005 资源账推算为 60–120 GPU·h、每卡峰值低于 23 GiB、新增磁盘 60 GiB。不能覆盖新增对照、外部专家、训练或整套问答。原五项复用须按清单和同图回放核对。本轮没有新的实测、执行脚本或资源授权。

### 7.3　检索范围和判断修订

2026-12-17，先读专题 01–04、设计建议、IDEAS、E005 和 E006，按[跨课题索引](../../../../knowledge/research-reuse.md)及[设计空间](../../../../knowledge/framework.md)回看已有和归档路线。外查 arXiv、OpenReview、ICLR 投稿全文快照、CVF、ECCV、期刊、项目站、GitHub 默认树和固定源码、HF 文件清单。用 `industrial anomaly / defect / MVTec / MMAD` 交叉 `token pruning / patch-wise adaptive inference / sparse attention / ROI tokenizer / token merging`，再按 `normality / reference discrepancy / maximal marginal relevance / weighted farthest point / spatial suppression` 反查。沿 AnoPrune §2、附 A.2、B.2–B.3、B.7 与引用 [10]、[12]、[15]、[23]、[24]、[30]、[33]–[35]、[40] 回溯。覆盖早期检测器、2023–2025 通用与工业工作及 2026 年新稿，按原作和移植归并。

| 原判断或易混点 | 新证据与修订 | 状态 |
|---|---|---|
| 只看 AnoPrune 双图主表 | 单图附表 C 已覆盖正常库 Top-K 报警。附表 D 才是 PatchCore 选点；表 I 改的是参考侧 | verified |
| ADoRe 仅有收录摘要 | 论坛 ID、文件名、匿名 PDF 内容和哈希已核。修订稿及正式决定尚未取得 | 原稿 verified，决定 pending-check |
| KeepAD 同样用加法，是否等同本方案 | 式 1–4 与本地 select 对照，门控原型与贪心已选集不同。展开 ST 后，MMR 才是直接形式先例 | verified |
| 有仓库就能复验 | 默认树、入口、核心调用和实际资产分列。LAVIDA 导入与参数问题、VMAD 刊版差异、S³AD 权重选择仍需在对应协议下解决 | pending-check |

独立复核后，已回查并修正零方差预算、层数与早退、归一化常数、跨域指标分母及大缺陷的容量限制。复核依据为上述原文、源码与已同步的历史汇总，未回读服务器私有逐图文件。所有新比较均为建议。[评测口径](../../../../protocols/benchmark-evaluation.md) · [计时口径](../../../../protocols/latency-measurement.md) · [证据规范](../../../../protocols/reproducibility.md)
