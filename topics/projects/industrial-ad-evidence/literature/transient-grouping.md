# 合并后再展开，恢复了哪一部分缺陷证据？

2026-12-27 访问 · Tier 1 · [DINO37 研究树](../experiments/E001-budgeted-evidence/TREE.md) · [正常参考与窗口](budgeted-context.md) · [检索口径](exact-search.md) · [跨题索引](../../../../knowledge/research-reuse.md)

**优先检验格内差值有没有回到正确的内容上。** 临时共享计算、合并后保留旧输入、正常偏离选址、按图分配名额都有先例。这里值得区分的两个解释是，恢复特征找回了具体缺陷，或恢复特征只改变了候选之间的分差和门槛。固定同一批经过中间块的代表，在展开时交换不同格的残差包，是一次能改变判断的对照。以下建议均属 `workspace-inference`，未执行。

## 现有结果给出的限制

**local-measurement**　[六品开发汇总](../experiments/E001-budgeted-evidence/results/overview/DINO37ef-inverse.csv) 与[评分登记](../experiments/E001-budgeted-evidence/results/runs/20261227T025150Z-gpu39-e995d81f8acc49848ab2e83cbaaf793a.json)。原八参考、各品 16 训练正常，DINOv2-S/14，784 方图，第 3 块同位选 392 格，外围均值、无权，VH 与 2048 像素远距伸长。T16 各方案按训练正常最高分严格判阳。微小与联合过半分母 213，误报分母 231。m14 是对同品开发正常不放回抽 14 件、取最高分作门槛的微小召回期望，再对产品等权。联合连续覆盖在未报时计零。下表是既有开发诊断。

| 展开时点和读出 | T16 微小 / 误报 | 报警且过半 | 不看报警的过半 | m14 | m14 联合连续覆盖 |
|---|---:|---:|---:|---:|---:|
| 原生第 12 块 | 148 / 9 | 111 | 134 | .7863 | .4992 |
| 第 11 块后展开，直接读第 11 块 | 162 / 21 | 132 | 154 | .7631 | .5040 |
| 第 11 块后展开，完整算第 12 块 | 162 / 10 | 121 | 136 | .8015 | .5017 |
| 压到第 12 块结束后展开 | 159 / 11 | 119 | 136 | .8018 | .5152 |

**workspace-inference**　同样读第 12 块，末块是否恢复全长，纯几何过半都为 136，m14 相差不到 .001，联合连续覆盖反而是最后展开更高。不能仅凭比原生高几个检出便归因于完整末块。第 11 块有更多过半，也有更多误报，应该和原生第 11 块的 162 / 17、126 过半一起读。没有把多个深度、配额或多次使用同一查询视作独立重复。

实现依据为 [Layout.fold / unfold](../experiments/E001-budgeted-evidence/reexpand/core.py)、[Stage.compress / encode / build](../experiments/E001-budgeted-evidence/reexpand/stage.py) 与[同批源码快照登记](../experiments/E001-budgeted-evidence/results/runs/20261227T024730Z-gpu39-ff6eb8d852774820ace0a654e955a241.json)。本地基线提交 `a387cf4028baafab2f3628a5e2b438a6919a00f6`，以 Run 的 source.json 和源码快照为准。此批 core.py 和 stage.py 的 SHA256 分别为 `d9c442fcb62955166feb9179d99b9121bb9c7dc14f066d0fffc14ff7f5f9a44e`、`33911452b1e2dea4fa351d8c9b9803877aa865212d7255d29e4018b724d45b6f`。模型 `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`，数据 `Real-IAD/Real-IAD@6713deac4c5fb286c2139b2d674258a25af5ddde`。同位选择把每个 2×2 格内四个查询点分别与八件正常同格的全部候选匹配，再取最难解释的一点。处理某件参考时排除自身。聚合代表和归档旧输入发生在此之后。

## 哪些操作已经有直接先例

原文核查均为 `primary-paper`、阅读状态 `partial`。每条注明实际核查的版本和位置。HTML 按节、公式与表定位。外部方法代码和资源均 `unchecked`，执行 `not-run`，结果 `n/a`。最后一列是本次判断。

| 原文、版本和位置 | 原文操作与实验口径 | 对 D37 的边界 |
|---|---|---|
| [Bolya、Hoffman，Token Merging for Fast Stable Diffusion，CVPR Workshops 2023 会议版 PDF p.2，印刷 p.4600，图 2、§§3.1–3.2](https://openaccess.thecvf.com/content/CVPR2023W/ECV/papers/Bolya_Token_Merging_for_Fast_Stable_Diffusion_CVPRW_2023_paper.pdf#page=2) · [p.3，印刷 p.4601，§4.1、图 5、表 2](https://openaccess.thecvf.com/content/CVPR2023W/ECV/papers/Bolya_Token_Merging_for_Fast_Stable_Diffusion_CVPRW_2023_paper.pdf#page=3) | 初始方案在每个子层前合并、子层输出展开后再加原跳连。分类器自由引导的两路共用目的点随机性比独立随机更好。Stable Diffusion v1.5，2000 张 512² 生成图对 5000 张验证图算 FID，单卡 4090。 | 共享一次残差更新已有明确先例。扩散中的条件/无条件两路与独立工业工件不同，但提示要排除两侧共享采样模式造成的匹配优势。 |
| [Norouzi 等，ALGM: Adaptive Local-then-Global Token Merging for Efficient Semantic Segmentation with Plain Vision Transformers，CVPR 2024 会议版 PDF pp.4–5，印刷 pp.15776–15777，§3.3](https://openaccess.thecvf.com/content/CVPR2024/papers/Norouzi_ALGM_Adaptive_Local-then-Global_Token_Merging_for_Efficient_Semantic_Segmentation_with_CVPR_2024_paper.pdf#page=4) | 早层按窗口内两两余弦相似度均值决定能否池化，后续再全局配对，最后依索引复制回原位置。语义分割，见同版 PDF p.1、印刷 p.15773 图 1 的 ADE20K 吞吐和 mIoU。 | 同尺度适配只取局部排序。比较时明确固定数量取代论文阈值，且省去第二段全局合并。 |
| [Bercy 等，Decoder-Agnostic Token Merging for Vision Transformers: A Systematic Study of G2TM，arXiv v3，2026-12-21](https://arxiv.org/abs/2609.18279v3) · [§§3.4–3.5、4.1、4.4](https://arxiv.org/html/2609.18279v3#S3.SS4) | 邻接连通分量取均值。训练时掩码，推理时真的缩短序列，按解码器需要复制代表。ADE20K 验证 mIoU，A100、批量 1 的中位吞吐。 | 复制代表、保留全长但掩码、真实缩短是三种不同的成本。训练课程和论文速度不能移给冻结塔。 |
| [Montello 等，ClustViT: Clustering-based Token Merging for Semantic Segmentation，arXiv v2，2026-05-01，初稿 2025-10-02](https://arxiv.org/abs/2510.01948v2) · [§§III-B–D、式 6–7、表 I、Infrastructure](https://arxiv.org/html/2510.01948v2#S3.SS4) | 保留原始组员特征，更新后把代表分给组员，拼接原始特征，经两层 MLP 再生成。表 I 的 ADE20K、Segmenter、ViT-B，原生 mIoU 49.22、36.06 图/秒，k=1、ip=4 为 48.20、41.66 图/秒。吞吐用 3090，训练另用 H100。 | 和跨多层压缩、保留输入再恢复很接近。这里的训练式聚类与再生成不能等同于未训练的加法。作者页标作投稿，按预印本引用。 |
| [Nguyen 等，StructSAM: Structure- and Spectrum-Preserving Token Merging for Segment Anything Models，arXiv v2，2026-06-22](https://arxiv.org/abs/2603.07307v2) · [§§3.2–3.3、§5 Q4 表 2](https://arxiv.org/html/2603.07307v2#S3.SS3) | 用特征空间梯度保护含边缘的整格，优先合并平坦格，注意力后复制回原网格。SAM-B、DIS5K、合并率 .55 的边界 IoU，完整 45.6、随机选格 43.2、随机目的点 45.4。 | 优先检验保护哪些格。原文是提示分割、每次注意后恢复，不能支持跨数块恢复必然保住缺陷。 |
| [Bolya 等，Token Merging: Your ViT But Faster，ICLR 2023，arXiv v3，2023-03-01，PDF pp.3–4 式 1、表 1f](https://arxiv.org/pdf/2210.09461v3#page=3) · [版本](https://arxiv.org/abs/2210.09461) | 用 log 组大小修正注意力，等效于对同一键增加副本。ImageNet-1k 的不同预训练系列对这一修正反应不同。 | [D37b](../experiments/E001-budgeted-evidence/results/runs/20261227T023255Z-gpu39-8267e27aa0274985b5e03d76995ee6e3.json) 的四份复制检查可以检验重复键造成的 softmax 权重变化，不能恢复本来不同的四个键。无须仅因数量为四就预设四倍最优。 |

## 正常引导和工业定位

**primary-paper**　以下按所读预印本版本陈述，未用搜索摘要补原文。

- [Damm 等，AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2，arXiv v1，2024-05-23](https://arxiv.org/abs/2405.14529v1) 的[§3.1 式 1–3 及其后聚合定义](https://arxiv.org/html/2405.14529v1#S3.SS1)以正常库最近距离评分，图分取最高 1% 的均值。该统计量在恢复时复制位置会改变有效权重。这里沿用远距双峰，不能将两者的读出混同。
- [So 等，AnoPrune: Training-Free Normality-Guided Token Pruning for Industrial Anomaly QA，arXiv v1，2026-12-03](https://arxiv.org/abs/2612.05432v1) 的[§§3.2–3.4 式 1–6](https://arxiv.org/html/2612.05432v1#S3.SS2)用中层正常记忆，单个输出 token 取覆盖 patch 的最大偏离，另有参考相似度权重。用八邻域 Moran’s I 和训练正常的 75%、95% 分位在 5%–25% 间分配保留率。[§§4.1–4.4 表 3、图 6](https://arxiv.org/html/2612.05432v1#S4.T3) 的 Qwen2.5-VL-7B 无空间提示对照，MMAD 五项均分固定 13.4% 为 66.98，自适应均值 13.4% 为 67.33。微小按重叠 token 不超过 1% 定义。减量发生在视觉编码之后，不能直接推出塔内加速或生产误报。
- [Hou 等，Keep the Needle, Prune the Haystack: Defect-Preserving Token Pruning for Efficient Zero-Shot Anomaly Detection，arXiv v3，2026-08-09](https://arxiv.org/abs/2608.03681v3) 的[§§3.1–3.4 式 6–7](https://arxiv.org/html/2608.03681v3#S3.SS1)先训练检测头，再训练第 8、12 层选择器。先保每格代表并补救，再按风险整块选。最近幸存点只回填异常响应，图级分只读幸存位置的特征及 CLS 等分支。按[§4.1、表 1](https://arxiv.org/html/2608.03681v3#S4.SS1)，骨干名为 CLIP ViT-L/14@336px，计时输入 518²，FP32、批量 1、RTX 5090、前向吞吐，剪枝方案到第 21 层。六个工业基准均值从不剪的图/像素 AUROC 94.1/95.2 到 L8 prune70 的 92.2/93.0。
- 同文[表 5](https://arxiv.org/html/2608.03681v3#S4.T5)在 MVTec AD→VisA、L8 prune70、平均 L12 保留 47% 下，固定、同批名额打乱、自适应的图 AUROC 分别 82.0、84.8、86.1，完全遗漏率分别 5.50%、4.50%、0.42%。[附录 B 式 17–18](https://arxiv.org/html/2608.03681v3#A2)按 37×37 格与掩码任意交叠定义目标，在复制响应之前数实际幸存点。表 5 的 47% 是第二次筛选的保留率，[表 3](https://arxiv.org/html/2608.03681v3#S4.T3)给累计约 14%。不能把这些遗漏率当作工件级漏检。v2 标注撤回，此处核的是恢复发布的 v3。
- [Ma 等，AnomalyPruning: Crop-Adaptive and Attention-Distilled Token Pruning for Industrial Anomaly Detection with Large Multimodal Models，arXiv v1，2026-12-24](https://arxiv.org/abs/2612.40326v1) 的[§§4.1–4.3、§5.1 表 1](https://arxiv.org/html/2612.40326v1#S4.SS1)以全图和裁块内部一致性分预算，在语言模型前及内部压缩。LLaVA-OneVision-7B，MVTec AD、MMAD 图级分类，效率含首 token 延迟。这里没有借用其准确率说明像素定位。

## 先做哪些能否定解释的对照

以下各项均为 **workspace-inference，未运行**。沿用开发六品同一工件、原八参考、T16 及一次固定的 B3 同位名额。查询、建库和拟合三者的处理要逐项写清。所有分支各自从同一 T16 重新得到门槛，另报沿用门槛时的纯判决变化。真值、配对和完整塔误差只在事后评估，不进排序。

### 1. 首选，固定中间计算，只改回填内容

令某个未保护格的四个输入为 \(x_{gi}\)，初始均值为 \(r_g\)，压缩计算后的代表为 \(y_g\)。当前恢复式为 \(y_g+(x_{gi}-r_g)\)。比较时固定所有代表、保护格和排序，同一张图不必多次运行压缩段。

| 回填 | 能分辨的因素 |
|---|---|
| 原位残差与只复制 \(y_g\) | 接近已有 [D37a](../experiments/E001-budgeted-evidence/results/runs/20261227T022654Z-gpu39-e3f15793f8834b01ab9b6daa75b0009b.json) 的零残差，但这次应在同位分配、原八参考、同一读出上比较。 |
| 格内四位置循环置换 | 负对照。固定均值时仅将最终特征换位。若后续块无新位置输入且全局注意力对排列等变，全局查库下无约束最大分在精确算术中应相同。若只置换参考，全局检索连查询位置也应不变。若置换查询，远距约束与 VH 会受影响。 |
| **同图异格交换整包残差** | 仅在未保护格中，按代表范数和残差均方能量预先分层，按固定顺序在层内无自配循环。四个相位一起搬，精确算术中保留残差总池及每格均值，破坏与本格代表的绑定。若某层只有一个格就并入邻层，同时报告交换比例、半精度回写后的均值漂移和能量误差。另给未交换对照走相同收集和散回。 |
| 只给组代表和保护点查库，按其原格归属回填距离 | 受 KeepAD 启发。先给最近距离响应复制分配原位置，再用同一栅格平距规则选远距双峰。若两侧都只复制特征、末段没有展开后再计算，重复相同库键不会改变最小距离，此臂应能复现复制特征的全查结果。 |

**解释顺序。** 先固定原位参考库，只改查询，再交叉改库，让查询与参考各自独立执行相同的无标签规则。若只扰查询会掉、双侧同步改规则就恢复，要先考虑库与查询分布匹配。如果异格交换不差于原位，而两者都胜过置零，新增候选的离散程度可能已足以解释结果。若仅原位能保住未保护区的真实命中且错配掩码不增，才有理由继续研究残差携带的局部内容。交换仍改变方向与位置编码的绑定，不能把一切损失都归因于缺陷纹理。

**两个必要的空检验。**

- 784 下 56×56 个 patch 对应 1024² 原图，一个 2×2 格的最远两个中心约相距 25.86 像素，小于 far32 的 32。四份复制不能让同一格占据双峰，但平距首选位置会改变邻格能否配对。应分开记录无约束第一峰、满足远距的第二峰和 VH 后交付。不要把全格都记作四个独立幸存位置。
- 固定分组和代表函数 \(R\)，若为均值或固定相位，满足 \(R(x+\mathbf 1d)=R(x)+d\)。共享增量 \(d=y-R(x)\) 后立刻再折，得到的代表正是 \(y\)。所以每层共享增量后展开再折回，与跨层只加一次累计增量，在没有更换分组、加入逐点操作或数值舍入时恒等。若要鉴别更新时机，应让恢复后至少有一个不共享的运算，例如仅末块 MLP 按点计算、注意力仍共享。实际逐层往返另有舍入和带宽成本。

### 2. 正常库提供了额外信息，还是只保护了边缘？

同一 B3 特征、同一 2×2 排列、固定 392 个完整格，保留当前 [within 与 context](../experiments/E001-budgeted-evidence/reexpand/inside.py) 对照，再加入 StructSAM 风格的跨格 Sobel 特征梯度，按每格最大梯度保留。另用 ALGM 风格的格内两两余弦均值反向排序。只借用选址准则，均沿用本地同一均值代表、同一复原及同一末块。正常同位查库的开销只在实际使用它的路径上计入。

优先看两种排序有分歧的格。把同位和梯度都选的格固定，各自仅替换余下等量格，增加按梯度分位和到边界距离分层的等量随机替代。先保持末层参考固定以隔离查询选址，再让参考同法重建。若无参考梯度恢复同位的大部分微小检出和未保护区过半，并省去首查费用，先放弃“正常参照提供必要语义”的强解释。

### 3. 如果研究按件保留量

[KeepAD 表 5](https://arxiv.org/html/2608.03681v3#S4.T5)已有同均值和同名额集合置换。[AnoPrune 式 3–6](https://arxiv.org/html/2612.05432v1#S3.SS4)提供比单看最大值更强的可运行对照。可在 B3 热图计算八邻域空间自相关，用独立于支持的 T16 估计固定分位点。恒定图预先定义为零，报告删去一件训练正常后的档位翻转。T16 的 95% 尾部很不稳定，不主张用它保证未来缺陷率。Moran’s I 同时受高值和低值成片影响，另将热图位置打乱保留分值直方图并核名额变化。

按品打乱名额时保留整套档位频数，另按品和原始上界得分分层打乱，检查是否只因给高分图更多预算。后者只作离线诊断。仅匹配平均点数时，注意矩阵对数仍随长度平方变化，必须另给实际同卡成本。若固定档或置换已达同样效果，保留静态方案。

### 共用判据和停止条件

- 分列完全未保护、有部分保护、已保护过半的真实缺陷，额外报告保护区交叠 patch 的比例和原像素面积比例。单代表经过中间块、原位旁路残差、完全未算的区域分列。它们与 KeepAD 的实体 token 存活定义不同。
- 图级保留微小检出、误报、G02 配对、m14、roc05。几何分列纯命中、纯覆盖、同时报警且过半、未报警置零的连续覆盖。另以同品其他阳性掩码估计位置偏好。统一 VH 时再给一个只用末层图的位置头，排除 B3 本身已提供最后定位的解释。
- 计时从内存 RGB 到主机报警与阳性 2048 索引，保留完整 784、同深度原生以及最接近均时的完整缩图。计入排序、搬运、归档和复原、末层查库、密算回退。报每品和整体均值、P95、驻留及瞬时峰值。查询和参考相同方式处理时，另列建库费用。
- 若只在 T16 单门槛、单次抽库或单一层位有利，或异格残差也有同等收益，先保留归因反例，不据此冻结新部署规则。

## 检索记录和盲区

仓内依据包括[跨题索引](../../../../knowledge/research-reuse.md)、[粗压缩展开的归档裁决](../../../archive/coarse-to-fine-feature-expansion/STATUS.md)、本题[视觉证据](visual-evidence.md)、[参考上下文](budgeted-context.md)、[最近距离](exact-search.md)与[缩图](resize-evidence.md)。外部以公开术语查 `token merging unmerging residual dense prediction`、`token merging residual original tokens restoration semantic segmentation`、`industrial anomaly detection normal anomaly map token pruning`、`normality-guided token pruning anomaly`、`ALGM`、`ClustViT`、`Focus and Merge` 及 `ADoRe`。只使用官方会议原文和作者预印本支持上文结论，版本日期取 arXiv Submission history，未把预印本日期当作录用日期。

本轮未充分核实 Focus and Merge、ADoRe 的一手全文与测试条件，未将其用于方法判断。没有穷尽非公开审稿稿件、多语言专利、视频跟踪与扩散缓存方法，未对照外部代码，也没有为这些文献跑本地复现。检索不足以主张首次提出。未访问项目的独立校准或预留样本。
