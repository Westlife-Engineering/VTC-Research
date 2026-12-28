# 训练日程、数据覆盖与检查点选择

2026-12-28 · Tier 1 · literature partial。[共享预热与专项训练](training-and-routing.md) · [宽度与学习率](adapter-fit.md) · [实验入口](../experiments/E001-routing-adaptation/records/TRAINING-DIRECTION.md)。从[复用索引](../../../../knowledge/research-reuse.md)及补充线索出发，核对下述指定版本和位置。题目、数据、模型及压缩预算不同，不用论文表中成绩给本项目方法排序。下列原文读数标为 primary-paper，段末建议为 workspace-inference。

## 不同方法怎样获得可比的训练机会

- **VisionSelector: End-to-End Learnable Visual Token Compression for Efficient Multimodal LLMs**。[arXiv 2510.16598v2，PDF 第 17 页 Table 8 与表后超参数讨论](https://arxiv.org/pdf/2510.16598v2#page=17)。首页标 ACM MM 2026。正文将 Config 7、8 用来讨论学习率，但 batch 同时从 32 改到 16。表内同 batch 16、同数据与退火、同 1024 维和近零初始化的是 Config 6、8。学习率从 10⁻⁴ 改到 5×10⁻⁵ 后，Avg 从 96.07% 到 96.13%，分任务并非同向。这个受控差距比正文所用两项的差距小，未由此确定随机误差。
- **Text-Residual Visual Token Pruning for Efficient Vision-Language Models via Reinforcement Learning**（RLTR）。[arXiv 2612.10406v1，2026 预印本，PDF 第 7 页 Table 5 及其后消融](https://arxiv.org/pdf/2612.10406v1#page=7)。保留 B=3 和其余表内超参数，学习率 10⁻⁵、5×10⁻⁵ 的保留率为 88.4%、76.9%。第 5 页另述监督初始化与强化学习阶段，不能把该变化套用到冻结宿主上的任务交叉熵训练。首页有 2027 版权行，此处只据 arXiv 版本取证。
- **PlanePruner: Plane-Guided Visual Token Compression for 3D Spatial Reasoning**。[arXiv 2612.40503v1，2026 预印本，PDF 第 5 页 Implementation and checkpoint selection 与 Paired controls](https://arxiv.org/pdf/2612.40503v1#page=5)，[第 21 页 Table S17](https://arxiv.org/pdf/2612.40503v1#page=21)。其可训练消融固定初始化、顺序和监督，按统一的开发规则分别选权重。完整训练为 8,466 次更新，按两个预算的 ScanQA 开发 EM 均值选择，平局取较早轮次。补充材料列出种子及所选步数。外部方法复用的固定权重另算。
- **Reading Images Like Texts: Sequential Image Understanding in Vision-Language Models**。[arXiv 2509.19191v2，ICLR 2026，PDF 第 35 页 Figure 22 附近的训练与验证说明](https://arxiv.org/pdf/2509.19191v2#page=35)。提高损失权重可让训练损失更快下降，验证交叉熵与实际表现并不总一致。作者采用预热和余弦退火，连续五次验证未降时停止，两个模型训练 6,000 和 9,000 步。学习率及批大小也不同，模型间差异并非单一训练长度效应。

**workspace-inference**　保留三种读数。第一种等曝光等步数，第二种等候选数但各自选步，第三种给各自同等学习率或调度搜索机会。训练曲线与报警校准分开记录。不能用较低训练损失或较早开发峰值单独判定网络能力。

## 短日程和可延长的主轨迹

- **Foveated Compression: Selective High-Resolution Preservation for Token-Efficient VLMs**。[arXiv 2610.07729v2，NeurIPS 2026 VLM4RWD workshop 版本，PDF 第 13 页 §A.1](https://arxiv.org/pdf/2610.07729v2#page=13)。冻结 Qwen2.5-VL-7B-Instruct，先训练 Merger 再训练 Selector。Merger 用 200 步预热后恒定 10⁻⁴，并用权重衰减 .01 和梯度裁剪 1.0。Selector 另用 100 步预热和 2×10⁻⁴。不能把两者混为同一训练日程。
- **Reading More from the Kept Tokens: Receiver-Side Adaptation for Visual Token Compression**（CAIT）。[arXiv 2612.38367v1，2026 预印本，PDF 第 12 页 Appendix A，Training](https://arxiv.org/pdf/2612.38367v1#page=12)。2,258 步、batch 64、2×10⁻⁵，3% 预热和余弦日程，无权重衰减。多种配置只训练一次，文中对部分配置另外标注种子数量。这是可比较的设计选项，未将预热收益单独消融。
- **VCompactor: Learning Compact Vision Tokens for Frozen VLMs**。[arXiv 2612.09375v1，2026 预印本，PDF 第 18 页 §C.4](https://arxiv.org/pdf/2612.09375v1#page=18) 和[同版 HTML 的公式](https://arxiv.org/html/2612.09375v1)。对编码器宽度 W，三阶段统一 10k、4k、2.5k 次更新，各基础学习率乘 √(2048/W)。这套短日程与第 14 页 §A.3、第 15 页 Table S2 的默认训练区分。核对 PDF SHA-256 `a28e5539307764bd1f6d5040d74ce5aa9d418112f29f15940c976e283a2efad6`。这里的 W 是压缩编码器宽度，不能直接当作本实验瓶颈宽度。
- **Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations**。[NeurIPS 2024 论文集正式版，PDF 第 3 页 Figure 2 及第 4 页 Figures 3–4](https://proceedings.neurips.cc/paper_files/paper/2024/file/8b970e15a89bf5d12542810df8eae8fc-Paper-Conference.pdf#page=4)。作者比较预热后完整余弦与恒定后末段线性降至零，两边都搜索峰值。另比较末段衰减曲线形状。恒定主轨迹可在多个训练长度分叉。该实验针对语言模型训练，原文的线性末段占 20%，与 E001 的无预热 25% 余弦末段不同。

**workspace-inference**　[A8](../experiments/E001-routing-adaptation/records/SCHEDULE-EVAL.md)先在同峰值下检验预热和两种不同跨度的余弦衰减，利用 288 步快照和同批续训核对节省前缀成本。若主要差异伴随累计学习率明显不同，再在等调参机会上比较各自峰值和末段形状。对数据增量保持恒定主轨迹，以便把新工件和新机位的效应与预定总时长分开。

## 训练图片重复、训练量与网络规模

2026-12-28 · literature partial。下列结果均为 primary-paper。本文只核读所列位置。语言建模和图文对比学习在这里提供实验设计依据，不外推模型规模、重复次数或绝对增益。

- **Scaling Data-Constrained Language Models**，[NeurIPS 2023 正式版，PDF 第 5 页 §4、Figure 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/9d89448b63ce1e2e8dc7af72c984c196-Paper-Conference.pdf#page=5)以及[第 6–7 页 Figures 4–5、§6](https://proceedings.neurips.cc/paper_files/paper/2023/file/9d89448b63ce1e2e8dc7af72c984c196-Paper-Conference.pdf#page=7)。用嵌套子集和等训练 token 数对比独立数据与重复数据，每轮后重排，余弦学习率衰减十倍，不予早停。文中 8.7B 模型四遍的验证损失只比一遍独立数据高 0.5%，也记录了大量重复时中途恶化的情形。[A6](../experiments/E001-routing-adaptation/records/FIT-CURVES.md)在同序、恒定学习率、小型适配器上比较，两个控制不同。
- **Scaling Laws for Data Filtering — Data Curation cannot be Compute Agnostic**，CVPR 2024，核读 [arXiv 2404.07177v1 第 4 页 §3.1–3.2](https://arxiv.org/pdf/2404.07177v1#page=4)、[第 5 页 Figure 3 及相邻正文](https://arxiv.org/pdf/2404.07177v1#page=5)。对 128M 图文池按 CLIP 分数过滤，测试 18 项零样本任务均值。曝光 32M 时严格筛选的 10%–20% 子集较好，640M 时排序反转。其训练量按看过的图文对计，不能当成参数更新次数。
- **Selecting Repetition Counts Across Model Scales in Data-Constrained Pretraining**，2026 预印本，[arXiv 2610.05126v1 第 2 页 Figure 1](https://arxiv.org/pdf/2610.05126v1#page=2)与[第 3 页 §3.1–3.2、式 1–2](https://arxiv.org/pdf/2610.05126v1#page=3)。两种语料上，80M 与 520M 各自最小损失对应的遍数分别为 16/8 与 24/12。目标语料占比 0.8，每个重复次数都单独跑完自己的余弦日程。总训练量和通用语料曝光也随之改变。这不能推出大网络普遍应该少训，也不能把一条长曲线的中间检查点当作独立短日程的终点。

**workspace-inference**　优先按[多初始化](../experiments/E001-routing-adaptation/records/SEED-REPLAY.md)分开模型初始化与数据次序。后续若同序重复有明显退化，固定每个图与路由的对应，只在原路由和可见性分层内置换每轮位置，另设只轮换压缩视图的对照。若全局日程普遍改变端点，须区分从完整状态分叉做末段衰减与从头独立重训。重复的价值应按所在网络、数据量和训练阶段来测。

## 标签总体均衡时的产品偏差

2026-12-28 · 在 [DScale9 设计](../experiments/E001-routing-adaptation/records/BALANCE-EVAL.md)及清单冻结后补读。以下只核对指定段落，literature partial。用于检验解释边界，不作为最初设计的先验依据。

- **The Group Robustness is in the Details: Revisiting Finetuning under Spurious Correlations**。[NeurIPS 2024 论文集正式版，PDF 第 6 页 §3.2 和 Figure 2](https://papers.nips.cc/paper_files/paper/2024/file/dc4db2ff2c1aefce3b594f821ea82fe6-Paper-Conference.pdf#page=6)。primary-paper。作者先改变大类留样比例，再调整抽样概率使小批量期望均衡。Waterbirds、CivilComments 的最差组准确率优于三种单独的类别均衡策略，CelebA 仍由下采样领先。图中混合比例经过验证选择。控制总类别比例时，保留多少不同样本及其曝光次数仍是两个变量。
- **Class-Conditional Distribution Balancing for Group Robust Classification**。[arXiv 2504.17314v1，2025 预印本，PDF 第 3–4 页式 (5)–(7)](https://arxiv.org/pdf/2504.17314v1#page=4)。primary-paper。按类别分别给样本赋权，调整表示的条件均值、协方差，使条件分布接近固定的边际分布。这里依赖表示空间，区别于按已知产品与可见状态做精确计数。首页排版模板含期刊卷期，未将其作为发表证据。
- **SAGE: Subpopulation-Aware Generative Enhancement for Mitigating Spurious Correlations**。[arXiv 2609.01051v1，2026 预印本，PDF 第 4 页 Stage 2，式 (2) 及其后讨论](https://arxiv.org/pdf/2609.01051v1#page=4)。primary-paper。作者讨论簇大小倒数采样时，语义相似但被拆分的子簇会得到过多总权重，在生成模型的条件采样前合并近似标签。这里仅借用冗余可使名义均衡偏离实际信息量的警示。没有采用生成训练数据的程序。

**workspace-inference**　DScale3 的每个更新中状态比例完全一致，最后 96 步仍可混入产品先验。DScale9 两臂固定新增工件与重复数，并限制重复工件的产品、机位、路由边际。用每产品可见和非可见的配平改变条件关联。仍有两个缺口。一是正常件与有缺陷但不可见的工件均为 No，平衡二元标签不能保证二者分别均衡。二是配平只通过旧件补缺时，熟悉的图与产品少见状态同时出现。保留三状态、独立工件、不同题面、少见状态来源与难度的同表审计。现有结果无法支撑最差产品泛化或分布鲁棒性主张。

## 产品间排序与不同样本来源的影响

2026-12-28 · Tier 1 · literature partial。已知 [DScale3p 的分数移动](../experiments/E001-routing-adaptation/records/SCALE-RESULTS.md)及 [DScale3r 的同品与异品排序](../experiments/E001-routing-adaptation/records/SCALE-RANKING.md)后补读。下列内容未作为最初分析的事前依据。

- **The Fairness of Risk Scores Beyond Classification: Bipartite Ranking and the xAUC Metric**。Kallus 与 Zhou，[NeurIPS 2019 正式版，第 4 页 §4 Definition 2](https://proceedings.neurips.cc/paper_files/paper/2019/file/73e0f7487b8e5297182c5a711d20bf26-Paper.pdf#page=4)及[第 5 页 Proposition 1](https://proceedings.neurips.cc/paper_files/paper/2019/file/73e0f7487b8e5297182c5a711d20bf26-Paper.pdf#page=5)。primary-paper。按正例组与负例组的**有向**组合测排序正确率，用各自在正类与负类中的组占比加权可还原总体 AUC。交换两组的正负角色有不同含义。本项目使用产品分组且有限精度同分记半分，原文连续分数的严格不等式需相应处理。
- **Prevalence calibration as shortcut mitigation**。Kina 与 Petersen，[arXiv 2609.07922v1，2026 预印本，PDF 第 6 页 §3.3–3.4、式 (7)](https://arxiv.org/pdf/2609.07922v1#page=6)。primary-paper。文中分别用各组验证样本、按类概率倒数加权做 beta 校准，并在搜索中以跨组 AUROC 的调和平均评估候选。应用分组校准需要知道组别。本项目的独立校准只有正常工件，不能复用这项双类校准。A8c 也没有按产品拟合。
- **When Data Imbalance Helps: Robust Generalization Through Shortcut Saturation**。Chou，[arXiv 2607.10116v2，2026 预印本，PDF 第 3 页 §3.1–4.1](https://arxiv.org/pdf/2607.10116v2#page=3)及[第 4 页 §4.2、Table 1](https://arxiv.org/pdf/2607.10116v2#page=4)。primary-paper。在合成整数序列上，r 表示捷径与真值一致的训练比例，按某次记录曾在全部 2,048 个反捷径样本上答对来统计成功种子。r 从 .5 到 .9，权重衰减 .1 时单头单层从 10/30 到 0/30，双头双层从 0/30 到 23/30。§4.2 还区分一度全对和此后维持全对。该终点定义不能替代常规固定训练量或独立选步，也无法推出 Real-IAD 的最佳失衡程度。

**workspace-inference**　把产品按训练构成而非预测命中率分成两组，分别报告高可见率组的真缺陷对低可见率组的负例、交换后的结果，以及同组内的排序。若两个方向相反，平均 AUROC 可隐藏对部分产品的误判。不要据此在复查件上拟合回归、选择阈值或重新训练。检验采样配平时保留两种架构、两类负例与固定终点，并对照只用同类内部配对的判别力。

## 在短训练上筛选学习率的风险

2026-12-28 · partial。**primary-paper**　Li、Jamieson、DeSalvo、Rostamizadeh、Talwalkar，[Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization](https://www.jmlr.org/papers/v18/16-558.html)，JMLR 18(185):1–52，2018 正式期刊版。[PDF 第 6–7 页 §3.1 与 Figure 2](https://www.jmlr.org/papers/volume18/16-558/16-558.pdf#page=6)阐明逐轮筛选的风险。当中间损失与最终损失可能相差较远，或两个配置最终很接近时，区分二者需要更多资源。图是讨论这个条件的示意，不能据图估计本项目的筛选误差。

**workspace-inference**　[峰值学习率试验](../experiments/E001-routing-adaptation/records/PEAK-EVAL.md)恰好为每个网络和日程保留三个候选的完整训练与末步复查。可以在同一份选步数据上模拟第 96 步筛掉两个候选、等到 192 步再筛、分两轮淘汰，并在原定复查数据上按相同末步检查各策略的损失。下面的三个固定候选和固定里程碑只借用分阶段分配资源的思想，不能称为对 Hyperband 的复现。

## 同一图像的多种表述与多次增强

2026-12-28 · partial。所列位置均已核读。

- **primary-paper**　Fan 等，[Improving CLIP Training with Language Rewrites](https://proceedings.neurips.cc/paper_files/paper/2023/file/6fa4d985e7c434002fb6289ab9b2d654-Paper-Conference.pdf#page=5)，NeurIPS 2023 正式会议版。PDF 第 5 页 §3.4 式 (2) 对原文和多条改写做均匀抽样。[第 25 页 Table A8(a)](https://proceedings.neurips.cc/paper_files/paper/2023/file/6fa4d985e7c434002fb6289ab9b2d654-Paper-Conference.pdf#page=25) 在 CC12M 上给出了逐级增加改写数的比较。零样本 ImageNet 的原始 CLIP 为 40.2，采用一条、四条 LLM 改写分别为 44.5 和 48.4，相应的跨集 Average 为 38.8、42.3、46.2。这里比较每图可供抽样的描述集，不能把四条改写记作四张独立图片。
- **primary-paper**　Berman 等，[MultiGrain: a unified image embedding for classes and instances](https://arxiv.org/pdf/1902.05509v2#page=5)，arXiv 1902.05509v2，2019 预印本。PDF 第 5 页 §3.3 把同一图像的多种增强放进同一批次。[第 11 页附录 A 与 Figure A.1](https://arxiv.org/pdf/1902.05509v2#page=11) 用 ResNet-50、交叉熵、批量 512 比较，固定轮数、每轮更新次数和学习率日程。重复增强曲线早期落后，后期超过均匀采样。这个例子说明有必要保留较晚的检查点，不能据此预测本项目切换机位的收益。

**workspace-inference**　[DScale7](../experiments/E001-routing-adaptation/records/AXIS-QUESTIONS.md) 的改写保留题意和选项，半幅题则同时改变任务与候选数。两者均未增加缺陷标注。同样是三次问答，可学习的信息和优化难度可能不同。[DScale4](../experiments/E001-routing-adaptation/records/VIEW-FORK.md) 在原先的更新次序上改变再次出现的输入，未按 MultiGrain 在一个批次内复制工件。接下来同时看相同步数、各自选步和按工件配对的末段变化。

## 梯度方向和类别监督量应在哪一层核对

2026-12-28 · partial。下列工作帮助区分两类诊断。原文均没有在本项目的冻结 7B 宿主上做该对照。

- **primary-paper**　Yu 等，[Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf#page=3)，NeurIPS 2020 正式会议版。PDF 第 3 页 §2.2–2.3 将任务梯度余弦小于零称作冲突，[第 4 页 Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf#page=4) 从模型参数出发获取任务梯度，检查点积，再按随机次序投影冲突分量。这个判断依赖对应参数空间和同一组当前参数。
- **primary-paper**　Tan 等，[Equalization Loss v2: A New Gradient Balance Approach for Long-Tailed Object Detection](https://openaccess.thecvf.com/content/CVPR2021/papers/Tan_Equalization_Loss_v2_A_New_Gradient_Balance_Approach_for_Long-Tailed_CVPR_2021_paper.pdf#page=3)，CVPR 2021 正式会议版。PDF 第 3 页、印刷页 1687 §3.2 从每个类别累积的正负梯度绝对量之比产生不同的正负项系数，式 (5) 定义权重，随后用改过的梯度更新该比值。[第 4–5 页、印刷页 1688–1689 §4.3](https://openaccess.thecvf.com/content/CVPR2021/papers/Tan_Equalization_Loss_v2_A_New_Gradient_Balance_Approach_for_Long-Tailed_CVPR_2021_paper.pdf#page=4) 分开考察类别无关任务及正、负项重加权。检测器中一个类别的正负样本定义与带空项的多选题有区别。

**workspace-inference**　[A10](../experiments/E001-routing-adaptation/records/GRADIENT-RESULTS.md) 在同一道题的候选分数上拆分空项判别与具体分类，按真值是否可见实施预设变换，未根据两个独立任务在共享 Adapter 参数上的内积决定投影。经[冻结输出头](../experiments/E001-routing-adaptation/records/GRADIENT-READOUT.md)后单题范数比已经会变化。若按类别核查累积监督，须将候选字母映回语义，再把不可见、正常件和其他可见类别分别计为反向证据。仅按某个字母的梯度求和会把选项换序混进来。

## 恒定训练波动时，能否直接使用几个已存检查点

2026-12-28 · literature partial。为 [DScale5e](../experiments/E001-routing-adaptation/records/LATE-AVERAGE.md)补充依据。已知换机位分支的选步结果，本轮未读取这些新复查结果。仅核读所列位置。

- **primary-paper**　Izmailov 等，[Averaging Weights Leads to Wider Optima and Better Generalization](https://www.auai.org/uai2018/proceedings/papers/313.pdf#page=4)，UAI 2018 正式版，PDF 第 4 页 §3.2 与[第 5 页 Algorithm 1](https://www.auai.org/uai2018/proceedings/papers/313.pdf#page=5)。SWA 从已有权重出发，对 SGD 后续轨迹中的参数做算术平均。算法的恒定学习率情形按每步更新平均值。含批归一化时另重估统计量。本文实验冻结宿主，仅涉及 AdamW 更新的 Adapter。
- **primary-paper**　Gao 等，[Revisiting Checkpoint Averaging for Neural Machine Translation](https://aclanthology.org/2022.findings-aacl.18.pdf#page=3)，Findings of AACL-IJCNLP 2022 正式版，PDF 第 3 页，印刷页 190，§4、Figures 2–3。作者分别从开发集困惑度最佳点往前取一段与按困惑度排序取若干点。纳入较差的早期点时，前一种策略存在先改善后退化的反例。这项诊断的选择起点与本轮按固定训练终点取样不同。
- **primary-paper**　Sanyal 等，[Early Weight Averaging meets High Learning Rates for LLM Pre-training](https://arxiv.org/pdf/2306.03241v2#page=4)，核读 arXiv 2306.03241v2（2023 预印本），PDF 第 4 页 §2.3、Algorithm 1。作者以近期保存的检查点作等权平均，区分保存间隔、窗口内取样距离和更新平均模型的频率。本文按文字中最近 k 个快照理解。原式若将首末都纳入会多出一项，伪代码若对长度 k 的片段继续抽稀也会减少项数。为消除歧义，DScale5e 明列三个步数和除数。
- **primary-paper**　[Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://proceedings.neurips.cc/paper_files/paper/2024/file/8b970e15a89bf5d12542810df8eae8fc-Paper-Conference.pdf#page=7)，NeurIPS 2024 正式版，PDF 第 7 页 §4.1、Figure 10、Takeaway 5。每 500 步先作窗口内参数平均，再组合多个窗口。其 210M 语言模型的恒定学习率训练中，参数平均有收益，仍与显式末段降率有差距。模型、更新单位、窗口均与本实验不同。
- **primary-paper**　Au 与 Block，[Training for the Model You Return: Improving Optimization for Iterate-Averaged Language Models](https://arxiv.org/pdf/2606.25086v1#page=6)，arXiv 2606.25086v1（2026 预印本），PDF 第 6 页式 (5) 和第 7 页 Algorithm 1。PACE 在 AdamW 后引入朝指数移动平均方向的参数校正。这样下一次计算梯度的参数也发生变化，无法仅靠已存快照重建。保留为后续重新训练时才可检验的假设。

**workspace-inference**　DScale5 末段的三个离散快照 960、1,056、1,152 步以相同权重组合，时间中心为 1,056 步。先按完成 1,152 步的相同成本比较，再看与 1,056 步单点和已冻结独立选择的相对结果。前者可检验使用已有训练记录是否更好，第二项检查与时间中心重合时的读数，但平均模型仍接触了后 96 步样本。若只在正常误报或召回上有利，需检查改变了哪些回答和代价。既不调窗口也不对各分支选择不同平均策略。
