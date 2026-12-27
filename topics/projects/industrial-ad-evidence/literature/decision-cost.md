# 追加计算的预期收益为何会输给首档风险？

2026-12-27（北京时间访问） · Q2 · Tier 1 · [E001](../experiments/E001-budgeted-evidence/TREE.md) · [D43](../experiments/E001-budgeted-evidence/results/reexpand/CALIBRATION.md) · [D50](../experiments/E001-budgeted-evidence/results/learnallocation/REPORT.md)

**判断（workspace-inference）。** 同一件上计算高低档正误差、按代价分派、与同价随机比较，均已有直接先例。E001 有两个容易误读的量。其一，正常件也分档，最终的公共报警门槛会受跨档分数刻度影响。其二，同一件上两个结果的配对方式能改变事后知道答案时的上限，却可能完全不改变给定风险层的最优平均收益。优先固定已训练的分派，分别干预刻度和配对。

## 核到的原文

各行均为 `primary-paper`，阅读状态 `partial`。版本按所链接 PDF，预印本不推定录用。迁移边界为 `workspace-inference`。外部代码、资源均 `unchecked`，执行 `not-run`，最近结果 `n/a`。范围为视觉早停、学习延期、正常参考的排序检验及近期路由诊断，未作穷尽检索或首创性裁决。

| 版本和定位 | 原文问题和证据 | 迁移边界与反例 |
|---|---|---|
| [Jitkrittum 等，When Does Confidence-Based Cascade Deferral Suffice?，NeurIPS 2023，PDF pp.4–7，命题3.1、引理4.1、表1和§4.2](https://proceedings.neurips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf#page=4) · [pp.8–9，§5.2 图2](https://proceedings.neurips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf#page=9) | 以分类错误加调用成本为目标。条件正确率之差超过增量成本时延期。首档正确率与首档相对优势同序时，按首档置信度可得到同一曲线。Diff-01 用均方误差回归同件两档正确指示之差。第二档专长于狗类时，后验分派可优于首档置信度。 | 净收益监督有直接先例。若两档在最难样本上一同失效，首档低置信度会浪费名额。E001 的“微小且首档失败”还含缺陷类别条件，并非论文的纯分类置信度。 |
| [Bolukbasi 等，Adaptive Neural Networks for Efficient Inference，ICML 2017，PDF pp.3–4，§3 式2–4](https://proceedings.mlr.press/v70/bolukbasi17a/bolukbasi17a.pdf#page=3) · [PMLR 70，卷页529–530](https://proceedings.mlr.press/v70/bolukbasi17a.html) | 早停承担相对全网损失增量的**正部**，另计判断开销和网络时间。逐层化为按错派代价加权的二分类。 | 在 0/1 损失下，只惩罚早停导致本来能答对的样本出错。高档反伤低档原有命中时，保留低档并不额外获奖。只数救回会漏掉这种反例。 |
| [Alves 等，Cost-Sensitive Learning to Defer to Multiple Experts with Workload Constraints，TMLR 2024-07，PDF pp.5、7–8，§§3.1–3.4 式9–10](https://research.feedzai.com/oshuzuxa/2024/08/Alves_Cost_Sensitive_Learning_TMLR_2024.pdf#page=7) | 专家预测和分类器同时参与分配。按批次约束每位决策者的件数，每件只选一人，误判代价进入训练样本权重。文中考虑每件只有一个专家预测的训练数据。 | E001 离线可以看到两个档位的结果。两档且每次升档费用相同、门槛冻结、目标逐件可加时，排收益取前 k 已解出这一分配问题。实际批次未知或公共门槛跟着动时，简单套容量求解器不能消去这些条件。 |
| [Bates 等，Testing for Outliers with Conformal p-values，arXiv v3，2022-05-25，PDF pp.2–4，§§1.1–1.2 式1–3](https://arxiv.org/pdf/2104.08279v3#page=3) | 在已固定训练端时，用正常校准分与新样本的秩构造 p 值。经典秩式在新正常和校准集共同随机时有边际保证。条件在某次已经抽到的校准集上，保证可能失效。 | R30 的反复抽取用于诊断小正常池波动。批内定额依赖其他查询，正常池和测试批分别定额也可能破坏交换性。不能把论文保证直接赋给开发结果、已选门或某个具体产品。 |
| [Wang 等，Dynamic LLM Routers are Often Misguided，arXiv v1，2026-10-02，PDF pp.3–4，§3 表1](https://arxiv.org/pdf/2610.02762v1#page=4) | 以两个选定模型在匹配费用下随机混合为基准，表中 14 个商用配置的准确率差点估计均为负，部分区间包含零。并列整体和来源内的难度与选择相关度。 | 随机基准用哪两个端点非常重要。跨来源差异可能掩盖来源内无效。语言生成的费用、答案评分和商业模型组合，不能换算成图像吞吐或误报率。 |
| [Fievet，Why LLM Routing Is Hard，arXiv v1 工作稿，2026-12-16，PDF p.5 式7、pp.8–9 §§5.1–5.3 式11 图7](https://arxiv.org/pdf/2612.26120v1#page=8) | 用错派损失强调优劣差的绝对大小。两个相同模型的有限次重复也能出现逐题选优收益。固定次数、各模型每题至少两次独立重复时，作者以减去采样方差校正差的二阶矩。 | 同一工件跨八套库共享查询和 T16，门槛候选高度重叠，不能按八次独立伯努利试验套公式。即使两档差很稳定，若高档总是同比例好，逐件分派仍无优势。 |

## 本地对照读法

**local-measurement。** [D50a 评分](../experiments/E001-budgeted-evidence/results/runs/20261227T033320Z-gpu39-5dd0c157b7c14e2cb58a030e1df07132.json)和[独立核算](../experiments/E001-budgeted-evidence/results/runs/20261227T033556Z-gpu39-720bf9adc0804ff1a90eabd15a783151.json)中，报警门槛只用正常件。留品分派仍使用其他五品的开发标签训练。第 11 层均值代表路径、169/506 件升档、八库平均下，有符号教师、首档失败风险和固定 196 格的微小报警且覆盖过半分别为 110.89、112.52、112.60 件，误报 15.44、14.84、13.51 件。固定 196 对应接近的平均保留量，未证明时间相等。[D43d](../experiments/E001-budgeted-evidence/results/runs/20261227T031551Z-gpu39-3750464f47dc4d26bf89e594fea4549d.json) 已经比较过门槛对齐和均值对齐，且首档偏离选择胜同额重派、仍败给固定 392 均值第 11 层。这些是已反复查看的开发结果。

## 两个能推翻解释的试验

下列为 `workspace-inference`，只需已有分数和位置记录。两项都不追加训练，不从开发答案挑新工作点。

1. **锁住每件计算量，只改两档之间的刻度。** 每档图分先减本档 16 件正常最高分，再除本档标准差。对所有高档查询和高档门槛候选同时乘同一个正数。单档排序、原零点报警、复核像素应逐件不变。混合后按 30 件正常第二大或最大值判警，唯有异档查询与正常候选的相对次序能改变结果。在同号非零分的比值处分段精算首次反转，平分单列。高低档一起乘同数应完全不变。若实际标尺波动范围内策略排序不变，跨档刻度难以解释差距。若翻转，同样的派发可以有不同的效用排名，还须同时核误报。
2. **锁住各层两档边际，只改同件配对。** 在同品、同测试半组、同首档预测风险层内重排高档结果。给定层内名额，层内均匀派发的期望只取决于两档各自均值，逐件先知的收益和救回数却依赖配对。例子是两件各档都命中一件，若命中同件，升一件仍只能得一件。若命中不同件，先知可得两件，均匀派发仍只有一件。可由同序、逆序配对夹住先知上限，再看冻结分派是否识别层内真实救回。应同时给出只在微小异常间重排的诊断，避免把识别缺陷类别算作识别追加价值。若层内分派在更换支持后仍稳定受益，单靠粗风险同序解释就不够。
