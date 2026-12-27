# 全局审查数据说明

[交互比较](../value-review.html) · [运行命令和审阅记录](../../value/RUNBOOK.md)

[综合判断](../../VALUE.md) · [每轮审查与计算定义](../../value/README.md) · [跨产品正式结果](../transfer/README.md) · [代码](../../value/release.py) · [轻量复算](../../value/recheck.py)

本机实测与其派生统计为 local-measurement。比率、差值均用 0 至 1 刻度，毫秒用 ms，空值表示缺测或不适用。A0、B、C、旧 P2b 与 P3 均有不同角色。除原先已冻结的正式主比较，这些表只用于描述。切勿从跨阶段表挑选赢家再宣布确认。

| 所问问题 | 表与使用限制 |
|---|---|
| 有哪些可比较的方法 | [atlas](atlas.csv.gz) · [逐类](atlas_class.csv.gz) · [计时](atlas_timing.csv.gz) · [对强对照的直接比较](atlas_controls.csv.gz)。先分 cohort、query、normal_refs、reference_arm、arm 和 study。主表不含几何基线，单看[固定位置、随机和真值窗](geometry.csv)。计时另对齐 host、gpu、timing_block。重复块、控制项、变体、相同方法在多研究复用都保留。 |
| 同为两窗，已有融合实际增加多少 | [fusion](fusion.csv) · [对每个亲本的进退](fusion_changes.csv) · [双重差分](fusion_interactions.csv)。均限旧完整开发集。strong_parent 是同档覆盖较高者，区间按原始配对，未作选择校正。增减按半域原计数和分组均值分开。配对时延差是同一测量范围内分位数相减，不能代表逐图加速。 |
| 模型与信号有多少共同或独有 | [模型交叉](model.csv) · [逐类](model_classes.csv.gz) · [模型报警和耗时](vision.csv)。Q 不读正常参考，R 读一张，E001 视觉评分读一张 M 档参考。P3 有宏平均四格，P2b 只给可识别的边际与原始计数。每个档位只比较该档已测方法池。推回集合边际的上下界不是置信区间。 |
| 模型未报警时能否定位 | [missed](missed.csv) · [逐类](missed_classes.csv)。未门控半域覆盖只在有至少 5 个遗漏组的类别描述，另列全部与合格子集的接触图数。接触至少一个像素不能直接算挽回。模型双窗未命中、模型没有报警是两件事。 |
| 不计代价还有多大改进空间 | [乐观界](headroom.csv) · [独有覆盖和局部修复上限](exclusive.csv) · [十组进退](alternatives.csv)。只用 A0 的 M 档。by_product 和 by_image 动用真值，union 可超出两窗，均不可解释为可部署收益。 |
| 在哪些产品或缺陷上共同失败 | [structure](structure.csv)。仅 A0。外接框、多域、面积、贴边都依赖 GT。图内对该层域等权，先产品再宏平均。不同层支持产品可能不同。 |
| 无标签信息能否预判可靠性 | [秩一致率](concordance.csv) · [逐产品](concordance_class.csv.gz) · [训练正常图的产品描述](calibration_products.csv) · [跨产品秩相关](calibration_trends.csv)。秩一致率方向固定为正例更高，0.5 为无排序。relative 对照按左法优于右法的图和右胜左的图。平局不入秩对但保留其分母。任何读数都未形成路由规则。 |
| 如何追溯 | [evidence](evidence.json) 记录上游 Run、输入表与代码摘要。旧执行端的原始数据没有复制到本机。除 A0 指定的开发问题外只使用已发布材料。 |

从 E002 目录执行 `python -B -S value/recheck.py` 可用标准库对账。原始证据和完整启动记录在执行主机的 Run 目录。重算开发诊断需要保留的 A0 原始预测与匿名 RGB。

**同名列的分母不同。** `model.csv` 和 `model_classes.csv.gz` 的 `model_missed_images` 指模型双窗与真值完全无接触的图，`model_tiny_missed` 才是模型没有报警的微小图。`missed.csv` 与 `missed_classes.csv` 以报警为中心，`model_missed_images` 对应前两表的 `model_tiny_missed`。例如 P3 M 的两种遗漏依次为 172、283 张。复核器显式检查跨表映射。

### P2b 的附表

基础研究按同一来源保留五种视图。计时原表把基础与机制对照合在一起，按方法和档位逐一对应。固定 M 参考的 M 档查询就是基础行，不重复列入。

| study | 内容 | 质量行 | 有计时行 |
|---|---|---:|---:|
| P2b | 24 个单图与 8 个单参考方法，四档 | 128 | 128 |
| P2b_controls | 50 个机制和参数变体，四档 | 200 | 92 |
| P2b_ref2、P2b_ref3 | 换成第二或第三张同档正常参考，每次仍只输入一张 | 各 32 | 0 |
| P2b_M | 固定 M 参考、查询为 L、H 或 N | 24 | 0 |

各视图使用同一批开发样本。E001 的交叉表以其实际留档的方法池为准，不能把这些附表项直接加进去。

## 结论复核

| 原解读的风险 | 复核依据和处理 | 状态 |
|---|---|---|
| 跨档叙述省去对手，容易把 H、N 的空间残差比较理解为错位相位比较 | 按 C、main、coverage 分档回读[冻结配对表](../transfer/paired.csv.gz)。[跨产品报告](../../TRANSFER.md)已并列写出相对 Q19 的 +1.04、−0.37 点和相对错位的 +0.96、−2.47 点。未改任何原表 | verified |
| 四参考的 M 档负差可能被解释为稳定劣势 | 对照[历史配对](../binding/contrasts.csv)的 K4findTReadF 减 K4Near。原差 −4.67 点，去 Vial 为 +5.81 点。两者都保留，并核对 H 档唯一通过固定条件的一行 | verified |
| 以其他信号命中模型漏域推断模型表征缺失 | [模型交叉](model.csv)只能比较最终窗口。按类别复核独有下界，另列报警边际和[相同六类的全体微小图与漏报层](../../VALUE.md#model)。表征、选窗和位置偏好仍无法单独识别 | verified |
| 用排序读数推断可靠性或路由收益 | 按[逐产品支持](concordance_class.csv.gz)区分单法成功与两法互胜。保留各方向、门槛和持平图，未训练选择器，也未测量选路后的端到端收益 | verified |

[原件回读](../../value/RUNBOOK.md)通过。全局分析使用 17 份上游登记，额外逐图复核限 A0 M。独立 CPU 运行的归档清单包含 222 个文件，108 次磁盘取样最低可用 151.09 GiB。历史开发、跨产品与全局复算的三个计时范围分别保留。
