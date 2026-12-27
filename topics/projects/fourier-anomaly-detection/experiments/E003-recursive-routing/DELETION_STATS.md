# D133　删去两组匹配位置后，其余行的对照差还在吗

**用途为开发 A 的离线机制检查。** [R114](records/R114.md) 的 `common` 在语言模型入口保持标注格 T 和匹配非标注格 C 的原行不变。尽管其余行有改动，读出仍能利用 T、C 原行。D133 对同样两次塔输出删去布局中选中的 T∪C 行，检验剩余行的配对差。保留 R114 的原检验、判据和全部证据。此处不重选样本、供体、动作或门槛。

## 输入和可比范围

[deletion_stats.analyze(data, seed=42, reps=2000)](deletion_stats.py) 接受 [D114j](PROPAGATION_STATS.md) 同一份内存数据，复用 `propagation_stats._index` 核对原身份、角色、分组、匹配和各原读出。每条微小异常图交换记录另有 `drop`。

- 匹配失败给 `None`。匹配成功按 R、M、F 各给 `k, base, control, treated`。三者依次是原图、改 C、改 T 后的首位 Yes 减 No 分差，均用同一批剩余位置。每次都从对应塔输出删行。
- R、M 原长 192，F 原长 576。T 与 C 互斥且布局内等数。剩余长度 `k = 原长 − 2 × hits[arm]`。正长度时三个读出均须为有限浮点数。长度零时三个值均为 `None`，不能补成零。命中数为零时没有选中行要删除，三值必须逐一等于原分和两侧 common 分。
- 供体改变可使 C 的位置改变，故分别使用本供体、布局和图像的删行基准。核验器仍须逐图确认 T、C 的实际位置、两侧和基准的选集、内容、顺序、位置编码与真实读出。仅凭分数与命中数无法完成这些核验。

每库、供体、布局单列。n 为全部 A 微小图，ok 为匹配成功图，insufficient_controls 为 n−ok，empty 是成功但 k=0 的图数。**唯一效应分母 used = ok−empty**。三个对照共享该分母。k_min、k_mean、k_max 只统计 used 中的图。分母为空时和为零，均值、比例与区间留空，不解释为实测零效应。若 empty=0，common 行的分子、条件均值、区间及单侧变化应与 D114j 同名项相等。若有空布局，原 D114j 的 common 仍含这些图，须标明支持范围变化。

## 差值、区间和输出

记每种读出的基准、对照、处理分为 b、c、t。common 使用未删行的原 b，drop 使用删行后的原 b。两项各算 Δ=c−t、对照变化 c−b、处理变化 t−b。**interaction 是逐图 drop 减 common**，对三个水平和两项单侧变化也取同向差。削弱正差表现为负交互。若仅对照侧上升，不解读为处理侧证据下降。

报警严格取分数大于该产品原布局正常校准第 n_cal−⌊n_cal/20⌋ 小值，同一阈值作用于所有读出。无删行正常校准，故变化仅表示越过原线。每图交互的报警差范围为 −2 至 2。所有报警率和率差以百分点计，报警净数保留计数。

按 [swap_effects.py](swap_effects.py) 与 [D114j](propagation_stats.py) 的排序和权重生成方式，从 SeedSequence(42) 派生 A 和正常校准两个独立随机流。每产品纳入完整角色清单，按实物组标签组成分层重抽，含无微小图产品。每次先重定原阈，再用同一组权重取图像配对差，除以该轮实际 used。区间为有支持各轮的 2.5%、97.5% 分位。分支、供体和布局均不额外抽样。

返回三个可写 CSV 的列表，以 dataset、donor、arm、component 为键。component 依次为 common、drop、interaction。

1. **effects** 给 score_sum、alarm_net，原分均差 score 和报警差 alarm_pp。区间依次为 score_lo/hi、alarm_lo/hi，valid 是 reps 中有支持次数。base、control、treated 各有 `_score` 与 `_alarm_pp` 水平，后两者另有 `_shift` 和 `_alarm_shift_pp`。这些字段的区间在完整字段名后加 `_lo`、`_hi`。交互区间按每轮算，不能由两个区间端点相减。
2. **leave_one** 每次删去 omitted 产品，累加其余产品的分子再按图计权。score_reversed 与 alarm_reversed 检查对照减处理。treated_shift_reversed 单独检查处理减本基准，control_shift_reversed 检查对照减本基准。报警版对应 treated_alarm_shift_reversed 与 control_alarm_shift_reversed。对 interaction 检查相应的差中差。各字段仅在删前与删后严格变号时为 1，任一端为零记 0，删后无支持留空。给点值。
3. **groups** 给 all、no_hit 与 hit，以及 treated_larger 与 not_treated_larger 的点值。按当前布局命中数划分前一对，按处理输入扰动平方和严格大于对照划分后一对，平局归后者。能量组只含匹配成功图。两套划分各自回到同一 used，不跨套相加。score_up/down/tied、score_p05/p50/p95、score_positive_sum、score_negative_sum、score_abs_sum 与 largest_abs_share 描述逐图差值的方向、分位和集中程度。负和保留符号，最大绝对值占绝对和的比例在绝对和为零时留空。alarm_up/down 计差值为正、负的图数，交互可有双倍变化，其差不一定等于 alarm_net。

对 common 和 drop，groups 另给 control_gain、control_loss、treated_gain、treated_loss，分别统计从本设计基准未报变报警、报警变未报的图数。用每侧 `100 × (gain − loss) / used` 核对对应的报警变化。即使净变化为零，也可能两向都有转移。interaction 是两项变化之差，四个转移字段均留空。

## 解释限制与复核

在 hit 组仍有正差，支持删去两组直接行后剩余表示仍能影响本次配对读出。**no_hit 组实际没有删行**，其删行交互必为零，只作恒等检查。该组即使出现正差也不能作为删除成功的证据，含该组的总体差需对照 hit 单列查看。若差异集中于处理能量较大组，扰动强度仍是竞争解释。删行还改变序列长度、可注意的上下文及普通行，衰减本身不足以证明某行是必要条件。不能由此推断物理消缺、传播距离、部署检出率或时延。

[合成测试](test_deletion_stats.py) 复用 D114j 的合成输入，另按 [paired.weights](paired.py) 显式展开组与校准分，核对严格同分、三项分母、区间、空抽、两侧删产品变号、双向转移与净值、交互留空、能量平局、无命中恒等和非法证据。Tier 2 静态交付，`"$PY" -B -m unittest test_deletion_stats` 未执行（unverified）。
