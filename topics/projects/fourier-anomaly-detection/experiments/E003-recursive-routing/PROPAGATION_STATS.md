# D114j 固定布局下的替换效应

按 [R114](records/R114.md) 做离线归因。掩码只定义事后干预位置。禁止用此结果选门、选布局、选供体、改阈或主张加速。**主检验为 R 的 far 单独效应**。两个库和两位供体分开看，四个原分差都应为正，报警差都应非负。原分区间触零或删产品反向提示不稳。报警差为零或区间含零不能证明检出收益。

## 接口与分母

[统计核](propagation_stats.py) 的 `analyze(data, seed=42, reps=2000)` 接收内存列表，一图一条。返回 `TABLES` 所列四个同名列表，行均可转为 JSON。模块不接触运行盘、预测文件或模型。

- 全量调用方提供 12,221 图，用 id、dataset、product、group_id、role、label、tiny、branch 标识身份、原 R69 分支及分层。原始 Yes 减 No 分差在 base 中以 R、M、F 表示 R69、merger-only、Full。校准只接受独立正常图。
- 只有开发 A 的微小异常图有两条 swaps，分别对应固定供体 0 和 1。其他图给空列表。每条含 donor、status、hits、treated_sq、control_sq、mismatch_sq、max_gap、treated_scores、control_scores。hits 是各原布局的标注相交格数，F 给全部相交格数。
- status 为 ok 时，两个分数字典各含 R、M、F，每种布局内有 local、far、both、common 四个原分。status 为 insufficient_controls 时保留 treated_sq，另外三项代价为 None，两个分数字典均为空。分层内候选的数量只由原布局和掩码决定，两个供体的资格与几何必须相同。
- 对每个有效供体，布局若没有命中，处理与对照均须逐项满足 local 与原分完全相等、both 与 far、common 完全相等。若标注和对照位置的并集恰覆盖全部活跃行，common 必须与原分一致。直接比较浮点值，不设容差。只给边际命中数无法重建四个交叉层。上层仍需核实原始身份、格号、最优匹配、实际替换行数、各阶段输入及前向证据。

## 共同保留两组位置的补充检查

记标注格为 T、逐格匹配的非标注格为 C，两个集合互斥。每套布局选择 S 中的行。原 far 在处理侧恢复 T 的原行，在对照侧恢复 C 的原行。它让两侧更新相同数量的行，但对照侧仍可能更新 T 的表示。只凭 far 差异无法断定两个读出都保持了相同命中行。

新增 `common` 使用相同两次干预塔的结果，处理和对照各自只更新 S 中位于 T∪C 以外的行。两侧 T∪C 都保留原行。固定同一供体、原分派、布局、匹配和产品阈值，此项检查原配对差在共同更新范围下是否仍存在。补充量不替换 far 主检验，也不进入原三项的交互或分摊。

## 判分与重抽

复用 [swap_effects.py](swap_effects.py) 的组权重、分位数和区间，遵循 [STATS.md](STATS.md)。各库、产品、角色按原完整清单分层，按 ID 排序，以组为单位，从同一组标签组成的层内有放回配对重抽。A 和校准各使用 SeedSequence(42) 派生的独立随机流。包括无微小图的产品在内，先从完整数据取 2,000 次权重，再限于微小图。三布局、两供体及所有分解共享每轮索引。只保留当前产品的重抽矩阵、库内累积向量与删产品所需点值。

每轮按产品、原布局取未干预正常校准分第 n − ⌊n/20⌋ 小值，n 为该轮实际图数。严格大于才报。一个阈值同时用于该布局原图、处理、对照与两位供体。处理和对照均不参与拟合。原报警独报子组只作点值描述。

每次更新取对照减处理。正值仅说明对照读出高于处理，可能源于处理降分、对照升分或两者共同作用。使用原分差与报警指示差两种口径。记 local、far、both 的配对差分别为 L、D、B。未更新时的配对差为零。局部分摊为 (L+B−D)/2，其余行分摊为 (D+B−L)/2，交互为 B−L−D。每轮先配对再分解，核两分摊之和重建 B。报警分摊可为半张，交互也可超出单个召回差的范围。

common 的两个单侧变化均以匹配成功图各自的原图为基准。每轮核验 `(对照−原图)−(处理−原图) = 对照−处理`，分别用原分和同一原阈下的报警位。若正差主要来自对照抬高原分，需单列此现象，不能写作处理降低了原分。单侧区间端点不可直接相减。

## 输出与核对

1. **actual** 按 dataset、product、arm 给 cut、cal_n、cal_fp、cal_ties、n、normal、positive、tiny、fp、tp、tiny_tp。product 为 `*` 的库内合计不设共同阈。全量由上层对 [carrier_source.thresholds](carrier_source.py) 核 81 个原切点及 18 个终点分子。R 对 S66 的 r66_typical_uen_mad，M、F 对 S01 的 merger-only、Full。
2. **effects** 按 dataset、donor、arm 和 component 列原始三项、local_share、far_share、interaction 和 common。n 为全部微小图，ok 为匹配成功图，差额为 insufficient_controls。score_sum 与 alarm_net 是 ok 图的分差和及报警净差。score 与 alarm_pp 分别为按匹配图计的均分差及报警百分点差。score_lo、score_hi、alarm_lo、alarm_hi 为有效重抽的 2.5% 与 97.5% 分位，valid 给次数，reps 为计划次数。score_n、alarm_n_pp、score_n_lo、score_n_hi、alarm_n_lo、alarm_n_hi 和 valid_n 改用 n 为分母，只有这组将未匹配贡献按零摊入。空分母均值和区间留空。不能把缺匹配解释为实测没有作用。common 行另给 control_shift、treated_shift、control_alarm_shift_pp、treated_alarm_shift_pp 及对应字段名加 _lo、_hi 的区间，均以 ok 为分母，共用 valid。
3. **leave_one** 列 omitted 产品和其余图的 n、ok、score、alarm_pp。score_reversed 和 alarm_reversed 仅在严格变号时为 1，删后无匹配则留空。每次直接对其余产品的分子求和，保持按图计权。common 行亦给上述四个单侧点值。
4. **groups** 列 local、far、both、common 的点值。group 为 all，或按命中程度 no_hit、partial_hit、full_hit，按原报警 R_only、M_only、both_alarm、neither_alarm，按原 R69 分支 L、H，按输入扰动平方和方向 treated_larger、control_larger、equal。能量三组只纳入 ok 图。各分组族分别回加核对。n、base_tp_all 含组内未匹配图。其余结果只在 ok 上计算。hit_n 和 target_n 分别为该布局命中及全图标注格数总和，no_hit_checked 记录无命中恒等检查图数。treated_sq、control_sq、mismatch_sq 是总和，max_gap 为单次最大差，rms_gap 为总匹配平方差除以 target_n 后开方。base_tp、control_tp、treated_tp 给三种读出的报警数。control_gain、control_loss、treated_gain、treated_loss 各相对原图，control_shift、treated_shift 为相对原图的平均分移，control_alarm_shift_pp、treated_alarm_shift_pp 为相对原图的报警率百分点变化。control_only 与 treated_only 为对照和处理的独报数，二者之差为 alarm_net。score_up、score_down 计对照分更高或更低的图数。相同样本下的代价、基准报警和检查数跨更新方式重复列出，不可重复累加。

**全量复核例。** 按 [R114 的 D110i 记录](records/R114.md)，VisA 和 MVTec 的微小图分母分别为 506 和 60。对每个供体、布局和四种更新方式，groups 中 R_only 的 n 分别应为 42 和 7，不因匹配失败而减。[汇总入口](propagation_effects.py)对两种独报方向的 96 个唯一组合逐一核验。供体间不合并样本。此前 R111 的可匹配数采用另一套控制池，不能代入本次 ok。

far 和 common 均可更新相邻格，common 两侧仍可读取原命中行。扰动可能改变边缘、光照及上下文。两种顺序的平均分摊不能解释为独立因果份额。若效果仅在处理能量较大组出现，仍有扰动强度混杂。

[合成测试](test_propagation_stats.py) 独立展开 [paired.weights](paired.py) 的正式组抽样，直接排序重复校准分并逐图分解，另核严格同分、方向、分母、空匹配、删产品变号与异常输入。新增 common 的原分及报警双侧区间、无命中、共同更新范围为空和原分摊独立检查。Tier 2 静态交付，`"$PY" -B -m unittest test_propagation_stats` 未执行（unverified）。
