# R111　固定布局的正常内容替换归因

Tier 2 静态实现，未运行。[统计模块](swap_effects.py) 只用于离线分析。掩码决定哪些位置受干预，所有替换结果和统计均禁止用于路由、定阈、部署或候选选型。研究对象是固定上下文中的特定内容替换，无法从匹配读出单独识别缺陷的因果效应。

## 输入与核对

`swap_effects.evaluate(items, seed=42, reps=2000)` 接受 A 和独立正常校准的完整列表。每张图一行，含 id、dataset、product、group_id、role、label、tiny、branch。branch 是 R69 的 L 或 H。base 中 R、M、F 分别是 R69、merger-only、Full 的原始分数。各产品各方法仅在原始校准分上取第 `n−n//20` 小，严格大于才报警，平局不拆。该线同时用于原图、命中替换及对照替换，任何替换分均不参与估线。

仅 A 异常图有十项 swap，其余必须给空列表。两个固定供体 0、1 各有 R/M/F 的 all 与 R/M 的 exclusive。后者分别限于 R 独选、M 独选的原格集合。[匹配器](swap_matched.py) 的全命中版本按行替换的 L2 范数差平方和作一一匹配。每项给 arm、scope、donor、status、allowed_n、hit_n、pool_n、treated_sq、control_sq、mismatch_sq、max_gap、treated_score、control_score。

模块核对身份与组隔离、原分和双供体完整性、允许数等于命中数加候选数、两供体几何计数一致、独选命中与未命中数不超过全选对应项，并按以下顺序核状态。

| status | 条件 |
|---|---|
| empty_allowed | 没有允许位置 |
| no_hit | 允许非空但没有命中掩码 |
| insufficient_controls | 有命中且未命中位置少于命中位置 |
| ok | 命中非空且对照足够，两种得分及四项代价均须有限，代价非负 |

未匹配时两个得分均为 None，代价允许缺失，可能已有的 treated_sq 不进入成对扰动量。调用方须核验清单、原布局和命中位置、独选集合、供体身份、最优匹配和前向签名。这些事实无法仅从计数与分数复原。

## 六张输出表

1. **actual** 按库、产品、原方法列 n、normal、positive、tiny、fp、tp、tiny_tp、cal_n、cal_fp、cal_ties 和 cut。product 为 `*` 表示库内求和，无共同切点。
2. **effects** 每库按 arm、scope、donor 和 size 分行。tiny、other 互斥，all 是全部异常。n 为该类全体，ok 为有效匹配，三种失败分列。hit_images 为有命中的图数，allowed_n、hit_n、pool_n 为全部图相应的格数之和。H_n/L_n 与 H_ok/L_ok 描述原分支构成。仅匹配成功的图贡献 ok_hits、treated_sq、control_sq、mismatch_sq、最大 max_gap 和 `rms_gap=sqrt(Σmismatch_sq/ok_hits)`。treated_minus_control_sq 为总扰动能量差，abs_sq_difference 先逐图取绝对值再相加，treated_larger、control_larger 计两侧更大的图数。没有成功匹配时扰动量留空。
3. **intervals** 对每个均值 measure 给 denominator、point、lo、hi、valid、reps。点值不包含在重抽分位数里。产品名和行 ID 按字典序，使用 [paired.py](paired.py) 的组标签组成分层与种子顺序。由 `SeedSequence(seed).spawn(2)` 分配独立的 A 和校准随机流。每个产品每层整组有放回重抽，组内各图同权；单组层原样保留。各方法、两个供体、两个范围和所有比较共享同次索引，校准重新计算当次产品阈值。报有效次数与有效重抽的 2.5%、97.5% 分位数，空分母留空。两个供体是固定重复干预，不能视为独立样本。
4. **leave_one** 每次删整个产品，在其余产品重算上述均值，保留 n、ok 和各对比的 score_reversed、alarm_reversed。仅严格变号记 1；删后完全没有匹配时反转无定义。两种分母为正时相同分子保证符号相同。此项检验跨产品集中程度，不重抽产品。
5. **exclusive** 只看原始 R 与 M 判决分歧。R_only 表示 R 检出、M 漏检，检查 R 独选位置。M_only 对称。n 为这种分歧的全部图数，hit 为有相应独有命中的图数，ok 为有成对替换的图数。control_only 表示原赢家在替换独有命中行后漏检、替换匹配未命中行仍检出，treated_only 对应相反情况，both 和 neither 为两者都检出或都漏检。四项之和等于 ok，且 `control_only ≤ ok ≤ hit ≤ n`。分别以 n 和 ok 为分母，报两种独报及相减 net 的百分点和配对区间。每次重抽从原分和当次阈重建赢家集合，不能锁死原先的分歧样本。
6. **balance** 以原阈点估计分解扰动残差。matched 是每行设计下的全部可配对图，winner 是独选设计下的原方法独报且可配对图。按逐图 treated_sq 与 control_sq 关系分成 treated_larger、equal、control_larger 三层，记录两组平方和、匹配残差平方和、ct 原分均差与报警正反数。每层计数回加须逐一复现对应原表。零样本的均值留空。此表不作独立显著性推断。

## 效应单位与解释

ct 指 control 减 treated，tb 指 treated 减 base，cb 指 control 减 base。三项均只对同一批 ok 图计分子。各自的 rescue、loss 分别计前者独检和后者独检，up、down 计前者原分更高或更低。base_tp、treated_tp、control_tp 为同一批成功匹配图的报警数。例如 ct_score_sum 为逐图差之和，ct_alarm_sum 等于 ct_rescue 减 ct_loss；ct_score_ok、ct_alarm_ok_pp 为在 ok 中的均分差和报警百分点差。后缀 n、n_pp 则用全部同类图作分母，表示可验证的贡献摊到全体。未能匹配的增量只在此口径按零计入，缺失不能解释成实测没有作用。若 n 大于零而 ok 为零，摊全为零且条件量留空。

即使同时出现较高 control_only 和正 ct，替换位置的上下文、位置分布、供体差异、扰动大小和方向仍可能解释结果。应联合报告反向变化、未匹配分母、两供体方向、删类敏感性与扰动残差。严禁由归因统计修改入围标准。

[合成测试](test_swap_effects.py) 覆盖严格阈值、组配对、重抽后独报成员变化、两种分母、空匹配、删类反向和失败注入。未运行命令（unverified）为 `"$PY" -B -m unittest -v test_swap_effects`。
