# R137　换锚后，外围行的读出效应如何变化

[统计核](anchor_mix_stats.py)只处理开发 A 上固定的 R69 原布局 R。保持同一张图的 192 个位置和原分派，在 LM 入口交叉组合来自不同塔输出的行。此诊断使用标注和已选布局，无部署、阈值调整或测速用途。

## 九个读出

输入沿用 [D114j](PROPAGATION_STATS.md) 的 `propagation_effects.load(cfg)` 数据，每条 swap 另有 mix。匹配失败时为 None，成功时含四个有限原分 TT、TC、CT、CC 和非负 treated_energy、control_energy。仅对 A 的微小异常图做干预。供体 0、1 分开报告。

T 为标注相交格，C 为匹配的等数普通格，均只取 R 已选中的部分。外围 O 是 R 中剔除 T∪C 的位置。处理塔以 T 位置的输入替换生成，对照塔以 C 位置的输入替换生成。第一字符给锚状态，第二字符给整个 O 的来源。表中每列只改变 O。

| 锚状态 | 原外围 b | 对照外围 c | 处理外围 t |
|---|---|---|---|
| Q，T∪C 都保留原行 | base.R | control 的 R.common | treated 的 R.common |
| T，只把 T 行换成处理塔同行 | treated 的 R.local | TC | TT |
| C，只把 C 行换成对照塔同行 | control 的 R.local | CC | CT |

每行的 b 都使用本锚状态。TT 保留 C 原行，CC 保留 T 原行，不能用 R114 的 both 顶替。零命中图没有可换的锚行，两个锚能量均须为零，三行的每一列分别严格同分。此时外围效应本身仍可非零，锚间差必为零。若 T∪C 恰好耗尽 R 的 192 行，O 为空，每行内的 b、c、t 必须严格相同。图仍计入 hit，因没有删除 LM 行。外层核验实际输入、格号来源、位置、供体、能量及每次真实读出，统计核不能仅凭分差完成来源核验。

## 方向和反例

对每个锚，score 为 c−t，control_shift 为 c−b，treated_shift 为 t−b。跨锚的 T-Q、T-C、C-Q 均对同图同供体的每个量逐项相减，再按图汇总。报警也先逐格严格判定再作差。每个产品逐轮核对两侧变化之差与净差，并检查 T-Q = (T-C) + (C-Q)。

主看 hit 组的 T-Q 和 T-C。方向预言为两项的 score 均正、treated_shift 均负。若净分差增加但处理侧变化未变得更负，须检查对照侧抬分，不能据净分差单独归因。还须查看 T 自身的处理变化，因负的跨锚差也可能只代表处理抬分变小。C-Q 可提示普通行替换是否也有相同响应。若效果只集中在处理能量较大的样本，不能排除替换强度造成的差异。原分和报警结论分别报告。混合读出改变输入一致性，不能据此识别信息传播距离或宣称缺陷消失。

## 配对与输出

`analyze(data, seed=42, reps=2000, stop=...)` 返回三个可写 CSV 的表。沿用 [propagation_stats._index](propagation_stats.py) 的身份、角色、分组及原 swap 检查和 [swap_effects](swap_effects.py) 的两路实物组重抽。每库每产品先使用完整 A 和独立正常校准组，按 [STATS](STATS.md) 的组内标签组成和原 ID 顺序重抽，再取相应微小图子集。包括无命中、无微小图的产品也按原顺序消耗随机流。每轮用未干预的正常 R 分取第 n−⌊n/20⌋ 小值，九格共用同一阈，严格大于才报。配对差先在同一轮构造，区间取有效轮次的 2.5%、97.5% 分位。

三表共有 dataset、donor、arm=R、group、component。n 是本组微小图数，ok=used 为匹配成功图数，insufficient_controls 为差额。无匹配时保留计数，率、均值和区间留空。各指标按 used 计，不把未匹配图补为零。

1. **effects** 按 hit（R 至少一格命中）和 all 报告六个 component。字段沿用 [D133](DELETION_STATS.md) 的 score_sum、score、alarm_net、alarm_pp、两侧 shift、三个水平和相应区间。报警净数按图计，率差为百分点。reps 是计划次数，valid 是重抽后有分母的次数。all 的 Q 应与 D114j 的 R、common 原匹配分母结果逐项对应。
2. **leave_one** 同组别每次剔除一个 omitted 产品，重加其余产品的分子，按剩余图数求点值。score、treated_shift、control_shift 及报警版 alarm、treated_alarm_shift、control_alarm_shift 各给 `_reversed`。仅严格变号记 1，触零记 0，无剩余支持留空。
3. **groups** 除 all、hit、no_hit，还将 hit 按原门分为 hit_L、hit_H。匹配成功的 hit 另按两种锚能量分为 hit_treated_larger（严格大于）与 hit_not_treated_larger（小于或等于）。分组族有重合，不能跨族相加。score_up/down/tied、分位数及绝对贡献集中度沿用 D133。treated_down/up 计处理侧变化为负、正的图。positive_with_decline 和 positive_without_decline 将正净差按处理侧是否严格下降分开。跨锚行的这些字段描述差中差的符号。alarm_up/down 同理，差中差可为 ±2。Q、T、C 的 control_gain/loss 和 treated_gain/loss 是本锚原外围到该侧的实际报警升降，跨锚行四项留空。

[合成测试](test_anchor_mix_stats.py) 独立展开整组抽样、重拟阈值、核对 T-Q 单侧和净差区间，覆盖同分、空抽、零命中、外围为空、对照侧驱动的反例、能量平局、删产品翻转及 D114j 对账。Tier 2 静态交付，`"$PY" -B -m unittest test_anchor_mix_stats` 未执行（unverified）。
