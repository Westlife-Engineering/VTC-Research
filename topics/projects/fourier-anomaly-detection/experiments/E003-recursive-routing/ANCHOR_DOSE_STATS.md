# R142　同一布局上的锚扰动剂量对照

[统计核](anchor_dose_stats.py)只问微小异常图上，标注格与匹配普通格的锚变化如何影响外围行的读出效应。固定原 R69 的 192 个位置、排列、分支和供体，仅分析开发 A。使用标注及反事实读出，不能产生部署规则、正常误报估计或时间结论。

## 输入与逐图量

`analyze(data, seed=42, reps=2000, stop=...)` 接收 [D137j](ANCHOR_MIX_STATS.md) 的完整列表与原 mix。每个 swap 增加 dose。匹配失败时 dose 为 None，dose_energy 缺省或为 None。成功时 dose 有 12 个有限分差，键为首字符 T、t、C、c 加次字符 Q、C、T。dose_energy 含四个锚各自相对原行的实际变化平方和，以及共同名义平方和 nominal。五项均有限非负。

第一字符表示锚。T、C 分别沿匹配格的正方向改变标注行、普通行，t、c 在对应位置反向改变。第二字符给同一组外围行的来源。Q 表示本图原外围，C、T 为更改普通格、标注格后的塔所出外围。原锚 Q 直接复用 D137j 的原分、control common 和 treated common，形成五行三列。新 T、C 的剂量由匹配决定，不能沿用 D137j 的原 T、C 分数。零命中须五种能量值均为零。任一实际能量为零的锚须逐列等同原锚。外围为空时该锚内三列同分，仍计入命中分母。

记同图同供体的第 a 行三分为 b、c、t，依次对应外围 Q、C、T。score 为 c−t，control_shift 为 c−b，treated_shift 为 t−b。每个锚始终减自己的原外围读出。对照行按分量作同图相减，先计算 T-Q、T-C、t-c、T-t、C-c，再计算 interaction = (T-C)−(t-c)。每轮同时核对净差等于两侧变化之差、交互等于 (T-t)−(C-c)。报警先对十五格各自用原 R 的同一个产品阈严格判定，再取上述差。阈上才报警，等分留在低侧。

主看 hit 的 T-C、T-Q 与 interaction 的 score 和 treated_shift，并检查 T 自身的 treated_shift。净差正而处理侧差非负，需先看对照侧抬升。若 T 自身未降分，即便相对差为负也不能说 T 下更改标注外围使读出下降。交互用正反之差，未除二。交互为正可能主要来自反向负效应，须核 t-c 与正向绝对量。匹配剂量未消除方向差异、塔与锚的相容性、拼接不自然或读出非线性，不能单凭结果断言缺陷在何处传播。

## 配对与输出

复用 [D137j](anchor_mix_stats.py) 的校验、原锚、对照公式与分母，[D114j](propagation_stats.py) 的身份和排序，[D133](deletion_stats.py) 的估计表列，以及 [swap_effects](swap_effects.py) 的两路实物组重抽。每库各产品在完整 A 与独立正常校准组上依原顺序抽样，包含无合格图的产品。A 按原组的标签组成分层，组内图共同进入或缺席。每抽在该产品未干预 R 校准分上重定第 n−⌊n/20⌋ 小值，跨供体、锚与外围共用。重抽后才限制到分析分母。每库、每供体各算图均值及有效重复的 2.5% 和 97.5% 分位，不合并供体。各表 n 为组内微小图数，ok=used 为有效配对图数，差额 insufficient_controls。无支持时保留计数，均值、率与区间留空。

`TABLES` 按以下顺序给出四个字典列表，包含 dataset、donor、arm=R、group。

1. **effects** 与 D137j 同列，hit 为 R 命中标注至少一格，all 含无命中。五锚和六种差依次为 Q、T、t、C、c、T-Q、T-C、t-c、T-t、C-c、interaction。score_sum 和 alarm_net 为配对净和，score 与两侧 shift 用原分，alarm_pp 与报警 shift 用百分点，列出各水平、区间、计划 reps 和有效 valid。共用的 Q 应逐项复现 D137j。
2. **leave_one** 每次删一个产品 omitted，按剩余配对图数重算各量。净差、两侧变化和对应报警的六个 _reversed 标识只在严格变号时为 1，触零为 0，无分母留空。
3. **groups** 与 D137j 一样列逐图符号、分位数、正负总量、绝对量集中度、处理侧升降及净差正时是否处理侧同降。只有单锚行给相对该锚原外围的实际报警升降。其他行的 alarm_up/down 为逐图对照的正负数，interaction 可取到 ±4，不能当作实际救回和丢失。保留 all、hit、no_hit、hit_L/H，以及按 D137j 原扰动能量分的 hit_treated_larger 和 hit_not_treated_larger。新增按本次实际能量分的 hit_forward_larger 与 hit_forward_other（T>C 或 T≤C），hit_reverse_larger 与 hit_reverse_other（t>c 或 t≤c）。能量分组仅在有效命中图内定义，组族重叠。无命中图各锚间对照恒为零，不能作为成功证据。
4. **energy** 每组按 anchor 列 T、t、C、c。actual_sum 和 nominal_sum 分别为实际、名义平方和总量。relative_bias 为总量差除以名义总量，relative_abs 为逐图绝对偏差之和除以名义总量。mean_relative_bias、mean_abs_relative、max_abs_relative 分别为逐图相对偏差的均值、绝对值均值和最大绝对值，只用名义非零图。以上均为比值，未乘 100，分母为零留空。zero_nominal、actual_zero、zero_nominal_nonzero_actual、above_nominal、below_nominal 保留计数。总量偏差可抵消，需对照逐图绝对偏差。每图平方和也可能掩盖格间不平衡，外层另核逐格匹配、舍入、实际字节与读出来源。统计核不按相对偏差筛图。

[合成测试](test_anchor_dose_stats.py)覆盖 D137j 的 Q 逐字段对账、独立展开整组重抽与重定阈、两向交互、能量偏差、删产品反转、空分母及非法输入。Tier 2 静态交付，`"$PY" -B -m unittest test_anchor_dose_stats` 未执行（unverified）。
