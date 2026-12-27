# C11 · 同分支校准报警数相同时，换格还改变哪些报警

[数值实现](tail_match.py) · [合成核验](test_tail_match.py) · [C08 的交叉对照](GATE_CROSS.md) · [配对口径](STATS.md)

## 要排查的解释

以下为 workspace-inference。使用 P61 首门和两个固定动作在同一图上的实际读出。若替代动作在校准支上保留相同报警数后，开发 A 的救回与丢失都接近真实分派，分支尾部刻度可能已能解释这些转移。若两种同分边界下仍有稳定差异，要进一步追查支内排序和条件分布变化。替代阈值用来诊断报警，不能据此修改主研究的第 95 百分位规则、决定部署、声称视觉因果效果或实测节时。

| 恒参照 rr | 保持原门动作与原门阈值的分支 | 替换分支及其反事实分数 |
|---|---|---|
| 恒低 X_RO_2_FO | L | H 的真实 UP_BASE 换为同图 LOW_FIXED |
| 恒高 X_OO_8_FO | H | L 的真实 LOW_FIXED 换为同图 UP_BASE |

原门是 b6_p_bin。始终用该图已经核实的 L/H 分派。替代后两支都取恒参照的同图读出，只有替换支的报警线按下述规则重定。真实分派 gg 与恒参照 rr 各用自己的完整产品正常校准样本求阈值。所有报警严格使用分差大于阈值。标签仅用于事后的 A 分层计数与组重抽。

## 同尾数规则

逐产品从独立正常校准图重新求原门阈值 T，即全产品门分数第 ⌈0.95N⌉ 小值。仅在替换支内，记校准图数 n 和真实门分数严格超过 T 的图数 m。相同图的恒参照分数从小到大排列为 y。每个可达报警数 k 的阈值固定取第 n−k 小的实测 y，以一为起始下标。多个实数阈值给出同一 k 时始终用该顺序统计量，不对 A 调整。

- n 为正且 m=0 时取该支最大值，A 仍可能有分数超过它。m=n 时取负无穷，在 JSON 中写字符串 `"-inf"`，该支所有有限分数都报警。
- 同分或整组重复可能让 m 不可达。lo 取不超过 m 的最大可达报警数，hi 取不小于 m 的最小可达报警数。两者为闭区间端点，数值阈值满足 cut_lo ≥ cut_hi。若可精确匹配，两端一致。不随机切开同分组，不插值。某次重抽中权重为零的分数不得提供阈值。
- n=0 时两端均回退 T，另列缺支数及受影响的 A 图数。bound_lo 只对缺支的替换图一律不报，其他沿用 tail_lo；bound_hi 对缺支的替换图一律报警，其他沿用 tail_hi。两者给出包含缺支不确定性的敏感性范围。它们不等同于抽样置信区间。
- 估计针对同一分支的**校准报警数**。不保证 A 的误报相同，也不保证同一分支中触发报警的校准图身份相同。先看两端点各自能否复现同一批救丢，再看净差。若只在同分或缺支的一个边界上成立，保留未辨明结论。

## 重抽与核验

复用 [paired.weights](paired.py) 的 seed 42 双随机流，按库、产品和 ID 的既定顺序，A 与校准独立按原组和组内标签构成整组重抽 2,000 次。原组内每图共享重复权重，不另按 H/L 拆组或固定分支比例。每次重抽重算真实及恒参照阈值、支内 n、m、可达数和替代阈值，各方案共用同一组抽样索引。各库先汇总分子与分母，再算差。报告点值、2.5% 和 97.5% 分位及有效重复数。无分母时比例留空。重抽区间仅用于已见开发集上的机制诊断。

[gate_cross.load](gate_cross.py) 和 [match_gate.Value](match_gate.py) 检查 R01、G06 逐图来源、角色、图像与提示哈希、192 格预算、排序、位置、读出和实际门动作。数据只取 A 及其独立正常校准。先自行算完所有端点，再验 C08 已登记的 out/summary.json。按两库、两方向、三端点核对原四格报警数、率及区间、交叉效应、救丢与组数。另以 S06 的 pairs.csv 独立核对真实差、固定父阈差及同图转移。任一不一致即失败。未读取 C08 逐图案例作为输入。

## 登记和产物

[study.py](study.py) 传入已登记的 study.json 路径。下列为配置字段契约，name 和 decision 沿用调度者登记。C08 只提供校验摘要。

```json
{
  "kind": "analysis",
  "program": "tail_match.py",
  "parents": ["R01", "G06", "C08"],
  "pred": ["R01", "G06"],
  "samples": ["A", "calibration"],
  "seed": 42,
  "comparisons": [{"gate":"b6_p_bin","low":"X_RO_2_FO","high":"X_OO_8_FO","ref":"X_RO_2_FO","branch_high":["H"]}],
  "code": ["gate_cross.py","match_gate.py","paired.py","test_tail_match.py","TAIL_MATCH.md","results/S06/pairs.csv"],
  "outputs": ["summary.json","details.json","cases.jsonl","audit.json"],
  "reserve_bytes": 100000000
}
```

- `out/summary.json` 的 rows 按库、恒参照、端点列分母、警报数和区间。前四格 rr、gr、rg、gg 与 C08 一致，先写动作再写阈值。后四格为 tail_lo、tail_hi、bound_lo、bound_hi。deltas 一律前者减后者，单位为百分点。误报下降为好。effects 保留原 C08 交叉口径。
- transitions 中 rr_to_gg、rr_to_tail_lo、rr_to_tail_hi 以恒参照为起点，tail_lo_to_gg、tail_hi_to_gg 以替代方案为起点。微小与全异常以新增报警为救回，正常以撤销误报为救回。overlap 分别在救回和丢失内按同图交集、真实独有和替代独有计数。各类 `*_draws` 及 overlap 的区间单位是图数。support 列替换支、缺支和同分跨界所涉及的开发图数。
- `out/details.json` 附产品级同口径结果。thresholds 给出每产品每方向的校准分母、组数、原门和参照阈值、支内人数及两端阈值点值。missing_draws、tie_gap_draws、full_tail_draws 只数重抽，原样点值单列。
- `out/cases.jsonl` 每张 A 图每方向一行，bitmap 按 summary 同序八位。替代分数为 ref_score，仅 replaced 图采用 cut_lo 或 cut_hi，其他保持 gate_score 与 gate_cut。保留组、输入和对应原预测行哈希，便于追查同图变化。逐图明细仅留执行端。
- `out/audit.json` 列来源、预测文件哈希、核验端点数、代码与样本哈希、父回执和结果摘要哈希。

## 合成测试

2026-12-26，gpu41 CPU，local-measurement。实验目录执行以下命令，7 项通过。检查含逐个展开 2,000 次重抽对照、同分与零权重的可达计数枚举、缺支回退和极端边界、模拟完整登记及 C08/S06 各 12 个模拟端点。没有读取真实样本、预测、缓存或执行正式评分。

```bash
source env.sh
taskset -c 56-59 "$PY" -B - <<'PY'
from control import lock
with lock("timing", shared=True):
    import unittest
    unittest.main(module="test_tail_match", verbosity=2)
PY
```

另在同一锁与 CPU 约束下用 test_tail_match.sample(n=90,nc=365,products=27) 生成 12,285 条记录，调用 analyze 的单次时间约 2.51 秒，进程峰值约 93,704 KiB。此合成检查未计入正式来源验签、逐行 JSON 读取、登记或报告落盘成本。测试输出仅在终端。
