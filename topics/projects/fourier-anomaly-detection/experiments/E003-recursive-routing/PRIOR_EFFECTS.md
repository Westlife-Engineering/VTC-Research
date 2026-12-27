# D128 正常分支频率对比分数

[研究登记](records/D128.md)固定科学问题、比较与判据。[prior_effects.py](prior_effects.py)只做内存统计。外层负责输入验签、历史读数对账、错配、导出及判断。本模块没有读取样本或执行推理的入口。

## 输入与计算

`evaluate(items, *, stop=lambda: None)` 在每个产品前调用一次 `stop()`，允许外层中止。每行含 `id,group_id,dataset,product,role,label,tiny,branch` 和五个同图分数，字段名为 `ag_random_16,r69_mad,uniform,merger-only,P61-160510`。只收 A 和纯正常 calibration，要求原分支 L/H、唯一 ID、组不跨产品或角色。调用者须验证输入全集、对应的 R69 门和五个读出的同图身份。允许单库合成用例，正式输入为两库。

按产品令 `δ = math.log((nl+0.5)/(nh+0.5))`。只计正常校准图，重抽时计图的实际重数。分支为空时仍按平滑式计算并标记。所有查询和校准图共用本次同一个产品偏移，校准不逐图留一。

- `ag_prior,ag_reverse,ag_half` 在 H 分别给原 ag 分数加 δ、减 δ、加 δ/2。L 不动。`uniform_prior` 对原 uniform 做相同的 H 加 δ。
- δ 取一次二进制双精度对数。以输入原分和所得偏移的二进制有理数为准，通过公共二次幂分母转为整数，安全时使用 int64，超界则用 Python 整数，避免把原始不同分舍入为同分。按不同偏移复用校准排序，每次重抽单独取有重数的顺序统计量。
- `ag_hfirst` 按 `(是否 H, 原 ag 分数)` 字典序比较，任何 H 严格高于任何 L。各分支内部的分差次序和平局都保留。
- 每臂每产品用校准的第 `n−floor(n/20)` 小值为阈值，查询严格大于它才报警。固定父阈的反事实只换查询分，校准仍用同次重抽的原基底分。L 查询在这一反事实下必须零翻转。各臂重校准后 L 的变化只能来自阈值。

沿用 [paired.py](paired.py) 的按库、产品、ID 排序，seed 42 分为 A 和校准两个独立随机流，同产品同类构成的实物组为抽样单位。所有臂在每次重复共用权重，每次重算 δ、阈和端点。汇总按图计数，区间取 2,000 次重抽中的有限值的 2.5、97.5 百分位。无分母给空和有效次数。等权差先在同次重抽内把两库各臂的率等权平均，再算候选减对照。删产品仅给单库点估计，其他产品的校准不变。

## 输出

返回可严格 JSON 序列化的五张字典行表。比例用百分数，差用百分点。端点为 `tiny_recall,recall,fpr`，前两项正差有利，误报率负差有利。

| 表 | 字段说明 |
|---|---|
| `quality` | 每库每臂 `normal,positive,tiny,fp,tp,tiny_tp` 和三端点各自的 `_point,_lo,_hi,_valid`。 |
| `products` | 同上分产品，另给 `cal_equal,cal_over`。原臂 `cut,cut_hex` 为原阈。加性臂以 `cut_exact` 的有理数字符串为准，`cut,cut_hex` 只显示其浮点近似。硬分流用 `cut_branch,cut_raw,cut_raw_hex`，无单标量阈。 |
| `pairs` | 每库及 `equal` 每对每端点给 `point,lo,hi,valid`。逐库有 `n,rescued,lost,both_correct,both_wrong,changed_groups`，前三项另给 `_L,_H`。正常撤销误报为救回，新增误报为丢失。等权项没有合并图数。加性臂对各自原基底额外给同构 `fixed_` 字段。其余比较的该字段为空。 |
| `leave_product` | `removed,n,original,point,reversal,to_zero` 表示剔除产品、剩余分母、完整库差、删后差、严格换号、从非零变零。 |
| `fits` | 每产品校准 `n,nh,nl,groups,groups_h,groups_l`，组同时含 L/H 可两边计。另有空支抽数 `empty_h,empty_l`、`delta,delta_hex,delta_lo,delta_hi,delta_valid`。 |

每个新臂对五个原臂，主臂另对其余四个新臂，最后是 R69 对原 ag，共 30 对。以上均为开发集机制诊断，不能据此认定门证据独立、实际预防了缺陷漏检或节省了推理时间。

## 静态测试说明

`"$PY" -B -m unittest test_prior_effects`（unverified）。合成两库多产品与双图组，逐项对照原 `paired.quality` 的原臂率、阈、区间、R69 对 ag 的配对与删产品。另用显式重复观测及 Fraction 排序核验合成阈与报警，检查大整数回退、严格同分、空分支、正常救丢方向、固定父阈和输入拒收。
