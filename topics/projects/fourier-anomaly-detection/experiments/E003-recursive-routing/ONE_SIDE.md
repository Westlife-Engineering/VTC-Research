# 单侧干预与共享报警阈值

[one_side.py](one_side.py) 复核固定分派后的单侧干预。[R26](records/R26.md) 改 H 支，参考来自 G18。[R27](records/R27.md) 改 L 支，参考来自 R19。比较只对已列入对应 Sxx 的同向配对进行。每臂在同一产品上合并两个分支的正常校准图定一条报警线。未改分支可以在分数不变时改变报警。

## 入口和验收

先生成 Sxx 配置，再调用 `one_side.config(score, tag, pairs, changed)`。例如 `config("S26", "D26h", pairs, "H")`。每对的顺序为候选、参照，`changed` 取 `H` 或 `L`，指允许改变选格的一侧。函数读取评分配置的预测父级与决策路径，返回供 `study.py` 登记的 CPU 分析字典，不写配置。

- 核验 Sxx、各预测源和本次登记票据，校验 A 与独立正常校准清单散列。每个目标臂须覆盖全部 ID 且无重复。逐图核对角色、图像散列、完整输入签名及固定预算，`branch`、`signals`、`maps_sha` 必须在每对内完全相同。允许物理执行与确定性重放有不同的额外元数据。
- 选序按 16 位无符号整数无损保存，选集以原格号位图表示。未改侧必须同序、同集，沿用父阈时零翻转。凡同集均检查实际位置散列、Yes 和 No 两个首步对数概率、分差、命中数及面积覆盖一致。掩码仅在事后由清单的缺陷格与各格面积复算。
- [impact.thresholds](impact.py) 按产品从每臂 n 个校准分差取第 n−⌊n/20⌋ 小值。严格大于才报警。核对 [paired.py](paired.py) 的产品校准数及阈值，逐产品和逐库重算微小召回、全异常召回、正常误报的固定父阈及重校准点差和重校准救丢。空分母仍须对应缺失点估计。本表只做归因，区间、留组及删产品敏感性沿用 Sxx。

## 输出

运行目录的 `out/branches.csv` 按库、配对、分支、尺度汇总，`out/products.csv` 增加产品。每对均列 L、H 和四种尺度，`normal/tiny/other` 属于 A，`calibration` 为独立正常校准。全异常合并 tiny 和 other。空层 `images=0`，均值留空。`intervened` 标识可变侧，实际变化另看选集和分差。除均值及分组标记外均为计数。

| 字段 | 解释 |
|---|---|
| `ref_alarm`、`fixed_alarm`、`alarm` | 父分过父阈、候选分过父阈、候选分过自身阈 |
| `fixed_rescued/lost`、`rescued/lost` | 固定父阈、分别重校后的两套候选报警，各自对父报警的救回和丢失 |
| `threshold_rescued/lost` | 候选分数固定，由父阈换到候选阈后发生的救回和丢失 |
| `threshold_only_flip`、`threshold_canceled` | 父阈下不翻转、重校后翻转，或父阈下翻转、重校后被抵消 |
| `same_score_flip/rescued/lost` | 两臂分差相等时重校后翻转的总数及两向人数。选集可以不同，另列同选集翻转 |
| `ref_equal/fixed_equal/equal`、`tie_flip` | 三种判定恰好等于各自阈值的图数，以及重校比较翻转且至少一臂分差恰等于自身阈的图数 |
| `order_change/set_change`、`mean_displaced` | 选序、选集变化图数和平均每图移出的行数 |
| `mean_score_delta/mean_abs_delta` | 每图候选减参照的分差变化均值及其绝对值均值 |
| `mask_change`、`mask_added/removed` | 命中的缺陷格集合改变图数、新增与丢失缺陷格总数，等量互换也计入 |
| `hit_count_change/coverage_change` | 命中数改变或面积覆盖改变的图数 |
| `ref_any/any_hit`、`ref_all/all_hit`、`all_gain/loss` | 父与候选至少命中一格、选全的图数，及由未全到全、由全到未全的图数 |

异常图从漏报到报警为救回，正常图从误报到不报警为救回。召回净差按救减丢，误报净差按丢减救。各层合并时按图数加权。校准图的救丢仅描述定阈样本尾部变化，不能当作开发正常误报率。

`out/thresholds.csv` 每个产品和配对一行。记录共同线 `ref_cut`、`cut`、差值 `cut_delta` 以及两支各自严格超过和恰等于阈值的校准人数。设名义尾数 q=⌊n/20⌋，定阈臂严格超过人数 g、同分人数 e 必须满足 g≤q<g+e。`ref_slack` 和 `slack` 为父与候选的 q−g，衡量阈上同分使实际尾数少于名义尾数的数量。候选沿用父阈时不受这个人数限制。阈值列保留可回读精度。

`out/summary.json` 保存父票据、样本及 CSV 散列、校验端点数和各产品校准表。未改侧分差完全不动时，重校翻转仅反映共同线移动。可变侧同分翻转也不能解释为视觉证据恢复。

## 合成检查

[test_one_side.py](test_one_side.py) 覆盖两种干预方向、同分与严格阈值、空端点、选格不变而报警翻转、等量替换缺陷格和来源漂移拒绝。当前仅静态编写，测试尚未运行（unverified）。
