# P21d 计算与证据读取

加载 E006 的 [运行环境](../../runtime.sh) 后进入本目录。CPU 计算沿用 [P21c](../high_side/API.md) 的隔离路径和 [P15e](../rank_match/IMPLEMENTATION.md) 的分档方式。

```bash
source ./runtime.sh
cd "$E6/extension/two_sides"
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
"$PY" -B ../operations/control.py run ts_compute.py test
"$PY" -B ../operations/control.py run ts_compute.py seal
"$PY" -B ../operations/control.py run ts_compute.py check
"$PY" -B ../operations/control.py run ts_compute.py run --workers 6
"$PY" -B ../operations/control.py run ts_compute.py run --workers 6 --verify
```

封存件为 `$R/extension/two_sides/plan.json`，唯一登记指针为 `$R/control/two-sides-test-KSDD2-id`。在 tmux 中执行正式计算与复验。计算保存 54 个门控×静态端点分片和 88 个方向分片。每片的 `accepted.json` 固定轴范围、来源封存和逐文件摘要。顶层签收绑定运行配置、前序签收、原图、分层、实际分配、全部分片及校验数值。中断后用同一命令恢复。复验重算全量数据，按文件核对字节与签收值。`check` 验证封存，已有顶层签收时也验读分片。所有 AP、AUROC 和差值用 0–1 标度，乘 100 转为百分点。

## 方向接口

```python
import ts_compute as ts

e = ts.open_results()
i = ts.I["CT4055"]
row = e.direction(i)
d = e.shuffled(i)
high_ap = e.preference[i, 0, 0, 0]
low_ap = e.preference[i, 1, 0, 0]
```

方向位置从 0 起，`e.arms[i]` 为 P21 方向名，`e.reverse[i]` 为反向位置，缺失为 −1。`e.families` 沿用 P21 的索引，`e.focus` 为预列案例及反向。`e.gate_index[i]` 取 `ts.GATES = (risk, spread)`，`e.low_columns[i]` 和 `e.high_columns[i]` 取 `ts.COLUMNS` 中静态端点。该列表含参与方向的固定端点及 AP192。`e.delta[i]` 为 P21 的正常参考均值差 U−L。

| 读取 | 去掉方向轴后的轴及含义 |
| --- | --- |
| `e.metrics[i]` | 档、模式、端点、指标。档为 high / low，模式为 original / rounded，端点为 L / U，指标为 ap / auroc。 |
| `e.preference[i]` | 档、模式、指标。高档 U−L，低档 L−U。 |
| `e.extrema[i]`、`e.extrema_query[i]` | 档、模式、指标、最小值 / 最大值。逐图删除后偏好最低和最高值及相应原图索引，并列取原图序中的首个。 |
| `e.omission_counts[i]` | 档、模式、指标、删去正常 / 异常、负 / 零 / 正。绝对差 ≤ `ts.TOL = 1e-14` 为零。 |
| `e.full[i]` | 模式、L / U / W / AP192、指标。W 在高档用 U，低档用 L。 |
| `e.p21_points[i]` | L / U / W / AP192、指标。已签收的 KSDD2 原分对照点。 |
| `e.stage[i]` | 列名见 `ts.STAGES`。依次检查高档两模式两指标、低档两模式两指标、高档所有删图、低档所有删图、全库两模式 W 相对 L 及 U 的 AP、全部条件同时满足。 |
| `e.p21_w_vs[i]` | 数据库、L / AP192。P21 已签收的 W 对固定端点胜负。 |
| `e.p22_wins[i]`、`e.p22_joint[i]` | 分库为数据库、24 个压缩对照。联合只留 24 列。数据库按 `ts.DATASETS = (KSDD2, VisA, MVTec)`，压缩对照顺序为 `ts.s.REF`。 |

`e.raw_scores(arm, mode)` 返回原图、L / U / W / AP192。`e.deletions(arm, side)` 返回指定档的原图索引和绝对指标矩阵，轴为模式、L / U、被删原图、指标。按原图索引查 `e.queries[j]`、`e.y[j]` 和 `e.truth[j]`。原图列包含 ID、组 ID、图像摘要、版本及标签。`e.scores` 原分矩阵以 `ts.STATIC` 为列顺序。`rounded` 使用 `np.rint(score * 8) / 8`。

## 分层分配

`ts.LEVELS` 顺序为 1、2、4、8、exact。`e.truth` 中 0、1、2 依次对应正常、微小异常和其余异常。`e.ranks` 为真值类内 AP192 的一基中秩，`e.bands[level, query]` 保存分档，精确档按 FP64 分数相等定义。`e.singleton[j]` 指示原图组是否单例。出现多次的组全固定在原档，每个分区的高档人数保持不变。观测分配在第 0 项。P21d 的 4,095 次随机分配使用 P15e 同一排列算法，按 `[42, gate_index, level_index]` 固定 NumPy PCG64 子序列。两类门控分别排列，某一门控与分层的每次分配在所有端点共用。

| 读取 | 轴及含义 |
| --- | --- |
| `e.gate[g, query]`、`e.masks[g, level, draw, query]` | 原高档与每次置换的高档布尔值，取补集得到同次低档。 |
| `e.cells` | 门控、级别、真值、档号的分区记录。字段沿用 P15e 的 `support`，含原高低档、锁定、可交换人数、期望与实际平均换档行数。 |
| `e.changed[g, level, draw, truth]` | 该次分配中改变档位的行数，高变低和低变高均计。观测分配为零。 |
| `e.endpoint(gate, column)` | 级别、分配、档、模式、指标。门控和端点接受名称或相应零起位置。 |
| `e.shuffled(arm)` | 级别、分配、档、模式、指标。高档 U−L，低档 L−U，从两个共享分配的端点数组即时取差。 |

`e.random_observed[i]`、`e.random_mean[i]`、`e.random_exceed[i]`、`e.random_tied[i]`、`e.random_positive[i]`、`e.random_negative[i]` 都按级别、档、模式、指标。均值与计数仅用 4,095 次随机分配。超过或持平以实际差为参照，各项分别计严格超过与容差内相等，相加得到包含相等的同向尾数。正负计数以零为参照。`e.random_both[i]` 和 `e.random_both_tail[i]` 按级别、模式、指标，分别计两档偏好同时为正及两档同时达到各自实测偏好的次数。`e.random_all[i, level]` 计两档在两模式、两指标中均为正的次数。解释时同时读取可交换覆盖与实际变化。固定分区提供的恒等分配缺乏额外诊断信息。

## 正负对及校验

`e.pair_transitions[i, mode, comparison, region, before, after]` 是全量原图正负对计数。比较依次为 U−L、W−L、W−U。区域依次为高正×高负、低正×低负、高正×低负、低正×高负。转移轴从负例优先、并列到正例优先，依次编码 0、1、2。对某区域按转移差 `after - before` 加权，再除以全库正负对总数的两倍，可得该区域对全库 AUROC 差的贡献。区域内上三角及下三角分别对应改善与恶化的对数。

签收诊断包括与 P21 全库原分、P21c 高档和原分读出、实测分配第 0 项、原分与归并的 sklearn 抽查、反向对、正负对 AUROC 闭合。计划中的方向计数用差额记录。AP192 比较同时保留 KSDD2 签收原分、KSDD2 容差规则和 P22 三库联合三种口径，便于核对计划里 41 条的来源。
