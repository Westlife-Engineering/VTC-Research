# P8 评估发布表

发布入口 [publish_scales.py](publish_scales.py) 读取 [P8](PLAN.md) 已签收的封存协议、分库校准和测试回放、配对重抽批次、统计报告。它核对文件 SHA-256、CSV 行数与完整键集，并核对静态端点、点估计和区间的对应关系。切换沿用一次语言读出和已封存阈值，区间沿用评估签收值。发布只做投影、连接和计数。

从 E006 工作树执行。可重复使用 `--dataset` 选择多个库。省略它会发布三库和跨库汇总。`--verify` 在内存重建并逐字节核对现有 CSV。每个 CSV 限 5 MB，已有同名文件须与重建结果一致。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
"$PY" -B "$E6/extension/scales/publish_scales.py" --dataset VisA
"$PY" -B "$E6/extension/scales/publish_scales.py"
"$PY" -B "$E6/extension/scales/publish_scales.py" --verify
```

## 结果目录和连接键

所有路径位于 `results/evaluation/`。分库表位于 `VisA/`、`MVTec/`、`KSDD2/`。

| 表 | 键与内容 |
| --- | --- |
| `axis_inventory.csv` | `axis,index`。195 条轴的 578 项有序测量，18 条主轴的 128 项用 `primary=1` 标记。保留共享配置和 D3 的 `set_alias`。 |
| `switch_inventory.csv` | `arm`。2,356 条有向规则，各门 1,178 条。每条的低、高设置按门状态解释。34 条同用 P4 风险门和有序端点的规则带有 `p4_arm`、`p4_group`，可跨研究连接且共享回放证据。 |
| `quality.csv` | `arm`。219 个静态设置或外部参照加 2,356 个切换的六项指标、报警转移、阈值 ±10⁻⁶ 诊断和适用的整产品省略诊断。 |
| `conditions.csv` | `phase,category`。校准和测试产品的已封存门分布、spread 阈值、两门交集及边际计数。 |
| `axis_ranges.csv` | `axis,metric`。实测最佳值、最劣配置、极差、轴内同时半宽及其范围下界。`close_005`、`close_01`、`close_02` 为宏 AUROC、AP 的 0.5、1、2 个百分点近峰档数，`*_levels` 用竖线列档值。`low_end_005`、`high_end_005` 标记表序两端。 |
| `axis_levels.csv` | `axis,index,metric`。每档实测分数、距峰差、该差的轴内同时界和重抽中含并列的最佳频率。宏 AUROC、AP 另有逐产品最佳与近峰计数。 |
| `axis_products.csv` | `axis,metric,category`。宏 AUROC、AP 的单产品峰值、全库统一档得分、留一产品选档和被留产品得分。KSDD2 留一字段为空。完整产品 × 配置记录见签收的 `by_product`。 |
| `switches.csv` | `arm`。每条风险门或 spread 门规则的测试点估计、分支样本数、相对该指标较好端点的差，以及同时严胜两端或严胜 AP192 的标记。 |
| `endpoint_comparisons.csv` | `arm,side`。每库 4,712 个规则 × 静态端点对照。六指标各有配对差、族内同时界与符号。微小、正常、全阳三类各有报警增、减、净转移计数。 |
| `reference_comparisons.csv` | `arm,group`。每条规则分别对照 AP192、ST、AN、AnomalyDINO672，给六指标配对差与同时界符号。完整数值区间见签收的 `intervals`。 |
| `switch_families.csv` | `group,metric`。六个参照族各含 2,356 个差，列同时半宽、有效重抽数、点估计符号计数及排除或包含零的同时界计数。 |
| `switch_summary.csv` | `axis,gate`。全体、各门及主轴 × 门的严格改善、P4 重叠及各指标超过两端的规则计数。 |
| `source_tables.csv` | `table`。完整签收文件的相对工作树路径、连接键、行数、字节数、SHA-256 及签收路径和 SHA-256。含 `by_product`、`thresholds` 和 84,816 条 `intervals`，其中 `intervals` 的键为 `group,arm,metric`，`reference` 是该行的实际对照。 |
| `run_receipts.csv` | `role`。P8 协议戳及协议、条件、开发回放、校准回放、原阈值、测试回放、配对重抽和统计报告的签收路径与 SHA-256。 |

`cross_axes.csv` 按 `axis,metric` 并排三库峰值、近峰集合、极差与留一代价。`cross_switches.csv` 按同一规则 ID 对齐三库各指标较好端点差及严格改善标记。`cross_summary.csv` 按主轴与门统计严格改善发生在 0–3 个库的规则数。`cross_families.csv` 按 `dataset,group,metric` 拼接分库区间族诊断。

## 单位和比较口径

- `micro_tp`、`fp`、`tp` 是微小检出、误报和全阳检出计数。`auroc`、`ap` 是产品宏均值。`micro_at_05` 是同 5% FPR 插值的微小召回，小数单位。`micro_tp_at_05` 为相应插值的计数单位。
- 规则差统一是切换减参照，`fp` 的改善方向为负。`joint_sign` 依次用 −1、0、1 表示同时区间位于零下、含零、位于零上。转移正数表示新增报警，包括正常图新增误报。
- `strict_both` 要求同一规则相对两个静态端点均多检出微小、误报不增、宏 AUROC 不降。`strict_AP192` 对 AP192 应用同一判据。每个指标的 `vs_better_endpoint` 可能对应不同端点。
- `oracle_gap` 是事后逐产品取峰的均值减去单一最佳档，`heldout_gap` 是单一最佳档减去留一选档的回顾性均值。数值轴两端标志按实测支撑解释，类别轴两端是封存表序。
- 同时区间范围限于同库、同指标的一条轴或一个参照族。P8 延用重复使用的测试样本，门规则和留一结果用于回顾性探索。
