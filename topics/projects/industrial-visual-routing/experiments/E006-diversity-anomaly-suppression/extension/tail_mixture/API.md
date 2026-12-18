# P39 全量汇总与只读接口

从 E006 工作树运行。正式导出读取 P39 扫描、三库索引、逐产品读数复核、配对重抽和联合比较签收。输出位于 `$R/extension/tail_mixture/summary`。每次导出先在 `$R/tmp` 生成一套文件，通过全量核验后一次发布。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/tail_mixture"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -B -u test_tm_results.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -B -u test_tm_results.py --prior
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -B -u ../operations/control.py run tm_results.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -B -u ../operations/control.py run tm_results.py --verify
```

仅复核原生计数和顶点扫描时使用 `--scan-only --output "$R/tmp/<独立目录>"`。该模式需要 P39 和 P37 扫描，以及 P34 的 CP31 实数变点回执。复验追加 `--verify`，以重算的清单和实际文件校验目标目录。三库配对位掩码从正式回执逐块读取和计数，磁盘额外空间主要用于 NPY 数组。源回执、输出文件的 SHA-256 和扫描计算量记录于 `accepted.json`。

## 数组

`read(fields=None, output=DEST)` 返回签收清单和只读 NPY 数组。使用 `fields` 指定数组可只验证相关文件的哈希。空元组只读清单。分区 CSV 可通过 `read_table(name, output=DEST)` 核对哈希后取得路径。

| 数组 | 内容 |
| --- | --- |
| `native` | 风险、CP31 标记、动作、原生条件四维计数。每个原生条件从接受回执的压缩决策游程独立重计。 |
| `loc`、`offsets` | `spare_iso_omit` 的全部位置，按风险、CP31、动作、风险状态排序。五列依次为 `risk_index * 15 + cp_index`、动作、风险状态、`drop_fp`、`drop_both`。每个风险的起止偏移取 `offsets[r:r+2]`，空风险起止偏移相同。 |
| `risk_cuts`、`risk_cut_offsets` | 拼接的 FP64 风险门真实变点及各风险起止偏移。每条轴以正无穷结束，状态 (s) 对应 `(axis[s - 1], axis[s]]`，首个状态从负无穷起。 |
| `cp_levels`、`cp_states`、`cp_bounds` | 所扫 CP31 标签、在 P34 联合真实变点的状态号、开下端与闭上端。诱导同一状态的标签各自保留。 |
| `segments_<scope>`、`segment_offsets` | 指定判据下每个风险 × CP31 标签 × 动作的最大连续风险阈值段。每行是原生位置左闭右开区间 `[first, stop)`。用回执中的 `segment_scopes` 获得 `segment_offsets` 的列序。 |
| `slots` | 每个完整位置对应的 VisA、MVTec、KSDD2 原索引同分组号。 |
| `score`、`owner` | 三库分数组的编号和首次出现位置。按逐库同分组号三元组的字典序编号。只有三库内各产品在校准和测试上的 FP64 分数逐位相同才合并。 |
| `counts_<dataset>`、`against_<dataset>` | 每库同分组的八个联合字段与 24 个逐对照计数，分别用 `settings.paired_fields` 和 `settings.references` 解读。逐库保存可避免按三库同分组复制读数。KSDD2 的不适用分面保留 P33 的 `-1`。 |
| `best24_min` | 每个原生位置三库各自 `best24` 胜次的最小值。 |
| `hist` | 原位置和三库同分组、各库及其逐点最小值、4 个联合字段及 24 个逐对照字段、0 至 2,000 胜次的精确频数。 |
| `P37_positions` | 对应的 P39 与 P37 完整位置两列，覆盖所有非空顶点切片。 |

配对分母是 2,000 次，每次按库、按产品重新定校准阈值。`best24` 在同一次重抽中同时比较全部 24 项，`best21` 同时比较 21 项，`single_min` 取 24 个逐对照计数的最小值。严格过半要求三库各自 `best24 > 1000`，恰好半数另计。单删同时保留误报余量为 `drop_fp`，同时保留两检一报余量为 `drop_both`。连续段可按完整通过、两种单删加强、过半及其与单删加强的交集查询。

```python
from tm_results import locate_position, paired_at, point_at, read

receipt, data = read(("loc", "offsets", "risk_cuts", "risk_cut_offsets",
                      "cp_levels", "cp_bounds", "segment_offsets",
                      "segments_majority_drop_both", "best24_min"))
risk = receipt["settings"]["risks"].index("TM0006")
scope = receipt["settings"]["segment_scopes"].index("majority_drop_both")
start, stop = data["segment_offsets"][risk:risk + 2, scope]

for first, end in data["segments_majority_drop_both"][start:stop]:
    segment = point_at(data, int(first), int(end))
    index = locate_position(data, segment["risk_index"], segment["cp_index"],
                            segment["action_index"], segment["first_state"])
    print(segment["t_open"], segment["t_closed"], segment["simple_t"],
          int(data["best24_min"][index]))

receipt, data = read(("slots", "counts_VisA", "counts_MVTec", "counts_KSDD2",
                      "against_VisA", "against_MVTec", "against_KSDD2"))
position = receipt["summary"]["best_position"]
if position != "":
    wins = paired_at(data, [position])
    print(wins["VisA"]["counts"][0, 0])
```

`point_at` 接受完整位置或一段同参、相邻风险状态。返回的 `simple_t` 优先选择小数位最少且最接近零的区间内阈值，检索到六位小数，之后使用精确闭端或开端的下一有限 FP64 数。返回值遵守开下端和闭上端。尾部较窄时应保留原始 FP64 表示。选择简单阈值时使用真实风险段端点。`locate_position` 对范围内缺失完整位置的坐标抛出 `KeyError`。全量筛选可比较 `best24_min > 1000`，再按 `score` 去重。分层统计按组内出现的位置去重，同一分数组可出现在多个权重或 (g) 层。

## CSV 与核验

- `axes` 按每组权重和 (g) 记录 3,465 条风险轴。保留原生分母、完整条件、两种单删余量、过半交集、分数组数、连续段计数和最长范围。最大有限阈宽与无界段数量分列。
- `groups` 汇总整套扫描、每对权重、每个 (g)、三个顶点、边缘、三角形内点及权重区域 × (g)。权重的实际值由 (w_1=i/20)、(w_2=(20-i-j)/20)、(w_3=j/20) 给出。
- `gain_runs` 枚举同一权重下有支持的相邻已扫 (g) 标签，单列跨越 (g=-0.25) 的段。支持指该层至少存在一个满足条件的点。每个 (g) 标签可由不同的 CP31、动作和风险区间支持。共同的动作和阈值可通过连续段索引逐一核对。
- `P37` 枚举全部 45 条重合风险轴的 675 个 CP31 切片，含原生完整位置及其单删条件。逐值检查真实风险轴、原始决策、全部原始读数和适用单删余量。正式模式进一步用指向所有重合位置的索引核对三库每个产品的分数编码、八个联合字段、24 个逐对照计数和 2,000 位联合胜出掩码。含配对分组注释及 P37 绝对位置。
- `criteria` 保存各库和逐点最小值的精确最高胜次、并列数、严格过半数、分位数及同分组计数。`floors` 记录数个严格比较阈值的分布。`leaders` 为每条有完整位置的风险轴给出一个可回溯的最高胜次代表及其连续段，最高胜次并列时取原生顺序首个位置。胜次对应 `position`。同一连续段内各点的胜次可不同，`simple_t` 对应该段的判据。`cp` 给出 CP31 标签的真实端点。

合成回归覆盖空风险、缺失状态和位置回查、同分组的先后与分层频数、恰好半数、连段、严格端点和只读回执校验。真实证据小试用 `TM0006` 对照 P37 的 `MS0297`，核对 15 个 CP31 片、8,540 个位置的映射和三库实际触及的四个 P37 配对块。

## 门限、机制与图

从本页上方相同目录运行。本地复验先做完全部汇总。图使用已锁定的字体。

```bash
"$PY" -B -u ../operations/control.py run tm_domain.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u charts.py --verify
```

去掉 `--verify` 为首次发布。`results/domain/scope.csv` 对动作、权重、集中度、全图均值系数分别汇总。`over55.csv`、`five.csv` 与 `local.csv` 按全局 `position` 映射到全部通过位置，分别列出最弱库严格超过 55%、5×5 过半和 TM0177 指定范围的三库同步读数。`local_joint.csv` 验证 54 组区间在同一组抽样上的交集。区间按风险状态完整覆盖，集中度仅取已测三档的指定子集。`full` 小于 `labels` 时不计算交集。`domain-01.log` 中首次与重算的表签名均为 `32495c8e1d2ffd7b3695cc24bbbfe9bca8016cf941c6abe4d99875366b966a86`。
