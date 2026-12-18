# P45 读数和复验

先依次执行[原生扫描](SCAN.md)和[分数索引、联合重抽与重合校验](INDEX.md)。在 E006 独立工作树执行下列操作。正式长任务均在 gpu41 的 tmux 内执行。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/upper_action"
"$PY" -B -u ../operations/action_inventory.py P45 --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u ua_charts.py --verify
~~~

去掉 `--verify` 用于首次发布。原生产日志在 `$R/extension/upper_action/`，先查 `summary-01.log` 与 `plots-01.log`。汇总凭据 `action_summary.json` 会绑定原生扫描、索引、原样重算、联合重抽、历史核对与所有汇总表。摘要 `f7fb81c91aeb11aef48c1b1e041a5bf8f88dc84f6ccc0c2adfd4d83ea8a5b65b`。

- 原生档案每个风险一片，`cells.npz` 中的 `change` 是状态段起点，局部平铺序为 (u × 160 + line) × 16400 + state。`decisions` 低 24 位对应签收对照，`conditions` 低十位依次对应 `tiles.csv` 的 all12 至 drop_both。`u/line/state` 是全部完整位置，三库原分由 `<库>_counts` 七列及 `<库>_rank` 六列组成。顺序见公开的过半明细。`<库>_minimum` 保留两大库删一产品的最小微小检出、误报和 AUROC 余量。
- `position` 是按 `signals.csv` 顺序串接各风险完整位置后的零基行号。`index/<库>` 的 `slots.npy` 指向每库唯一逐图分数索引。`joint/<库>/tiles` 按首行号顺序拼接，`counts.npy` 的八列为同抽胜 24、胜其中 21、胜 AP192、过微小、过误报、过 AUROC、仅误报未过、单对照胜次最小值。KSDD2 只用 AP，不适用项为 −1。`against.npy` 含各对照胜次，`mask.npy` 每行高位在前打包 2,000 次胜 24 的事件。
- 操作入口 `operations/action_inventory.py` 中 `Study("P45")` 载入并校验每项证据，`pop.slots`、`pop.weak`、`pop.shared`、`metric`、`margin`、`record(i)`、`common(indices)` 分别给出分库位置、三库最低次数、三库分数组号、原分、单删余量、单点详情和整组同抽全胜次数。
- `results/paired/slices-*.csv` 覆盖所有风险、集中度、动作方向及其完整通过数。`matched.csv` 枚举同一风险、t 和 u 不变时，按左右方向差异分组的配对。左右独过和共同通过按全部状态统计。只有共同完整位置能计算保持率变化。右减左，AUROC 与 AP 均为比例。`spans.csv` 记录完整连续的过半段，同数据库内对每个重抽号逐位取交。没有横跨三库拼成同一个抽样事件。
