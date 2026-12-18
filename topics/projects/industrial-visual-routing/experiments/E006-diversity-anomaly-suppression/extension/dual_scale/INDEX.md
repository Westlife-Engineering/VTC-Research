# P47 完整通过位置的索引与复验

[方案](PLAN.md) 固定 13 个风险轴、112 个掩码、8 个 L/U/B 方向和每轴 16,400 个风险状态。索引保留扫描中全部 `spare_iso_omit` 位置，按风险、掩码、方向和风险状态排序。`offsets[j]:offsets[j+1]` 定位第 `j` 条风险轴的完整位置，同一轴的坐标从签收扫描档读取 `u`、`line`、`state`。其中 `u` 是 112 个掩码的列号。

每个产品的码本存储逐原图组的校准和测试分数编码。原始 FP64 分数可按编码逐位恢复。`index` 逐产品保存原 24 项对照和所有完整位置的码本编号；`static` 单独保存同一产品的六个公共静态编号，顺序为 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5。`owners` 保留校准和测试分数在同库全产品逐位相同的一组中的首个位置，`slots` 把去重结果映射回全部位置。

逐产品复核重算正常校准阈值、原样和 1/8 归并读数，并重算 VisA、MVTec 的 27 次产品单删余量。整数读数逐项相等，连续读数沿用 P33 容差。配对重抽沿用 P33 的产品分组和随机流，逐抽重算正常校准阈值。六个静态方法与完整位置共用同一产品码本和重抽表。

联合对照重算原 24 项的全部重抽指标并与 P33 签收档比较。`counts[slots, 0]` 是各完整位置同次胜过全部 24 项的次数。[配对定义](../operations/axis_draw.py) 固定八项联合计数，`against` 按原对照顺序存储 24 项胜次，`mask` 以大端位序保存 2,000 位联合布尔结果。原样观测单列核对。

历史核回覆盖 P34 的 96 条与 P39 的 280 条共用 CP31 方向组合。每条组合双向核对完整位置集合，然后逐产品比较所有重合完整位置及原 24 项对照的 FP64 原分，再逐项比较各位置的八项计数、24 项逐对照计数和全部 2,000 位联合结果。P34 的八个切点以实发 CP31 断点定位，P39 按七个共有切点逐值定位。

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
du_dir="$E6/extension/dual_scale"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$du_dir/du_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$du_dir/du_index.py" "$dataset"
  "$PY" -B -u "$control" run "$du_dir/du_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$du_dir/du_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$du_dir/du_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$du_dir/du_replay.py" prior "$dataset"
done
~~~

上述命令以 P47 签收扫描为输入，各命令加 `--verify` 可重算并核对既有回执。索引、产品重抽和联合比较的运行标签分别为 `dual-scale-index-<dataset>`、`dual-scale-bootstrap-<dataset>` 和 `dual-scale-joint-<dataset>`。逐产品原样和历史重合的回执分别位于 `$R/extension/dual_scale/points/<dataset>/accepted.json` 和 `$R/extension/dual_scale/overlap/<dataset>/accepted.json`。

- [du_index.py](du_index.py) 的 `read_index(dataset, fields)` 可读取 `offsets`、`index`、`owners`、`slots`、`static` 和逐产品 `codeNN`。
- [du_points.py](du_points.py) 的 `check(dataset)` 返回原样复核回执和只读产品评分表。
- [du_replay.py](du_replay.py) 的 `boot.read(dataset)` 返回逐产品重抽表和 AUROC 分母，`joint.read(dataset, ('counts', 'against', 'mask'))` 返回库内去重联合结果。用 `joint.gather(tables, static, den)` 可以读取六个公共静态的原样及 2,000 次重抽读数。

## 开发核验

~~~bash
"$PY" -B -u "$du_dir/test_du_index.py"
"$PY" -B -u "$du_dir/test_du_index.py" --prior
~~~

四项合成测试通过。覆盖掩码列边界和序列、空轴、FP64 邻值与有符号零、码本重开及复验、全位置原样与单删复算、两个方向的历史完整集合核对以及三组联合字段。
