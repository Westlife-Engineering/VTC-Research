# P48 完整通过位置的索引与复验

[方案](PLAN.md) 固定 13 个风险轴、79 个视觉掩码、48 个 L/U/B 方向，每轴有 16,400 个风险状态。索引保留扫描里全部 `spare_iso_omit` 位置，按风险、掩码、方向、风险状态排序。`offsets[j]:offsets[j+1]` 定位第 `j` 条轴的完整位置，坐标从签收扫描读取 `u`、`line`、`state`，其中 `u` 是掩码列号。

`index` 逐产品保存原 24 项对照和全部完整位置的码本编号。码本可逐位恢复每张图的 FP64 原分，覆盖校准与测试两部分。`owners` 保留同库各产品原分都逐位相同的一组中的首个位置，`slots` 将去重后的库级结果映回全部原位置。独立的 `static` 保存六个公共静态方法的产品码本编号，顺序沿用 P47，即 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5。

逐产品复核重算正常校准阈值、原样、1/8 归并读数和适用的 27 次单删余量。整数读数逐项相等，连续读数沿用 P33 容差。配对重抽按 P33 的产品图组和随机流，逐抽重算正常校准阈值。共同静态方法与完整位置共用同一产品码本与重抽表。

联合对照先核对原 24 项的全部重抽指标和 P33 签收档，再为每库同分组保存八项联合计数、24 项逐对照胜次及大端位序的全部 2,000 位联合结果。`counts[slots, 0]` 映出全部完整位置同次胜过原 24 项的次数。原样观测单独核对。 [八项计数定义](../operations/axis_draw.py)

历史核回覆盖 P32 的三个原风险、79 个共用门和每门 42 个共用方向，共 9,954 条方向。每条方向双向核对全部完整风险状态及适用的原样读数、单删标志和余量。对重合点逐产品逐图比较 FP64 原分，同时复核原 24 项对照原分，再核对八项联合计数、24 项逐对照胜次和全部 2,000 位结果。历史输入通过 [P32 签收重抽接口](../operations/axis_replay.py) 读取，历史核回回执记录每个门的重合点数。

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
sm_dir="$E6/extension/suppression_mixture"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$sm_dir/sm_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$sm_dir/sm_index.py" "$dataset"
  "$PY" -B -u "$control" run "$sm_dir/sm_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$sm_dir/sm_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$sm_dir/sm_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$sm_dir/sm_replay.py" prior "$dataset"
done
~~~

以 P48 签收扫描为输入。各命令加 `--verify` 可重算并核对既有回执。索引、产品重抽与联合比较的运行标签分别为 `suppression-mixture-index-<dataset>`、`suppression-mixture-bootstrap-<dataset>` 和 `suppression-mixture-joint-<dataset>`。逐产品原样和 P32 历史重合的回执分别位于 `$R/extension/suppression_mixture/points/<dataset>/accepted.json` 和 `$R/extension/suppression_mixture/overlap/<dataset>/accepted.json`。

- [sm_index.py](sm_index.py) 的 `read_index(dataset, fields)` 读取 `offsets`、`index`、`owners`、`slots`、`static` 和逐产品 `codeNN`。
- [sm_points.py](sm_points.py) 的 `check(dataset)` 返回原样复核回执和只读产品评分表。
- [sm_replay.py](sm_replay.py) 的 `boot.read(dataset)` 返回逐产品重抽表及 AUROC 分母，`joint.read(dataset, ('counts', 'against', 'mask'))` 返回库内去重联合结果。调用 `joint.gather(tables, static, den)` 可取六个静态方法的原样及全部 2,000 次重抽读数。

## 开发核验

~~~bash
"$PY" -B -u "$sm_dir/test_sm_index.py"
"$PY" -B -u "$sm_dir/test_sm_index.py" --prior
~~~

四项合成测试通过。覆盖 79 个掩码列及 48 个方向的边界、空轴、乱序、FP64 邻值与有符号零、同分去重、多轮工作进程隔离、历史完整坐标与原样单删证据，以及三组联合字段的失配。

真实输入小试在 MS0298 的 CP47、CP48 和三个指定 CP30 门上各取三个签收位置。VisA、MVTec、KSDD2 各 15 个位置，逐产品原分及原 24 项对照逐位相等，八项联合计数、24 项逐对照胜次和全部 2,000 位与 P32 签收档逐值相同。原样与适用单删余量的最大误差分别为 2.22e−16、3.33e−16、2.22e−16。可核验日志为 `$R/tmp/sm-index-check-genWB2/unit.log` 和 `$R/tmp/sm-index-check-genWB2/prior.log`。
