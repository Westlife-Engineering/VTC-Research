# P50 完整位置索引与复验

[方案](PLAN.md) 固定 1,090 条风险、9 个 CP31 门限和 8 个 L/U/B 方向。索引保留签收扫描里的全部 `spare_iso_omit` 位置，按风险、CP31、方向、风险状态排序。`offsets[j]:offsets[j+1]` 定位第 `j` 条风险轴的完整位置，坐标从扫描读取 `u`、`line`、`state`。风险名义重复保留原位置。

`index` 逐产品保存原 24 项对照和每个完整位置的码本编号。码本逐位恢复校准与测试每张图的 FP64 原分。`owners` 取库内全产品逐图原分一致的一组中的首个位置。`slots` 将去重后的库级结果映回全部原位置。`static` 独立保存六个公共静态动作的码本编号，顺序为 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5。

逐产品复核重算正常校准阈值、原样和 1/8 归并读数，以及适用的 27 次产品单删余量。整数读数逐项相等，连续读数沿用 P33 容差。配对重抽沿用 P33 的产品图组及随机流，每次重抽同步重做正常校准。联合比较重算原 24 项的全部重抽读数并与 P33 签收档核回，保存八项联合计数、24 项逐对照胜次与全部 2,000 位大端序联合结果。`counts[slots, 0]` 是原位置同次胜过原 24 项的次数。原样观测单独核对。 [配对计数定义](../operations/axis_draw.py)

55 个 P50 名义风险标签对应 45 个 P39 风险，共有 1,980 条当前重合片。每片双向核对完整位置集合、原样读数、适用单删标志和余量。重合的逐图 FP64 原分、原 24 项对照原分、八项计数、24 项逐对照胜次和全部 2,000 位都与 P39 签收档核回。对重复指向同一 P39 风险的当前标签分别保留重合记录，回执同时保存 P39 唯一重合位置数。 [P39 签收方案](../tail_mixture/PLAN.md)

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
tw_dir="$E6/extension/tail_width"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$tw_dir/tw_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$tw_dir/tw_index.py" "$dataset"
  "$PY" -B -u "$control" run "$tw_dir/tw_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$tw_dir/tw_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$tw_dir/tw_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$tw_dir/tw_replay.py" prior "$dataset"
done
~~~

命令以 P50 签收扫描为输入，各命令加 `--verify` 可重算并核对既有回执。索引、产品重抽和联合比较使用 `tail-width-index-<dataset>`、`tail-width-bootstrap-<dataset>` 和 `tail-width-joint-<dataset>`。逐产品原样和 P39 历史重合回执分别位于 `$R/extension/tail_width/points/<dataset>/accepted.json` 和 `$R/extension/tail_width/overlap/<dataset>/accepted.json`。

- [tw_index.py](tw_index.py) 的 `read_index(dataset, fields)` 读取 `offsets`、`index`、`owners`、`slots`、`static` 和逐产品 `codeNN`。
- [tw_points.py](tw_points.py) 的 `check(dataset)` 返回原样复核回执和只读产品评分表。
- [tw_replay.py](tw_replay.py) 的 `boot.read(dataset)` 返回逐产品重抽表与 AUROC 分母，`joint.read(dataset, ('counts', 'against', 'mask'))` 返回库内去重联合结果。`joint.gather(tables, static, den)` 可读取公共六静态动作的原样及 2,000 次重抽读数。

## 开发核验

~~~bash
"$PY" -B -u "$tw_dir/test_tw_index.py"
"$PY" -B -u "$tw_dir/test_tw_index.py" --prior
~~~

四项合成测试通过。覆盖九门八方向的边界、空轴、乱序、精确原分恢复、码本复验和同分回映。历史映射测试保留映到同一 P39 位置的两个 P50 风险标签，核对 1,980 条历史片及三组联合字段失配。

真实输入小试仅取 TW0008 对应的签收风险 TM0177，覆盖 CP31 的 0.435、0.435696935861624 和 0.44，每库六个完整位置。用签收的 P39 风险与 CP31 逐图输入、原动作分数重建旧路线进行原分核对，直接读取旧联合签收分片核对八项联合计数、24 项逐对照胜次及全部 2,000 位。三库全部逐值相同，原样及适用单删余量的最大误差均为 2.22e−16。日志为 `$R/tmp/tw-index-check-grNNSR/unit.log` 和 `$R/tmp/tw-index-check-grNNSR/prior.log`。
