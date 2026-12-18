# P49 完整位置索引与复验

[方案](PLAN.md) 固定 13 个风险轴、15 个 CP31 门限和每轴 16,400 个实际状态。索引保留 160 个原生方向及 16 个分侧诊断方向的全部 `spare_iso_omit` 位置。诊断方向按方案用于拆解校准和测试贡献。完整位置按风险、掩码、方向、风险状态排序，`offsets[j]:offsets[j+1]` 定位第 `j` 条风险轴，坐标从签收扫描读取 `u`、`line`、`state`。

`index` 逐产品保存原 24 项对照和全部完整位置的码本编号。码本逐位恢复包含校准与测试的逐图 FP64 原分。`owners` 取库内每组全产品逐图原分一致的位置中的第一个，`slots` 将去重后的库级数据映回全部原位置。`static` 保存六个公共静态方法的码本编号，顺序为 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5。

逐产品复核重算正常校准阈值、原样和 1/8 归并读数，并核对适用的 27 次产品单删余量。整数读数逐项相等，连续读数沿用 P33 容差。配对重抽沿用 P33 的产品图组与随机流，每次重抽同步重做正常校准。联合对照重算原 24 项的全部重抽指标并核对 P33 签收档，保存八项联合计数、24 项逐对照胜次、2,000 位大端序联合掩码。`counts[slots, 0]` 是原位置同次胜过原 24 项的次数。原样观测单独核对。 [配对计数定义](../operations/axis_draw.py)

历史核回覆盖 P45 的八条风险轴、15 个切点及八个共用原生方向，共 960 片。逐片核对风险阈值的 FP64 位模式、双向完整位置集合、原样读数和适用单删标志及余量。每个相同位置逐产品、逐图核对校准和测试原分，再比较全部八项联合计数、24 项逐对照胜次及 2,000 位联合结果。原 24 项参照逐产品原分一并核对。历史回执保留每片的完整重合点数。 [P45 签收接口](../upper_action/INDEX.md)

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
lc_dir="$E6/extension/low_crossing"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$lc_dir/lc_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$lc_dir/lc_index.py" "$dataset"
  "$PY" -B -u "$control" run "$lc_dir/lc_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$lc_dir/lc_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$lc_dir/lc_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$lc_dir/lc_replay.py" prior "$dataset"
done
~~~

命令以 P49 签收扫描为输入，各命令加 `--verify` 可重算并核对已有回执。索引、产品重抽和联合比较使用 `low-crossing-index-<dataset>`、`low-crossing-bootstrap-<dataset>` 和 `low-crossing-joint-<dataset>`。逐产品原样和历史重合的回执分别位于 `$R/extension/low_crossing/points/<dataset>/accepted.json` 和 `$R/extension/low_crossing/overlap/<dataset>/accepted.json`。

- [lc_index.py](lc_index.py) 的 `read_index(dataset, fields)` 可读取 `offsets`、`index`、`owners`、`slots`、`static` 和逐产品 `codeNN`。
- [lc_points.py](lc_points.py) 的 `check(dataset)` 返回原样复核回执和只读产品评分表。
- [lc_replay.py](lc_replay.py) 的 `boot.read(dataset)` 返回逐产品重抽表和 AUROC 分母，`joint.read(dataset, ('counts', 'against', 'mask'))` 返回库内去重联合结果。`joint.gather(tables, static, den)` 取六个公共静态方法的原样及 2,000 次重抽读数。

## 开发核验

~~~bash
"$PY" -B -u "$lc_dir/test_lc_index.py"
"$PY" -B -u "$lc_dir/test_lc_index.py" --prior
~~~

四项合成测试通过。覆盖 176 条方向索引、空轴和非法坐标、逐位恢复原分与静态向量、原位置到同分组的回映、960 条历史片的覆盖、历史完整坐标和单删差异检测，以及三组联合字段失配。

真实输入小试在 MS0297、TM0133、TM0148、TM0177 各核对 0.435、0.435696935861624、0.44 三个门，VisA、MVTec、KSDD2 各取 12 个完整位置。逐图 FP64 原分、原 24 项参照及三组联合字段与签收的 P45 档逐值相同。原样和适用单删余量的最大误差分别为 2.22e−16、3.33e−16、1.11e−16。各库也核对全部八个分侧诊断别名在两个阶段的来源分数。日志为 `$R/tmp/lc-index-check-yV9vXD/unit.log` 和 `$R/tmp/lc-index-check-yV9vXD/prior.log`。
