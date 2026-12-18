# P52 完整位置的索引与复验

[方案](PLAN.md) 的 13 个风险、8 个 CP31 门、256 个动作方向和 45 个风险阈值共 1,198,080 个扫描位置。索引按风险、CP31 门、动作方向和风险阈值存储所有 `spare_iso_omit` 位置。`offsets[j]:offsets[j+1]` 对应该风险轴的连续位置，坐标从同一签收扫描的 `u`、`line`、`state` 读取。同一 P47 状态如对应多个 P52 门，保留各门的位置。

`index` 逐产品保存原 24 项对照和完整位置的码本编号。`codeNN` 可逐位恢复校准和测试的原始 FP64 分数。写入时直接根据每个位置的风险、CP31 门和动作读出原分，逐图复核码本。`owners` 保存库内全产品 FP64 分数逐位相同的一组中的首个位置，`slots` 将联合读数映射回全部完整位置。

`static` 保存同一产品的六个公共静态编号，依次为 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5。六静态与原 24 项和完整位置共用原样与重抽表。公共静态的附加对照通过 [action_statics.py](../operations/action_statics.py) 的接口读取。

逐产品复算重算正常校准阈值、原样、1/8 归并读数，以及 VisA 与 MVTec 的产品单删余量。整数逐项相等，连续读数沿用 P33 容差。产品配对按 P33 的原图组和随机流做 2,000 次重抽，并逐次重校准。联合复算先核回原 24 项在原样与重抽中的读数，再存储八项联合计数、24 项逐对照胜次和大端位序的全部 2,000 位联合结果。原样通过单列验证。

历史复核在 P47 的四个共用动作和八个 CP31 门上覆盖 416 条风险门组合，共 18,720 个阈值位置。P52 的 45 个门在 P47 原轴上按 `searchsorted(side='left')` 定位。逐图复核校准与测试的高低侧和 CP31，逐位检查决策和条件在全部共用位置相等，并双向核对完整位置及适用单删标志。每个共用完整位置核回连续和整数读数、逐图 FP64 原分、八项联合计数、24 项逐对照胜次与全部 2,000 位。原 24 项和六静态的逐图 FP64 原分也与 P47 对照。

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cc_dir="$E6/extension/coverage_choice"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$cc_dir/cc_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$cc_dir/cc_index.py" "$dataset"
  "$PY" -B -u "$control" run "$cc_dir/cc_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$cc_dir/cc_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$cc_dir/cc_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$cc_dir/cc_replay.py" prior "$dataset"
done
~~~

上述入口依赖 P52 签收扫描。各命令加 `--verify` 可复验对应签收档。三个运行标签为 `coverage-choice-index-<dataset>`、`coverage-choice-bootstrap-<dataset>` 和 `coverage-choice-joint-<dataset>`。逐产品原样和 P47 历史核回回执分别位于 `$R/extension/coverage_choice/points/<dataset>/accepted.json` 和 `$R/extension/coverage_choice/overlap/<dataset>/accepted.json`。

- [cc_index.py](cc_index.py) 的 `read_index(dataset, fields)` 读取 `offsets`、`index`、`owners`、`slots`、`static` 与逐产品 `codeNN`。
- [cc_points.py](cc_points.py) 的 `check(dataset)` 返回原样复核回执与逐产品评分表。
- [cc_replay.py](cc_replay.py) 的 `boot.read(dataset)` 返回产品重抽表和 AUROC 分母。`joint.read(dataset, ('counts', 'against', 'mask'))` 返回库内去重后的联合结果。`joint.gather(tables, static, den)` 返回六静态的原样与 2,000 次重抽读数。

## 开发核验

~~~bash
"$PY" -B -u "$cc_dir/test_cc_index.py"
"$PY" -B -u "$cc_dir/test_cc_index.py" --prior KSDD2
"$PY" -B -u "$cc_dir/test_cc_index.py" --prior VisA
~~~

五项合成测试通过，覆盖尾端动作 255、空风险轴、FP64 邻值和有符号零、码本重开及复验、完整位置与单删余量、P47 状态重复映射与双向完整支持，以及八项、24 项和位图任一字段的失配。真实输入小试读取已签收 P47 证据，在局部临时目录计算有限位置的原样与重抽。

KSDD2 与 VisA 的真实输入小试各检查 14 个历史完整位置。原样读数与适用单删余量的最大绝对差分别为 3.33e−16 与 2.22e−16。逐图原分、24 项原对照与六静态原分逐位一致，八项联合计数、24 项逐对照胜次和 2,000 位联合结果逐值一致。对应日志在 `$R/tmp/cc-index-review-iLuA1a/real.log` 与 `$R/tmp/cc-index-review-WboNMQ/real.log`。
