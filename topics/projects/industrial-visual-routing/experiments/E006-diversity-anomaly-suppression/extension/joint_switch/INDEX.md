# P55 完整位置的索引与复验

[方案](PLAN.md) 固定 13 个风险、8 个 CP31 门、16 个低档动作、16 个高侧动作与 45 个风险阈值，共 1,198,080 个扫描位置。索引按风险、CP31 门、动作方向与风险阈值保存所有 `spare_iso_omit` 位置。每个风险轴对应 `offsets[j]:offsets[j+1]`。坐标来自同一签收扫描的 `u`、`line`、`state`。

`index` 保存原 24 对照及完整位置的逐产品码本编号，`codeNN` 从该编号逐图恢复原始校准和测试 FP64 分数。写入时按每个完整位置的风险、CP31 门和动作独立读取原分，逐图核对每个码本向量。相同原分的完整位置共用联合读数，`owners` 保存每组首个位置，`slots` 将联合读数定位回全部完整位置。

`static` 保存六个公共静态编号，顺序为 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5。六静态与原 24 对照及完整位置共用原样和重抽表。附加对照可经 [action_statics.py](../operations/action_statics.py) 读取。

逐产品复算重算正常校准阈值、原样及 1/8 归并读数，以及 VisA 和 MVTec 的产品单删余量。整数逐值相等，连续原样读数沿用 P33 容差。配对按 P33 的原图组和随机流做 2,000 次重抽，每次重新校准。重抽表使用 [compact_draws.py](../operations/compact_draws.py) 无损保存，读取时逐块核对压缩和复原字节的 SHA-256。联合复算先核对原 24 个对照在原样与各重抽中的读数，再存储八项联合计数、24 项逐对照胜次和大端位序的全部 2,000 位联合结果。

P52 和 P53 各有 32 个共用方向，每套在 13 个风险轴和 8 个 CP31 门上核对 3,328 条方向，共 149,760 个状态。历史核回按同一阈值坐标逐图比对风险与 CP31，在全部共用状态核对决策和条件字，并双向核对完整位置及适用单删标志。每个共用完整位置核回原样读数、逐图 FP64 原分、八项联合计数、24 项逐对照胜次及 2,000 位联合结果。共用动作、原 24 对照和六静态的逐图 FP64 原分也与两轮逐位核对。

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
js_dir="$E6/extension/joint_switch"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$js_dir/js_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$js_dir/js_index.py" "$dataset"
  "$PY" -B -u "$control" run "$js_dir/js_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$js_dir/js_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$js_dir/js_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$js_dir/js_replay.py" prior "$dataset"
done
~~~

上述入口依赖 P55 签收扫描。各命令加 `--verify` 可复验对应签收档。运行标签为 `joint-switch-index-<dataset>`、`joint-switch-bootstrap-<dataset>` 和 `joint-switch-joint-<dataset>`。原样与历史核回回执分别位于 `$R/extension/joint_switch/points/<dataset>/accepted.json` 和 `$R/extension/joint_switch/overlap/<dataset>/accepted.json`。

- [js_index.py](js_index.py) 的 `read_index(dataset, fields)` 读取 `offsets`、`index`、`owners`、`slots`、`static` 与逐产品 `codeNN`。
- [js_points.py](js_points.py) 的 `check(dataset)` 返回原样复核回执与逐产品评分表。
- [js_replay.py](js_replay.py) 的 `boot.read(dataset)` 返回产品重抽表和 AUROC 分母。 `joint.read(dataset, ('counts', 'against', 'mask'))` 返回库内去重后的联合结果。 `joint.gather(tables, static, den)` 返回六静态的原样与 2,000 次重抽读数。

## 开发核验

~~~bash
"$PY" -B -u "$control" run "$js_dir/test_js_index.py"
"$PY" -B -u "$control" run "$js_dir/test_js_index.py" --prior KSDD2
"$PY" -B -u "$control" run "$js_dir/test_js_index.py" --prior VisA
~~~

合成用例覆盖尾端动作 255、空风险轴、FP64 邻值和有符号零、码本重开及复验、原样与单删余量、两轮的全量历史状态与双向完整位置，以及联合结果任一字段的失配。实际输入小试读取两轮签收档，在临时目录复算有限位置及原 24 对照和六静态，重抽表由安装了压缩模块的 `boot.read` 核读。

五项合成测试通过。KSDD2 与 VisA 各核对 P52、P53 的八个共同完整位置。两库的原样与适用单删余量最大绝对差分别为 1.11e−16 与 2.22e−16。逐图原分、原 24 对照与六静态原分逐位一致。八项联合计数、24 项逐对照胜次和全部 2,000 位联合结果逐值一致。日志为 `$R/tmp/js-index-review-81fGHU/KSDD2.log` 与 `$R/tmp/js-index-review-81fGHU/VisA.log`。
