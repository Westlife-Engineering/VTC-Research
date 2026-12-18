# P57 峰值权重扫描的完整位置复验

[方案](PLAN.md) 固定 364 个风险轴、3 个 CP31 门、8 个动作和每轴 16,400 个原生风险状态，共 143,270,400 个扫描位置。索引按风险、CP31 门、方向和风险阈值保存全部 `spare_iso_omit` 位置。每个风险轴由 `offsets[j]:offsets[j+1]` 定位，坐标来自签收扫描的 `u`、`line`、`state`。

`index` 保存原 24 对照及完整位置的逐产品码本编号，`codeNN` 逐图恢复原始校准与测试 FP64 分数。写入时按风险、CP31 门和动作直接还原每个位置的原分，并以每批至多 512 个位置逐位核对。`owners` 保存同库全产品 FP64 向量逐位相同的一组中的首个位置，`slots` 将联合结果映回全部完整位置。

`static` 的六个公共静态依次为 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5。六静态与原 24 对照及完整位置共用原样和重抽表。附加比较沿用 [action_statics.py](../operations/action_statics.py) 的接口。

逐产品复算重算正常校准阈值、原样与 1/8 归并读数，以及 VisA 与 MVTec 的产品单删余量。配对沿用 P33 原图组和随机流做 2,000 次重抽，每次重新校准。重抽表由 [compact_draws.py](../operations/compact_draws.py) 无损保存，读取时核对压缩与复原字节的 SHA-256。联合复算核回原 24 对照的原样和重抽，再保存八项联合计数、24 项逐对照胜次以及大端位序的 2,000 位结果。

历史核回覆盖 P50 的 52 个风险轴与 P47 的 TM0711、TM0190。在三门中，新坐标 0、1、2 对旧坐标 3、4、5。两轮均取 line 0 的 LR、FR、3×3 固定动作。P50 核对 2,558,400 个原生状态，P47 核对 98,400 个，两轮合计 2,656,800 个状态。原生轴、风险值、CP31 门和共同动作的端点原分逐图逐位核对。每个状态核对决策和条件字。共用完整位置的一一对应在每条风险门组合中验证，逐项核回原样、单删标志与余量、逐图 FP64 原分和联合结果。原 24 对照及六静态的 FP64 原分也逐位核对。联合结果复验保留各位置的对应关系，用最多 16,384 个不同编号对一批来核对八项、24 项和全部 2,000 位，避免一次展开全部位图。

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
pkb_dir="$E6/extension/peak_balance"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$pkb_dir/pkb_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$pkb_dir/pkb_index.py" "$dataset"
  "$PY" -B -u "$control" run "$pkb_dir/pkb_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$pkb_dir/pkb_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$pkb_dir/pkb_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$pkb_dir/pkb_replay.py" prior "$dataset"
done
~~~

入口依赖 P57 签收扫描。各命令加 `--verify` 可复验对应签收档。运行标签为 `peak-balance-index-<dataset>`、`peak-balance-bootstrap-<dataset>` 和 `peak-balance-joint-<dataset>`。原样和历史核回回执分别位于 `$R/extension/peak_balance/points/<dataset>/accepted.json` 和 `$R/extension/peak_balance/overlap/<dataset>/accepted.json`。

- [pkb_index.py](pkb_index.py) 的 `read_index(dataset, fields)` 读取 `offsets`、`index`、`owners`、`slots`、`static` 与逐产品 `codeNN`。
- [pkb_points.py](pkb_points.py) 的 `check(dataset)` 返回原样复核回执与逐产品评分表。
- [pkb_replay.py](pkb_replay.py) 的 `boot.read(dataset)` 返回产品重抽表和 AUROC 分母。`joint.read(dataset, ('counts', 'against', 'mask'))` 返回去重后的联合结果。`joint.gather(tables, static, den)` 返回六静态的原样与 2,000 次重抽读数。

## 开发核验

~~~bash
"$PY" -B -u "$control" run "$pkb_dir/test_pkb_index.py"
"$PY" -B -u "$control" run "$pkb_dir/test_pkb_index.py" --prior KSDD2
"$PY" -B -u "$control" run "$pkb_dir/test_pkb_index.py" --prior VisA
~~~

合成用例覆盖尾端动作 7、空风险轴、FP64 邻值和有符号零、码本重开与复验、跨批码本核对、原样与单删余量、两个来源的全部历史状态及完整位置，以及联合编号对去重、分批和字段失配。实际输入小试从 P50 和 P47 的签收档取有限点，在独立临时目录复算并读取压缩重抽表。

五项合成测试通过。KSDD2 与 VisA 均对 P50 和 P47 各核回六个实际共同完整位置。两库与 P50 的原样和适用单删余量最大绝对差为 3.33e−16，与 P47 为 2.22e−16。逐图 FP64 原分、原 24 对照和六静态逐位一致，八项联合计数、24 项逐对照胜次及全部 2,000 位逐值一致。日志为 `$R/tmp/pkb-index-review-IHhQLc/synthetic.log`、`$R/tmp/pkb-index-review-IHhQLc/KSDD2.log` 和 `$R/tmp/pkb-index-review-IHhQLc/VisA.log`。
