# P62 完整位置的原样与配对复验

[方案](PLAN.md) 固定 33,210,000 个原生位置。索引保存全部 `spare_iso_omit` 位置，按风险、CP31 门、方向、阈值排序。每个风险轴由 `offsets[j]:offsets[j+1]` 定位。

`index` 保存 24 对照及完整位置的逐产品码本编号。`codeNN` 逐图恢复原始校准和测试 FP64 分数。每批最多 512 个完整位置与直接还原的 FP64 分数逐位核对。`owners` 保存全产品 FP64 向量完全相同的一组中的首个位置，`slots` 将结果映回原扫描坐标。`static` 给出六个公共静态 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5 的码本编号。

原样按产品重算校准阈值、原指标、1/8 归并指标和适用的产品单删余量。P33 原图组和随机流提供 2,000 次配对重抽，每次重新校准。[compact_draws.py](../operations/compact_draws.py) 无损保存重抽表，回读核对压缩和复原字节的 SHA-256。联合复算覆盖八项联合计数、24 个逐对照胜次以及大端位序的 2,000 位对照结果。公共六静态共用相同的产品原样和重抽表。

P57 核回覆盖 b=0 的 15 个风险轴、同下标的 3 个 CP31 门和方向 0、1、2。每库有 135 条共同轨道与 2,214,000 个原生位置。逐位置核回决策、判据、完整坐标、原样计数、FP64 排序读数、逐产品恢复分数及配对联合结果。VisA 和 MVTec 同时核回单删余量。按至多 16,384 对不同联合编号分批核对八项、24 项和 2,000 位。历史核回回执位于 `$R/extension/third_peak/overlap/<dataset>/accepted.json`。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
tp_dir="$E6/extension/third_peak"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$tp_dir/test_tp_index.py"
"$PY" -B -u "$control" run "$tp_dir/tp_replay.py" preflight
"$PY" -B -u "$control" run "$tp_dir/test_tp_index.py" --prior KSDD2
"$PY" -B -u "$control" run "$tp_dir/test_tp_index.py" --prior VisA
"$PY" -B -u "$control" run "$tp_dir/tp_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$tp_dir/tp_index.py" "$dataset"
  "$PY" -B -u "$control" run "$tp_dir/tp_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$tp_dir/tp_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$tp_dir/tp_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$tp_dir/tp_replay.py" prior "$dataset"
done
~~~

生产入口依赖 [P62 签收扫描](SCAN.md)。扫描封存后用 `"$PY" -B -u "$control" run "$tp_dir/tp_dispatch.py" --workers 8` 启动分片。这个入口补上继承的运行函数和分片 worker 共享的进程命名空间。各生产命令加 `--verify` 复验签收档。运行标签为 `third-peak-index-<dataset>`、`third-peak-bootstrap-<dataset>` 和 `third-peak-joint-<dataset>`。Python 入口保留 `read_index(dataset, fields)`、`tp_points.check(dataset)`、`boot.read(dataset)`、`joint.read(dataset, ('counts', 'against', 'mask'))` 和 `joint.gather(tables, static, den)`。
