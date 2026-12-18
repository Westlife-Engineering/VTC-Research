# P61 完整位置的索引与复验

[计划](PLAN.md) 的 192 个前缀、36 个背景、两种极性和 15 个整数门形成 207,360 个扫描位置。索引按前缀、方向和整数门保留全部 `spare_iso_omit` 完整位置。`offsets[j]:offsets[j+1]` 定位前缀 `K{j+1:03d}`，位置由扫描签收的 `u`、`line`、`state` 给出。掩码 `u=0` 恒真，实际高侧 CP31 门见方向表。偶数行在 x(k) ≥ h 时选 FO，奇数行在 x(k) < h 时选 FO。

`index` 保存原 24 项对照与完整位置的逐产品码本编号。`codeNN` 可恢复每图校准和测试的原始 FP64 分数。`owners` 保存库内所有产品分数逐位相同的一组中的首个位置，`slots` 将重抽结果回映到各完整位置。六个公共静态对照按 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5 排列，共用同一码本和同一重抽样本。

原样复验重算校准阈值、原样及 1/8 归并读数，还有 VisA 和 MVTec 的单删余量。配对重抽沿用 P33 原图组和随机流，每次重抽重新校准。沿用 P55 的压缩格式逐位恢复原始重抽数组。联合结果保存八项联合计数、24 项逐对照胜次和原 24 项联合胜出的 2,000 位大端位图。六静态可由同次重抽的表计算公共对照。

历史复验按 [原生扫描](SCAN.md) 的门坐标匹配 P57。对共用的固定 FR、k96、k180 的原生门同时核对历史及当前完整支持，保留固定门的重复坐标。对原 24 项、六静态和所有共用完整位置逐图核对 FP64 分数。对每个共用完整位置复核八项计数、24 项逐对照胜次和全部 2,000 位。

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
ppfx_dir="$E6/extension/peak_prefix"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$ppfx_dir/ppfx_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$ppfx_dir/ppfx_index.py" "$dataset"
  "$PY" -B -u "$control" run "$ppfx_dir/ppfx_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$ppfx_dir/ppfx_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$ppfx_dir/ppfx_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$ppfx_dir/ppfx_replay.py" prior "$dataset"
done
~~~

各命令加 `--verify` 验证相应签收档。运行标签为 `peak-prefix-index-<dataset>`、`peak-prefix-bootstrap-<dataset>` 和 `peak-prefix-joint-<dataset>`。原样和历史回执分别位于 `$R/extension/peak_prefix/points/<dataset>/accepted.json` 和 `$R/extension/peak_prefix/overlap/<dataset>/accepted.json`。

- [ppfx_index.py](ppfx_index.py) 的 `read_index(dataset, fields)` 读取完整位置、逐产品码本和重抽去重坐标。
- [ppfx_points.py](ppfx_points.py) 的 `check(dataset)` 返回原样回执与逐产品评分表。
- [ppfx_replay.py](ppfx_replay.py) 的 `boot.read(dataset)` 返回逐产品重抽表和 AUROC 分母。`joint.read(dataset, ('counts', 'against', 'mask'))` 返回联合结果。`joint.gather(tables, static, den)` 读取六静态原样及全部重抽分数。

## 开发核验

~~~bash
"$PY" -B -u "$control" run "$ppfx_dir/test_ppfx_index.py"
"$PY" -B -u "$control" run "$ppfx_dir/test_ppfx_index.py" --prior KSDD2
"$PY" -B -u "$control" run "$ppfx_dir/test_ppfx_index.py" --prior VisA
"$PY" -B -u "$control" run "$ppfx_dir/test_ppfx_index.py" --prior MVTec
~~~

合成用例覆盖空前缀、首末前缀和门值、尾端方向、FP64 邻值和有符号零、完整码本重读、单删余量、重复历史支持、联合字段失配和配对压缩回读。

前后端共 8 项合成测试通过。前端在 K001、K096、K180 分别核回 72、96、96 个 P57 门。KSDD2、VisA、MVTec 各重建 8 个 P57 完整位置，覆盖八条历史方向。逐图 FP64 原分、原 24 项与六静态对照的原分、八项联合计数、24 项逐对照胜次及全部 2,000 位一致。原样及适用单删余量的最大绝对差为 2.22e−16。前端与后端日志分别位于 `$R/tmp/ppfx-scan-review-dn9TOU/` 和 `$R/tmp/ppfx-index-review-q7bCQT/`。
