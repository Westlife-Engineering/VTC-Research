# P59 完整位置的索引与复验

[计划](PLAN.md) 的 192 个前缀、36 个背景、两种极性和 15 个整数门形成 207,360 个扫描位置。索引按前缀、方向、整数门保留全部 `spare_iso_omit` 完整位置。`offsets[j]:offsets[j+1]` 定位前缀 `K{j+1:03d}`，位置由扫描签收的 `u`、`line`、`state` 给出。掩码 `u=0` 恒真，实际高侧 CP31 门见方向表。`line` 的偶数行是 x(k) ≥ h 时选 FO，奇数行是 x(k) < h 时选 FO。

`index` 保存原 24 项对照与完整位置的逐产品码本编号。`codeNN` 可恢复每图校准和测试的原始 FP64 分数。 `owners` 保存库内所有产品分数逐位相同的一组中的首个位置，`slots` 将重抽结果回映到各完整位置。六个公共静态对照按 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5 排列，使用同一码本和同一重抽样本。

原样复验重算校准阈值、原样及 1/8 归并读数、VisA 和 MVTec 的单删余量。配对重抽使用 P33 的原图组和随机流，每次重抽重新校准。P55 的压缩存档逐位恢复原始重抽数组。联合结果保存八项联合计数、24 项逐对照胜次和原 24 项联合胜出的 2,000 位大端位图。六静态可由同次重抽的表计算公共对照。

历史复验按 [原生扫描](SCAN.md) 的门坐标匹配 P56 和 P55。核对双方完整位置的存在性，并保留固定端点在不同前缀和极性下的每次出现。对原 24 项、六静态和所有共用完整位置逐图比较 FP64 分数的原始位。对每一共用完整位置核回八项计数、24 项逐对照胜次和全部 2,000 位。

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
ck_dir="$E6/extension/conditional_prefix"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$ck_dir/ck_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$ck_dir/ck_index.py" "$dataset"
  "$PY" -B -u "$control" run "$ck_dir/ck_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$ck_dir/ck_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$ck_dir/ck_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$ck_dir/ck_replay.py" prior "$dataset"
done
~~~

各命令加 `--verify` 验证相应签收档。运行标签为 `conditional-prefix-index-<dataset>`、`conditional-prefix-bootstrap-<dataset>` 和 `conditional-prefix-joint-<dataset>`。原样与历史回执位于 `$R/extension/conditional_prefix/points/<dataset>/accepted.json` 和 `$R/extension/conditional_prefix/overlap/<dataset>/accepted.json`。

- [ck_index.py](ck_index.py) 的 `read_index(dataset, fields)` 读取位置、逐产品码本和重抽去重坐标。
- [ck_points.py](ck_points.py) 的 `check(dataset)` 返回原样回执和逐产品评分表。
- [ck_replay.py](ck_replay.py) 的 `boot.read(dataset)` 返回逐产品重抽表和 AUROC 分母。`joint.read(dataset, ('counts', 'against', 'mask'))` 返回联合结果。`joint.gather(tables, static, den)` 读取六静态原样与全部重抽分数。

## 开发核验

~~~bash
"$PY" -B -u "$control" run "$ck_dir/test_ck_index.py"
"$PY" -B -u "$control" run "$ck_dir/test_ck_index.py" --prior KSDD2
"$PY" -B -u "$control" run "$ck_dir/test_ck_index.py" --prior VisA
"$PY" -B -u "$control" run "$ck_dir/test_ck_index.py" --prior MVTec
~~~

合成用例检查空前缀、首末前缀和门值、最高方向、FP64 邻值和有符号零、完整码本重读、单删余量、重复历史支持与缺失、联合字段失配和配对压缩回读。

5 项后端合成测试通过。KSDD2、VisA 和 MVTec 各重建 5 个 P56 完整位置与 3 个 P55 完整位置。原样与适用单删余量的最大绝对差为 3.33e−16。逐图原始 FP64 分数、原 24 项与六静态对照的分数、八项联合计数、24 项逐对照胜次和所有 2,000 位均一致。开发日志位于 `$R/tmp/ck-index-review-vI3fxb/`。前端 3 项合成测试通过，K041、K096、K170 分别复核 135 个 P56 门，K096 另复核 45 个 P55 门。日志位于 `$R/tmp/ck-scan-review-anKDx7/scan.log`。
