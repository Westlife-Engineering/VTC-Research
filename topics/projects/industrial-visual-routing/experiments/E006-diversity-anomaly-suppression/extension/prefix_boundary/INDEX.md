# P54 完整位置的索引与复验

[方案](PLAN.md) 的 192 个前缀、36 个背景、两个方向和 15 个整数门共 207,360 个扫描位置。索引保留每个签收的 `spare_iso_omit` 完整位置。用 `offsets[j]:offsets[j+1]` 定位前缀 `K{j+1:03d}` 的位置，再从签收扫描读取 `u`、`line`、`state`。掩码 `u=0` 恒真，`line=2*gid` 表示分歧数至少为门值时使用 FO，`line=2*gid+1` 表示小于门值时使用 FO。`state=14` 的阈值存为正无穷，覆盖所有实测分歧数。

`index` 逐产品保存原 24 项对照和完整位置的码本编号。`codeNN` 可逐位恢复校准和测试的原始 FP64 分数。写入时以每图的整数分歧值查门，直接读取已应用固定背景的 FR 或 FO 分数核对全部完整位置。`owners` 保存同库所有产品的逐图 FP64 分数逐位相同的一组中的首个位置，`slots` 将联合结果映回所有完整位置。

六静态按 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5 排列，与原 24 项和完整位置使用同一个码本和同一批重抽。逐产品复验重算正常校准阈值、原样、1/8 归并读数及 VisA/MVTec 单删余量。整数逐项相等，连续读数沿用 P33 容差。配对重抽沿用 P33 的原图组和随机流，逐次重新校准。联合复验逐次核回原 24 项，再存八项联合计数、24 项逐对照胜次及大端位序的全部 2,000 位联合结果。原样使用单列核对。

P52 重合由 [kb_probe.py](kb_probe.py) 按相同背景映射，包含前缀 24、96、192 的分位数规则以及两个固定选择。前级扫描核对各共用门的决策、条件、完整支持和原样。索引复验按双方的签收坐标检查完整支持，保留多条 P52 规则映往同一 P54 门的每项记录。对全部共用完整位置核回逐图 FP64 原分、八项联合计数、24 项逐对照胜次和全部 2,000 位。原 24 项和六静态的逐图 FP64 原分也与 P52 核回。

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
kb_dir="$E6/extension/prefix_boundary"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$kb_dir/kb_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$kb_dir/kb_index.py" "$dataset"
  "$PY" -B -u "$control" run "$kb_dir/kb_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$kb_dir/kb_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$kb_dir/kb_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$kb_dir/kb_replay.py" prior "$dataset"
done
~~~

各命令加 `--verify` 重算对应签收档。运行标签为 `prefix-boundary-index-<dataset>`、`prefix-boundary-bootstrap-<dataset>` 和 `prefix-boundary-joint-<dataset>`。原样和历史回执分别位于 `$R/extension/prefix_boundary/points/<dataset>/accepted.json` 和 `$R/extension/prefix_boundary/overlap/<dataset>/accepted.json`。

- [kb_index.py](kb_index.py) 的 `read_index(dataset, fields)` 读取 `offsets`、`index`、`owners`、`slots`、`static` 和逐产品 `codeNN`。
- [kb_points.py](kb_points.py) 的 `check(dataset)` 返回原样回执和逐产品评分表。
- [kb_replay.py](kb_replay.py) 的 `boot.read(dataset)` 返回逐产品重抽表和 AUROC 分母。`joint.read(dataset, ('counts', 'against', 'mask'))` 返回按库内逐位相同分数去重后的联合结果。`joint.gather(tables, static, den)` 读取六静态原样与全部重抽的分数。

## 开发核验

~~~bash
"$PY" -B -u "$control" run "$kb_dir/test_kb_index.py"
"$PY" -B -u "$control" run "$kb_dir/test_kb_index.py" --prior KSDD2
"$PY" -B -u "$control" run "$kb_dir/test_kb_index.py" --prior VisA
~~~

四项合成测试通过，覆盖 P54 首末前缀和门值、最大方向编号、空前缀片段、FP64 邻值及有符号零、全部完整位置码本重开复验、原样及单删余量、历史重合的重复位置，以及任一联合字段失配。日志位于 `$R/tmp/kb-index-review-HNX1pK/synthetic.log`。

真实输入小试从签收 P52 读取前缀 24、96、192 的每方向各两条完整记录。KSDD2 与 VisA 各 12 条，原样读数及适用单删余量的最大绝对差均为 2.22e−16。逐图 FP64 原分、原 24 项及六静态原分逐位一致，八项联合计数、24 项逐对照胜次和全部 2,000 位逐值一致。小试日志位于 `$R/tmp/kb-index-review-HNX1pK/KSDD2.log` 与 `$R/tmp/kb-index-review-HNX1pK/VisA.log`。
