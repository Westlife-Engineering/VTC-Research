# P53 完整位置的索引与复验

[方案](PLAN.md) 的 13 个风险、8 个 CP31 门、254 个动作方向和 45 个风险阈值共 1,188,720 个扫描位置。索引按风险、CP31 门、方向、风险阈值存储全部 `spare_iso_omit` 位置。`offsets[j]:offsets[j+1]` 定位某个风险轴的连续位置，坐标从对应签收扫描的 `u`、`line`、`state` 读取。

`index` 逐产品保存原 24 项对照和完整位置的码本编号。`codeNN` 可逐位恢复校准及测试的逐图 FP64 原分。写入时根据每个位置的风险阈值、CP31 门及动作直接读取原分并逐图核对。`owners` 保存同库全产品逐图 FP64 原分逐位相同的一组中的首个位置。`slots` 把联合结果映回所有原位置。

六个公共静态与完整位置共用同一产品码本及重抽表。`static` 的顺序为 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5。公共静态通过 [action_statics.py](../operations/action_statics.py) 的接口读取。

逐产品复核重算正常校准阈值、原样和 1/8 归并读数，并核对 VisA 与 MVTec 的产品单删余量。整数逐项相等，连续读数沿用 P33 容差。配对重抽沿用 P33 原图组和随机流，并逐次重新校准。联合复算先核回原 24 项的原样与重抽读数，再保留八项联合计数、24 项逐对照胜次及大端位序的全部 2,000 位联合结果。原样通过单独核对。

历史核回覆盖 P47 的四条固定动作及全部八个 CP31 门，共 416 条风险门组合与 18,720 个阈值位置。P49 的同策略固定 FR 方向 68、70 分别映到 P53 方向 4、5，共有七个同值 CP31 门和 8,190 个阈值位置。CP31 为 0.47 时只有 P53 和 P47 的签收位置可互比。风险门映射用 `searchsorted(side='left')` 定位旧轴，保留映往同一旧状态的独立新位置。

逐图校验两阶段的高低侧与 CP31，对全部共用门核对决策和条件，并双向核对完整支持。共用完整位置逐一核对逐图 FP64 原分、整数读数、连续读数、适用单删标志与余量、八项联合计数、24 项逐对照胜次和全部 2,000 位联合结果。原 24 项和六静态的逐图 FP64 原分亦与两套历史签收档核回。

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
ns_dir="$E6/extension/normal_switch"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$ns_dir/ns_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$ns_dir/ns_index.py" "$dataset"
  "$PY" -B -u "$control" run "$ns_dir/ns_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$ns_dir/ns_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$ns_dir/ns_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$ns_dir/ns_replay.py" prior "$dataset"
done
~~~

各命令加 `--verify` 可重算对应签收档。运行标签为 `normal-switch-index-<dataset>`、`normal-switch-bootstrap-<dataset>` 和 `normal-switch-joint-<dataset>`。原样与历史回执分别为 `$R/extension/normal_switch/points/<dataset>/accepted.json` 和 `$R/extension/normal_switch/overlap/<dataset>/accepted.json`。

- [ns_index.py](ns_index.py) 的 `read_index(dataset, fields)` 读取 `offsets`、`index`、`owners`、`slots`、`static` 和逐产品 `codeNN`。
- [ns_points.py](ns_points.py) 的 `check(dataset)` 返回原样签收回执和逐产品评分表。
- [ns_replay.py](ns_replay.py) 的 `boot.read(dataset)` 返回逐产品重抽表和 AUROC 分母。`joint.read(dataset, ('counts', 'against', 'mask'))` 返回去重后的联合结果。`joint.gather(tables, static, den)` 读取六静态的原样与 2,000 次重抽读数。

## 开发核验

~~~bash
"$PY" -B -u "$ns_dir/test_ns_index.py"
"$PY" -B -u "$ns_dir/test_ns_index.py" --prior KSDD2
"$PY" -B -u "$ns_dir/test_ns_index.py" --prior VisA
~~~

五项合成测试通过，覆盖最大的动作编号 253、空风险轴、FP64 邻值与有符号零、码本重开复验、原样与单删余量、P47/P49 的精确 CP31 和动作坐标、多对一完整位置映射，以及三组联合字段失配。真实输入小试从签收 P47/P49 取有限完整位置，并使用临时码本和重抽表核对。

读取正式扫描的 VisA 历史对照后，P47 的 18,720 个阈值位置决策相等，完整重合点为 2,814。P49 的 8,190 个阈值位置决策相等，完整重合点为 0，因此 P49 的完整位置联合档没有对应条目。两套历史档的共同动作端点逐图 FP64 原分也核回。

KSDD2 和 VisA 的真实输入小试各核回 10 个 P47 完整位置，逐图 FP64、原对照、六静态、八项联合计数、24 项逐对照胜次及全部 2,000 位相等。原样与适用单删余量的最大绝对差均为 2.22e−16。小试日志为 `$R/tmp/ns-index-review-JPzx42/KSDD2.log`、`$R/tmp/ns-index-review-JPzx42/VisA.log`。全部签收门的只读对照日志为 `$R/tmp/ns-index-review-JPzx42/signed_cells.log`。
