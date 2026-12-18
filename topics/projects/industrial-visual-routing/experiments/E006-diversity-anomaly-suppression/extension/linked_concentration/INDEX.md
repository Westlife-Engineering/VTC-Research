# P58 完整位置的索引与重校准

[扫描](SCAN.md)的完整支持 `spare_iso_omit` 对应同一个 `Concentration` 片。以 `offsets[0]:offsets[1]` 定位全片，依 `u,line,state` 逐项回查。掩码恒真，`state` 指向联合实测 CP31 轴，最后为正无穷。`directions.csv` 记录每条线的主风险、风险门、高侧选择和门联动方式。签收轴分别保存每张图的 CP31 与原生 `Concentration`，重开时验证逐位一致。

索引以逐产品的码本编号定位原 24 项和每个完整位置，六静态另列。码本按逐图 FP64 分数的原始位去重，索引回读后用 CP31 的直接谓词核对每个完整位置的每张图。`owners` 和 `slots` 保留同库跨产品原分逐位相同的位置及回映。六静态顺序为 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5。

逐产品重算校准门限、原样和 1/8 分数归并读数及 VisA/MVTec 单删余量。重抽复用原图组及随机流，进行同库 2,000 次配对重校准。每库联合档保存八项计数、24 项逐对照胜次与大端位序的 2,000 位联合结果。原样单列校验。产品重抽使用 [P55 的无损压缩](../operations/COMPACT_DRAWS.md)，保留签收的原始位串哈希。公共六静态按同一个产品重抽与原 24 项组合，由 `joint.gather(tables, static, den)` 提供逐抽静态比分。

以 P53 的八个高侧门和中央退化门逐点复查，扫描先核决策、完整支持、原样和单删。重抽复验保留同一新坐标和历史坐标的重复出现，比较每个共有完整位置的逐图 FP64 原分、八项联合计数、24 个逐对照胜次和全部 2,000 位。原 24 项与六静态的逐图 FP64 原分也逐位核回。仅从 P53 的签收联合档读取交叠位置所需块。原样和历史签收分别存于 `$R/extension/linked_concentration/points/<dataset>/accepted.json` 与 `$R/extension/linked_concentration/overlap/<dataset>/accepted.json`。

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/linked_concentration"
control=../operations/control.py
"$PY" -B -u "$control" run test_lk_index.py
"$PY" -B -u "$control" run test_lk_index.py --prior KSDD2
"$PY" -B -u "$control" run lk_index.py seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run lk_index.py "$dataset"
  "$PY" -B -u "$control" run lk_points.py "$dataset" --workers 3
  "$PY" -B -u "$control" run lk_replay.py paired "$dataset" --workers 4
  "$PY" -B -u "$control" run lk_replay.py joint "$dataset" --workers 4
  "$PY" -B -u "$control" run lk_replay.py prior "$dataset"
done
~~~

各生产命令加 `--verify` 重算签收档。运行标签为 `linked-concentration-index-<dataset>`、`linked-concentration-bootstrap-<dataset>` 和 `linked-concentration-joint-<dataset>`。长任务在 tmux 内执行。

- `lk_index.read_index(dataset, fields)` 读取 `offsets`、`index`、`owners`、`slots`、`static` 和逐产品 `codeNN`。
- `lk_points.check(dataset)` 返回原样回执与逐产品评分表。
- `lk_replay.boot.read(dataset)` 返回各产品重抽表与 AUROC 分母。`lk_replay.JointEvidence.read(slots)` 可按位置有界读取已签收的联合结果。

## 开发核验

2026-12-18 在 gpu41 CPU 运行。扫描三项与索引四项合成测试通过，覆盖六种路由及门的 FP64 邻值、真实轴末端、逐项码本回读、有符号零、空片段、单删、重复历史坐标和三类联合字段的失配。真实扫描小试对 TM0177 的 32 个共享门核 P53 原生档，32 个完整位置通过。六个校准/测试组合中，全部 108 条方向在最小、中央、无穷门的单次回答分数与直接原始路由逐位一致。

三库各取 P53 的 12 个签收完整位置，每种规则两处。逐图 FP64 原分、原 24 项及六静态原分逐位一致。以原配对随机流现场重算的八项联合计数、24 项逐对照胜次和全部 2,000 位均相等。原样和适用单删读数最大绝对差分别为 VisA 2.22e−16、MVTec 2.22e−16、KSDD2 3.33e−16。

`local-measurement` 日志在 `$R/tmp/lk-review.MRuKGpWE/` 的 `synthetic-scan.log`、`synthetic-index.log`、`native.log` 和三库同名日志。三库小试分别以 `"$PY" -B -u test_lk_index.py --prior <dataset>` 运行。
