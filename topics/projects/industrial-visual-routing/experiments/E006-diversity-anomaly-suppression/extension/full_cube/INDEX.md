# P40 完整通过位置与配对重抽

[方案](PLAN.md) 将 144 个门按编号排列。0–71 使用 CP31，72–143 使用 CP30。每个门内按低风险 L、集中高风险 U、分散高风险 B 的端点顺序展开。原扫描档案保留全部判定和原样通过位置。索引以 P34 的 `spare_iso_omit` 为完整通过条件，对应 `conditions` 第 7 位，从 0 起数。

`fc_index.read_positions()` 返回回执及跨库共用的数组。令 `p` 为全部完整通过位置的零基行号：

- `offsets[g]:offsets[g+1]` 是门 `g` 的完整通过位置区间。空门的两个偏移相等。
- `full[p]` 是门内的三动作扁平编号 `(L*341+U)*341+B`。
- `nominal[p]` 是全立方体的零基编号 `g*341**3+full[p]`，使用 `uint64`。
- `conditions[p]` 是原扫描的十个诊断位。位序见 `fc_scan.FIELDS[4:]`。

`fc_index.read_index(dataset, fields)` 返回同一位置顺序下的库内索引，亦可按需读取以上共享字段。`index` 按产品逐行保存 24 项对照和所有完整位置的码本编号。`owners` 取各库全产品 FP64 校准与测试向量相同的组中最先出现的位置。`slots[p]` 把完整位置映射回本库去重结果。FP64 邻值和有符号零保留各自位模式。VisA/MVTec 的 P33 报警内核及逐产品原分内核要求 8 位码，超宽码本按候选块重编码，保持每张图原分位模式。KSDD2 的 AP 内核也接受 16 位码。

`fc_points.check(dataset)` 返回已核验的逐产品评分表。逐点重算原样和 1/8 归并读数、正常校准切点、以及适用库的对称单删余量，并与签收扫描的全部完整位置逐一比对。

`fc_replay.joint.read(dataset, ('counts', 'against', 'mask'))` 返回库内去重结果。用 `slots` 还原跨库行号，如 `counts[slots, 0]` 为每个完整位置上该库同次胜过全部 24 项的次数。`counts` 的八列沿用 [E006 配对定义](../operations/axis_draw.py)。`against` 按扫描对照顺序保存 24 列。`mask` 用 250 字节按大端位序保存 2,000 次共同抽样中同时胜过全部 24 项的结果。观察样本用于核验，计数分母为 2,000。三库分别计算，跨库排名取同一位置三库胜出次数的最小值。

## 运行入口

在已签收 P40 扫描的 E006 独立树中执行。下列命令支持加 `--verify` 原位重算。依赖已有签收回执的步骤可以跳过生成，直接复验。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cube_dir="$E6/extension/full_cube"
"$PY" -B -u "$cube_dir/fc_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$cube_dir/fc_index.py" "$dataset"
  "$PY" -B -u "$cube_dir/fc_points.py" "$dataset" --workers 2
  "$PY" -B -u "$cube_dir/fc_replay.py" paired "$dataset" --workers 2
  "$PY" -B -u "$cube_dir/fc_replay.py" joint "$dataset" --workers 2
  "$PY" -B -u "$cube_dir/fc_replay.py" prior "$dataset"
done
```

共享位置、逐产品原分和历史重合核验分别在 `$R/extension/full_cube/positions/`、`points/<dataset>/` 和 `overlap/<dataset>/`。库内索引、产品重抽和联合对照的运行标签分别为 `cube-index-<dataset>`、`cube-bootstrap-<dataset>` 和 `cube-joint-<dataset>`。历史重合入口对 CP31 核回 P34 的同阈值八行，对 CP30 核回 P31 的同阈值 540 行。它在全部历史重合的完整通过行核对八项计数、24 项逐对照计数和联合位图。

## 开发核验

```bash
"$PY" -B -u "$cube_dir/test_fc_index.py"
"$PY" -B -u "$cube_dir/test_fc_index.py" --real
```

合成测试覆盖空门顺序、越界、超过 32 位的全局位置、FP64 有符号零及邻值、超过 256 位模式的重编码、同分回映、原分和单删余量。真输入小试在签收的历史完整通过位置重建分流，并核对原分、全部 2,000 次配对读数和联合结果。小试的临时文件位于 `$R/tmp/`。

本轮两核真输入小试覆盖门 37、86、102、125、126，每库取 18 个历史重合位置。VisA、MVTec、KSDD2 的逐点原读数及适用单删余量最大误差依次为 3.33e−16、2.22e−16、0。抽取的产品重抽分数与原评分器逐位相同。各位置的八项计数、24 项逐对照计数及 2,000 位联合掩码与 P31、P34 签收结果逐值相同。小试日志为 `$R/tmp/fc-replay-check-LNG0vU/out`。
