# P42 完整通过位置与配对重抽

[P42 方案](PLAN.md) 的 320 个门按风险、风险阈值、CP31 门限的注册顺序编号。每个门的完整通过位置来自原扫描的 `spare_iso_omit`，对应原样诊断字段的第 7 位，从 0 起数。位置编号保留全部 341³ 有序动作的位置关系。三库共用同一个完整位置编号。

`mc_index.read_positions()` 返回回执与跨库位置数组。对零基门编号 `g`，`offsets[g]:offsets[g+1]` 是其完整位置区间，空门的两个偏移相等。对零基完整位置 `p`，`full[p]` 是门内扁平编号 `(L*341+U)*341+B`，`nominal[p]` 是全域 uint64 编号 `g*341**3+full[p]`，`conditions[p]` 是原样十项诊断位。三个动作依次表示低风险、集中高风险、分散高风险。

`mc_index.read_index(dataset, fields)` 返回库内索引，亦可请求上述共享位置字段。各产品按校准和测试原始 FP64 位模式编制可逆码本。相同逐产品分数向量仅重抽一次，`owners` 保留该组的首个位置，`slots[p]` 映射回该库的去重结果。超过 256 种位模式的码本，进入仅支持 8 位索引的评分内核前按候选块无损重编码。

`mc_points.check(dataset)` 返回逐产品原分核验回执及评分表。各产品重算校准切点、原样和 1/8 归并读数，以及适用库的对称单删余量。全部完整位置与已签收 P42 扫描逐一核对。

`mc_replay.joint.read(dataset, ('counts', 'against', 'mask'))` 返回库内去重重抽结果。用 `slots` 将结果回映到完整位置。`counts` 的八列沿用 [E006 配对定义](../operations/axis_draw.py)，`against` 按同一顺序保存全部 24 项对照次数，`mask` 以 250 字节按大端位序保存 2,000 个联合胜出位。计数和位图均从重抽得到，观测样本用于核对完整通过条件。三库排名取同一位置三库同次胜过 24 项对照次数的最小值。

历史重合核验从 [P39 签收坐标](../tail_mixture/API.md) 读取风险真实变点、CP31 档和完整位置。以左开右闭的风险区间定位状态，按 `risk_index*15+cp_index`、动作、状态匹配。每个 P42 门都在 P39 的八条历史方向上核对完整位置集合。对全部重合位置，逐库核对八项计数、24 项逐对照计数和联合位图。

## 运行入口

在已签收 P42 扫描的 E006 独立树中执行。各入口可加 `--verify` 原位重算已有回执。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cube_dir="$E6/extension/mixture_cube"
"$PY" -B -u "$cube_dir/mc_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$cube_dir/mc_index.py" "$dataset"
  "$PY" -B -u "$cube_dir/mc_points.py" "$dataset" --workers 2
  "$PY" -B -u "$cube_dir/mc_replay.py" paired "$dataset" --workers 2
  "$PY" -B -u "$cube_dir/mc_replay.py" joint "$dataset" --workers 2
  "$PY" -B -u "$cube_dir/mc_replay.py" prior "$dataset"
done
```

共享位置、逐产品原分、P39 重合核验的回执分别位于 `$R/extension/mixture_cube/positions/`、`points/<dataset>/`、`overlap/<dataset>/`。库内索引、产品重抽、联合比较的运行标签分别为 `mixture-cube-index-<dataset>`、`mixture-cube-bootstrap-<dataset>`、`mixture-cube-joint-<dataset>`。

## 开发核验

```bash
"$PY" -B -u "$cube_dir/test_mc_index.py"
"$PY" -B -u "$cube_dir/test_mc_index.py" --real
```

六项合成测试覆盖编号、FP64 码本、P39 真实变点边界、重合集合和分阶段状态，以及原分及单删核验。真输入小试从 P39 的签收证据选择完整位置，用 P42 的逐图分流重算原分和重抽，逐库复核相同位置。可在 `--real` 后指定 P42 零基门编号。小试在 `$R/tmp/` 使用独立临时目录。

小试进程限定在四个 CPU 内，逐产品原分使用两线程。最终小试覆盖门 6、16、179、211，每库 11 个重合位置。VisA、MVTec、KSDD2 的原分和适用单删余量最大误差依次为 2.22e−16、2.22e−16、3.33e−16。抽查产品的逐次重抽读数与原评分器逐位相同。全部小试位置的八项汇总、24 项逐对照计数和 2,000 位掩码与 P39 签收结果逐值相同。日志见 `$R/tmp/mc-replay-check-mheeyV/out`。
