# P31　读取位置标准化实验

在 gpu41 的 E006 独立树根执行。全部操作只读复验，依赖已签收的上机分数与本轮协议。重抽和扫描顺序分别见 [REPLAY](REPLAY.md) 与 [PLAN](PLAN.md)。命令可按阶段在后台分开运行。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/risk_crossing"
verify_p31() { "$PY" -B -u ../operations/control.py run "$@" --verify; }
verify_p31 rg_run.py run --workers 18
verify_p31 rg_extract.py --workers 6
verify_p31 rg_tables.py --workers 3
verify_p31 rg_effects.py --workers 3
"$TP" -B rg_export.py --verify
verify_p31 ../operations/axis_replay.py P31 seal
for d in VisA MVTec KSDD2; do
  verify_p31 ../operations/axis_replay.py P31 "$d" --workers 5
done
verify_p31 ../operations/axis_summary.py P31
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```

原生协议 `64c2db6ecf55befaedff5c7ca1169b5dfae8d8b8b779155376664ca926ae85d3`。重抽协议 `4c7bf639ec14490b4f37a06576e066bcc4f1cc1f9fc3fd4da0869a574c5eb173`。原始运行目录为 `$R/runs/$(cat "$R/control/conditional-standardization-id")`，每库重抽另用 `conditional-standardization-all-paired-$d-id`。中间表、各阶段 rc、日志与签收在 `$R/extension/risk_crossing/`。首次汇总命令将上限为 3 的 workers 设为 4，参数检查即退出，改为 3。早期重抽与汇总小试分别修正临时目录与历史分片宽度。正式逐点验收单独重算。

- [signals · gpu41](results/README.md#f4453) 标识 RG 轴、集中度值和切法，[directions](results/directions.csv) 的 RGD 对应零基 line。`joint[state]` 是 z 切点，`(left,right]` 内任意 t 产生相同动作。`u` 取绝对值或 [quantiles](results/quantiles.csv) 产品正常分位。原生 `signals/RG*/axes.npz` 给出完整次序和固定门限，分片的 `counts,runs,segments,fixed` 与逐状态变化编码覆盖全部位置。字段布局见 [rg_extract](rg_extract.py) 的 `ARCHIVE_FIELDS` 与 [rg_compact](rg_compact.py)。
- `extract/RG*.npz` 的 `line,state` 枚举全部完整通过位置。`{库}_counts,rank,minimum` 分别对应 [rg_extract](rg_extract.py) 的 `COUNTS,RANKS,MINIMUM`。末项只用于 VisA 和 MVTec。`drop_fp` 要求删任一产品各留至少 1 个误报余量，`drop_both` 还要至少 2 个微小检出余量。`spare_iso_omit` 包含全体读数、原始余量、等 5% 和单删，最不利读分单列。
- 重抽按轴、line、state 排序，`position` 是三库共用零基行号。`loc` 为轴序、方向序、状态、两个余量位。`expected` 依次为微小检出、误报、检出、含等号和严格大于的微小检出及误报、AUROC、AP、等 5% 微小召回、归并后后三项。`slots` 映射本库完全相同分数的列，`counts[slots]` 按 [FIELDS](../operations/axis_draw.py) 记录同时越过 24 项、21 项、AP192、单独通过微小检出、误报和 AUROC、仅误报失败、最难单项的次数。KSDD2 不适用项留空或 −1。`against` 保留每个对照次数，`mask` 为 2,000 次同时越过 24 项的位图。
- [panorama · gpu41](results/README.md#dir-panorama) 中 `crossing_positions` 固定相同两道阈值和 L/U 换 A，`crossing_independent` 允许各自选点。带分片后缀的 CSV 按编号纵向拼接，同一表头。 [effects · gpu41](results/README.md#dir-effects) 按至少一种窗口完整通过的相同位置比较。校准单改、测试单改、同时改以 ST 为零，交互是同时改减去两个单改。AUROC 和 AP 为 0 至 1，检出与误报为图数。
- [paired](results/paired/) 中 `panels`、`directions`、`axes` 给出完整位置和去重读数。`minimum` 是三库各自 2,000 次胜出数的最小值。`strict` 表要求最小值大于 1,000。`majority_intervals` 给出全部连续段，`registered` 固定预列 t，`controls` 给出逐对照读数。相邻切点和同分标签高度相关。
