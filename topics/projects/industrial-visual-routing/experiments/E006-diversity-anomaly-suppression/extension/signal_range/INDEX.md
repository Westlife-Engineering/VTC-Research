# P37 完整位置、逐点核验和配对重抽

完整位置以 [P37 方案](PLAN.md) 的 `spare_iso_omit` 为准。每个风险只有一个扫描片，按 [sr_data.py](sr_data.py) 的风险注册顺序、CP31 的 29 档、8 个动作、该风险自己的阈值顺序索引。空片也占一个偏移区间。三库的 `offsets` 使用同一套坐标。校准和测试原分在各产品内按 FP64 位模式合并，`owners` 保存首次出现的完整位置，`slots` 把每个完整位置映射回该库的同分组。

[sr_points.py](sr_points.py) 从每个产品的评分码本重算原读数与校准切点，再对全部位置核对原扫描的读数和单删余量。整数逐项相等，连续读数使用 P33 原容差。[sr_replay.py](sr_replay.py) 复用 P33 分组、随机流、配对阈值重算和比较内核。输出保留 24 项逐对照计数、21 项和 AP192 对照，以及 2,000 个共同抽样结果的联合胜出位掩码。观测样本用于核对候选是否通过。保持率的分母为 2,000 个重抽样本。

## 入口

以下为 gpu41 的原位重算命令。正式全量索引、逐点与配对均已生成并独立重算。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
range_dir="$E6/extension/signal_range"
"$PY" -B -u "$range_dir/../operations/control.py" run "$range_dir/sr_run.py" verify --workers 28
"$PY" -B -u "$range_dir/sr_index.py" seal --verify
for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u "$range_dir/sr_index.py" "$dataset" --verify
    "$PY" -B -u "$range_dir/sr_points.py" "$dataset" --workers 3 --verify
    "$PY" -B -u "$range_dir/sr_replay.py" paired "$dataset" --workers 4 --verify
    "$PY" -B -u "$range_dir/sr_replay.py" joint "$dataset" --workers 4 --verify
done
```

各入口支持 `--verify`，按已有证据逐片或逐文件重算。索引、抽样和联合比较的运行标签依次为 `range-index-<dataset>`、`range-bootstrap-<dataset>`、`range-joint-<dataset>`。逐点回执位于 `.tmp/e006/extension/signal_range/points/<dataset>/accepted.json`。

- `sr_index.read_index(dataset, fields)` 返回接收回执和指定 NPY 数组。群体分析通常读取 `offsets`、`owners` 和 `slots`。
- `sr_replay.joint.read(dataset, requested)` 返回接收回执和已去重的 `counts`、`against` 或 `mask`。分析全部完整位置时，用 `slots` 将去重记录还原到原生坐标。
- `sr_points.check(dataset)` 返回接收回执和只读逐产品评分表。

## 开发核验

```bash
"$PY" -B -u "$range_dir/test_sr_index.py"
"$PY" -B -u "$range_dir/test_sr_index.py" --prior
```

4 项合成测试通过，覆盖不等宽风险轴、空片偏移、顺序和越界断言、FP64 邻值及有符号零、同分回映、逐点原读数与单删。旧档位测试读取 P34 在 CP31 阈值 0.435696935861624 诱导的原生状态，每库核对三种风险各 13 个位置。VisA、MVTec 和 KSDD2 的原读数和适用单删余量最大误差均为 3.33e-16，2,000 次配对重抽的 24 项逐对照计数、汇总计数和联合位掩码逐值匹配已签收 P34 回执。
