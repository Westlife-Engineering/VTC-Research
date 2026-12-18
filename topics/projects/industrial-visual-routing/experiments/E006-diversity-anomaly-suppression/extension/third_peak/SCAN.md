# P62 第三格风险扫描

[方案](PLAN.md) 固定 a、b、g 的三重递增遍历、225 个风险轴、3 个 CP31 门和 3 条方向。每条方向有 16,400 个已见开发集风险状态，包括原始 FP64 联合断点和正无穷。总计 33,210,000 个状态。分片坐标为 `(3×mask+line)×16,400+state`。三条方向对应 P57 的 0、1、2，三个 CP31 门沿用相同下标。

b=0 的 15 个风险轴保留 P57 原 FP64 算序，核回逐图风险、全部原生断点、CP31 两侧归属和 2,214,000 个共同状态。共同状态比较包括决策、筛选条件、原样指标、删除标志和余量。其他 b 值按 [方案](PLAN.md) 的 FP64 顺序计算。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
tp_dir="$E6/extension/third_peak"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$tp_dir/test_tp.py"
"$PY" -B -u "$control" run "$tp_dir/tp_run.py" preflight
"$PY" -B -u "$control" run "$tp_dir/tp_probe.py"
"$PY" -B -u "$control" run "$tp_dir/tp_run.py" seal
"$PY" -B -u "$control" run "$tp_dir/tp_run.py" run --workers 10
"$PY" -B -u "$control" run "$tp_dir/tp_run.py" run --workers 10 --verify
~~~

`tp_probe.py --all-shared` 复跑全部 15 个共同轴以及两个非零 b 风险轴。封存绑定方案、源码、原生库、正常参照和 P57 签收档。首个实际分片写入 `started.json` 并验证授权窗口。正式扫描由 `$R/control/third-peak-id` 定位。`tp_run.open_grid()` 验证签收和风险坐标，`tp_run.read(grid, (risk, 0, 3))` 读取一个风险分片。完整点与配对重算见 [INDEX.md](INDEX.md)。
