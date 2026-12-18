# P61 峰值权重的前缀扫描

[计划](PLAN.md) 从 P57 读取主风险 PKB0131 的原始 FP64 值。先按 t=1.24、1.255、1.26、1.27 依次交叉低档 0、119，再按 t=1.255、1.26 依次交叉低档 16、28。每组内按 0.435、0.435696935861624、0.44 交叉高侧 CP31 门。低档 0 固定 LR。低档 119 的低侧门使用原始 CP31 值，且固定在中央阈值。低档 16、28 分别用原始 MS0297 的 0 和 0.75 阈值，高于或等于时从 LR 换为 FO。

前缀 K001 至 K192 共用一个恒真外部掩码。背景 g 的 2g 行在 x(k) ≥ h 时选 FO，2g+1 行在 x(k) < h 时选 FO。各行按 h=0…14 排列。实测换位数小于 14，最后一档用正无穷表示。分散高侧用 A5_side_3。`change` 段首记录 `decisions` 和 `conditions`，完整位置保留原样与适用的删一产品读数。

P57 的等价原生状态取首个大于等于 t 的有序联合断点，并在校准和测试的每张图核对严格小于 t 的判定。所有前缀核回两种极性表示的固定 FR，覆盖全部四个低档。k96、h3 和 k180、h4 的正向门核对同条件的 P57 动态门。每个共用门复核决策和条件字、完整支持、原样及单删余量。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
ppfx_dir="$E6/extension/peak_prefix"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$ppfx_dir/test_ppfx.py"
"$PY" -B -u "$control" run "$ppfx_dir/test_ppfx.py" --example
"$PY" -B -u "$control" run "$ppfx_dir/ppfx_run.py" seal
"$PY" -B -u "$control" run "$ppfx_dir/ppfx_run.py" run --workers 8
"$PY" -B -u "$control" run "$ppfx_dir/ppfx_run.py" run --workers 8 --verify
~~~

gpu41 CPU 长任务用 tmux。`$R/control/peak-prefix-id` 定位签收运行。`ppfx_run.read(ppfx_run.open_grid(), ('K096', 0, 1))` 读取一个前缀。P47 是复用的执行循环名。
