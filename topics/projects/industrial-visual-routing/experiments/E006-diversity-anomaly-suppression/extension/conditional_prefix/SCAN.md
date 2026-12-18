# P59 条件前缀扫描

[计划](PLAN.md) 的背景按主风险、列明的 t 和三个 CP31 门 u 顺序展开。分别从 P53 低档策略 119、28、88 核回低侧 FP64 分数。低侧 CP31 门独立于高侧 u。集中侧用 P54 的有序前缀换位数，分散侧用 A5_side_3。每个背景预成集中侧固定 FR、FO 的完整分数列，扫描门改变集中侧的选择。

前缀以 K001 至 K192 排列。每个前缀只有一个恒真外部掩码。背景 g 的 2g 行在 x(k) ≥ h 时选 FO，2g+1 行在 x(k) < h 时选 FO。每行按 h=0…14 排列，最后一档存为正无穷，与实测换位数小于 14 对应。`change` 段首对应 `decisions` 与 `conditions`，完整状态同时保留原样与删一产品的读数。

P56 在相同低档、CP31 门和前缀门下对照。其原生状态是首个大于等于 t 的校准与测试联合风险断点，逐图确认严格小于 t 的判定一致。每个前缀比较固定 FR、FO 的两种极性表示，另比较 P56 的六条原门。P55 在低档 88 对照 k96、h2、反向门和两个固定选择的两种极性表示。重合状态核对原始决策、条件、完整支持、原样读数与单删余量。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
ck_dir="$E6/extension/conditional_prefix"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$ck_dir/test_ck.py"
"$PY" -B -u "$control" run "$ck_dir/test_ck.py" --example
"$PY" -B -u "$control" run "$ck_dir/ck_run.py" seal
"$PY" -B -u "$control" run "$ck_dir/ck_run.py" run --workers 8
"$PY" -B -u "$control" run "$ck_dir/ck_run.py" run --workers 8 --verify
~~~

gpu41 CPU 长任务用 tmux。签收入口为 `$R/control/conditional-prefix-id`，每个前缀的原生记录由 `ck_run.read(ck_run.open_grid(), ('K096', 0, 1))` 读取。P47 是复用的执行循环名。
