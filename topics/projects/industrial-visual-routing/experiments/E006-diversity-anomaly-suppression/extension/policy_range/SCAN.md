# P56 风险全断点

[设计](PLAN.md)。从 P47 读取 13 条未量化风险和 CP31。与 P53 低侧、P52 集中侧逐图核对共同列。按 P54 已复核的 192 级集合差构造六种动态高侧。每个低侧、高侧组合的语言分数均直接取一个原有动作的 FP64 单次回答，无再拟合或插值。16,400 个状态的机制和无穷端点按 P47 原始定义。u=0…7 对应 CP31 的八个门，低于 t 取 L，未低于 t 且 CP31≥u 的图取 U，其余取 3×3。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/policy_range"
control=../operations/control.py
"$PY" -B -u "$control" run test_pr.py
"$PY" -B -u "$control" run test_pr.py --example
"$PY" -B -u "$control" run pr_run.py seal
"$PY" -B -u "$control" run pr_run.py run --workers 10
"$PY" -B -u "$control" run pr_run.py run --workers 10 --verify
~~~

gpu41 CPU，长任务放在 tmux 中。日志在 `$R/extension/policy_range`。表格定位 `(32×u+line)×16,400+state`。`line=8×低侧序号+高侧序号`，均从零计。`change` 段首对应 `decisions` 低 24 位与 `conditions` 原生十条条件，按 `u/line/state` 定位完整点。`pr_run.open_grid()` 打开回执，`pr_run.read(grid,(risk,0,8))` 读取单条风险。两条固定 U、L 为 LR 的方向逐一与 P47 的原始 3,411,200 处状态核对。即使底层循环仍打印 P47，实际运行由 `$R/control/policy-range-id` 及签名识别。
