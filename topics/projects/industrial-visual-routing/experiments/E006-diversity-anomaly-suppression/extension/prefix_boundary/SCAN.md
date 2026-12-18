# P54 实测前缀与整数门

[计划](PLAN.md) · [原始选择记录](../coverage_choice/FEATURES.md)。以已有两条贪心次序的逐格有符号计数，计算所有前缀的正差格数，验证 17,275 张图中五个存档前缀。各图最大值为 13 或更小。正常库只统计频率。以 P47 的 FP64 主风险与 CP31 在每个背景预先得到集中侧固定 FR、FO 时的两个整图分数向量。低侧、分散侧在这两列中取相同答案，不受整数门影响。签收六静态和 72 个复合端点。端点清单的 L 表示六个原始端点，U 表示预应用背景门的 72 列。[动作表](results/paired/directions.csv) 的 L、B 列及 choose_fo 给出实际判路定义。

以 `K001…K192` 为外轴。内层统一布尔门恒真，原生行 `line=2×背景序号+方向`，方向 0 为 ≥ 时 FO，1 为 < 时 FO。每行对应 h=0…14 的 15 个离散状态，最后一档实际取正无穷。P47 归并器按每库实测断点精确映回全 15 档，保留相同分派。无风险阈值连续插值。每片平铺序号为 `15×line+h`。`change` 段首对应 `decisions` 的低 24 位和 `conditions` 的十位判据。P52 重合含 26 个背景、每背景两个方向的固定端点及 9 个分位数双向门，每个重合前缀 572 次。整数门由 P52 的阈值向上取整，对重合点逐位检查原始决策、完整支持和读数。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/prefix_boundary"
control=../operations/control.py
"$PY" -B -u "$control" run test_kb.py
"$PY" -B -u "$control" run test_kb.py --example
"$PY" -B -u "$control" run kb_run.py seal
"$PY" -B -u "$control" run kb_run.py run --workers 8
"$PY" -B -u "$control" run kb_run.py run --workers 8 --verify
~~~

gpu41 CPU，长任务均用 tmux。签收由 `$R/control/prefix-boundary-id` 指到 `$R/runs`。复用 P47 原生循环，控制台内的 P47 是循环名。按签名及目录识别。`kb_run.open_grid()` 返回目录、回执与轴，`kb_run.read(grid, ('K096',0,1))` 返回单个前缀。
