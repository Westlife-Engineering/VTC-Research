# P53 取点与复验

[方案](PLAN.md)以 [P52](../coverage_choice/SCAN.md) 的 43 个离散实测阈值加两个极端状态匹配全部 13 条 P47 风险轴。每张图的第二特征用**未分箱的原始视觉量**。阈值左右使用统一的 < 和 ≥，低档替换在校准及测试中完全相同。输入图像、特征、判据、FP64 分数与产品顺序沿用 P47 和 P49。三支规则一一对应 254 条方向。方向表报告若在全部图上计算第二特征有多少符合条件，实际替换还需进入低档。未将已有答分作为特征。

先对 P47 的 18,720 个对应位置查原样、全部条件、分库读数、单删和配对分数。P49 固定低档 X_RO_2_FR 的两条方向与本轮重合七个切点。P49 没有 CP31 门 0.47，因此此处核回 13×7×2×45=8,190 处。匹配位置与不匹配位置均继续原协议。扫描脚本使用作用域隔离的 [P47 扫描循环](../dual_scale/du_run.py)，导入时在私有函数副本显式约束为本轮 8 个 CP31。过程日志的 P47 是内部循环标记，按运行目录与签名识别本轮。

在 gpu41 独立工作树中使用 tmux，先设置 CPU 环境。小试全算一条轴，核原始阈值及单次回答逐位相等。原生运行目录由 `$R/control/normal-switch-id` 指向 `$R/runs`，日志和读数在 `$R/extension/normal_switch`。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/normal_switch"
control=../operations/control.py
"$PY" -B -u "$control" run test_ns.py
"$PY" -B -u "$control" run test_ns.py --example
"$PY" -B -u "$control" run ns_run.py seal
"$PY" -B -u "$control" run ns_run.py run --workers 10
"$PY" -B -u "$control" run ns_run.py run --workers 10 --verify
~~~

`ns_run.open_grid()` 返回原始目录、签收和映射表，`ns_run.read(grid, (key, 0, 8))` 给单个风险的原生决策和读数。平铺索引 (u × 254 + line) × 45 + state。`change` 是分段起点，`decisions` 低 24 位与 `conditions` 十位是原样通过和压力条件。完整位置用 `u/line/state` 定位。风险列只解释实测标量，不作连续区间推断。
