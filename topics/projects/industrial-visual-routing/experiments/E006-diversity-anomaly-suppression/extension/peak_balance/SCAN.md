# P57 原生风险扫描

[锁定方案](PLAN.md)。风险轴按 a 外层、g 内层排列。360 条新风险后接四条参照。75 条风险落在 P39 三角形整点，采用原 FP64 算序并核回逐图值与风险断点。52 条 P50 共同风险和两条 P47 参照都核回三库校准、测试逐图风险与门分派。三个新门 0、1、2 对应历史门 3、4、5，新旧方向均取 line 0。全状态比较覆盖 2,656,800 个位置，并逐位比较汇总条件、压缩判据变化、全部完整点与压力读数。

`pkb_grid` 取 P56 的 0、2、3、8、10、11、16、24 八条方向，保留 P47 的六个固定端点。低于风险门取 L，其余图在 CP31 达门时取 U，余下取 B。每个端点使用 P56 已核对的同一图单次回答。每条风险的 16,400 个状态包括原始 FP64 联合断点和正无穷。分片坐标为 `(8×u+line)×16,400+state`。

在 gpu41 的 tmux 会话中从 E006 工作树装入环境，使用现行控制器。CPU 探针只读签收证据，封存和正式扫描由授权启动。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/peak_balance"
control=../operations/control.py
"$PY" -B -u "$control" run test_pkb.py
"$PY" -B -u "$control" run pkb_probe.py
"$PY" -B -u "$control" run pkb_run.py seal
"$PY" -B -u "$control" run pkb_run.py run --workers 10
"$PY" -B -u "$control" run pkb_run.py run --workers 10 --verify
~~~

封存记录绑定 P57 方案、前端和复用源码的散列以及 P39、P47、P50、P56 的签收输入。首个实际计算分片写 `started.json` 并检查授权窗口，最终签收保留该记录的散列。`pkb_run.open_grid()` 检查签收和轴坐标。`pkb_run.read(grid, (risk, 0, 3))` 读取一个完整风险分片。`$R/control/peak-balance-id` 定位运行。底层沿用 P47 原生分片和验证机制。
