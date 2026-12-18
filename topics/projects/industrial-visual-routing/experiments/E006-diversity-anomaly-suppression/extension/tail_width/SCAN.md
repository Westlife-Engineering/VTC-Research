# P50 信号与复验入口

从 E006 工作树装入环境。长任务在 tmux 经现行控制器执行，保持 CPU。首次扫描会写起始凭据，复验按先前签收的全部切片逐项重算。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/tail_width"
"$PY" -B -u ../operations/control.py run test_tw.py
"$PY" -B -u ../operations/control.py run tw_probe.py
"$PY" -B -u ../operations/control.py run tw_run.py seal
"$PY" -B -u ../operations/control.py run tw_run.py seal --verify
"$PY" -B -u ../operations/control.py run tw_run.py run --workers 16
"$PY" -B -u ../operations/control.py run tw_run.py run --workers 16 --verify
~~~

`tw_grid.py` 复用 P47 的有序动作、原分矩阵和布尔 CP31 计算。`tw_run.py` 以独立命名空间绑定 P47 的分片封存、归档核验和断点续跑函数。`tw_run.open_grid()` 给出签收目录、签收凭据和实际信号坐标。`tw_run.read(grid, (risk,0,9))` 读取单条信号，包括所有 9×8 个方向。每个切片先核对 16,399 个不同的实数阈值及正无穷。若实际状态数改变，在封存前停止该切片并单独检查源。`tw_grid.profile` 的 first 字段指向完全逐位相同的首个风险信号。所有名义重复保留。

共 55 个信号是 P39 已测的三角形整点，来自 45 个不同历史信号。重合验证在每条 9 个集中度门、4 条共同方向做全状态比较，即 1,980 片。每片核验条件计数、完整判定变化、全部重合读数及单删余量。合成检查外，`tw_probe.py` 以实际三库抽查两条参考、一个宽尾负权与一条三角形内点，每条都扫三个 CP 门及所有风险切点，重合部分为 36 片。
