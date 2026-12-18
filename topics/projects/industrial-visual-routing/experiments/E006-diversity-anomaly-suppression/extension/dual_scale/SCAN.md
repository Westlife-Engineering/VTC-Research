# P47 原生扫描

P47 在 gpu41 使用 Tier 3 CPU 扫描。按 [方案](PLAN.md) 的顺序遍历 13 风险轴、112 掩码、8 方向和每条风险轴的 16,400 个状态，共 191,027,200 个位置。轴包含真实观测值和正无穷端点。风险小于阈值时走 L，高侧按掩码选择 U 或 B。两尺度掩码保留带区的左闭右开端点和 CP30 两个相反方向。每个掩码均单独刷新正常校准并保留读数。没有筛掉重复掩码、风险状态或方向。

输入使用 P31 原始 FP64 行序、P34/P39 签收风险数组和 P28 签收 CP30/CP31。沿用 P34 的原生决策、等误报、归并和单删秩口径。P34 有 8 个 CP31 单轴条件重合，P39 有 7 个，各比较 4 条原方向的全部风险状态。旧方向与新方向的从零起坐标为 `(2,0),(3,1),(6,6),(7,7)`。合计 376 条见证比较计数、决策位图、条件位图、完整状态、原读数与单删最小量。P40 的 CP30=0.36、MS0297、t=1.2/1.25 各比全部 8 个方向的决策和条件，在完整状态同时比较原读数。浮点量采用 P34 的 `1e-14` 绝对容差，离散量逐项一致。生产和回读通过 E006 历史归档校验绑定签收证据。

从 E006 工作树运行。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/dual_scale"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B -u test_du.py
"$PY" -B -u du_probe.py --cube
"$PY" -B -u ../operations/control.py run du_run.py seal
"$PY" -B -u ../operations/control.py run du_run.py run --workers 8
"$PY" -B -u ../operations/control.py run du_run.py run --workers 8 --verify
```

运行档案位于 `$R/runs/$(cat "$R/control/dual-scale-id")`，协议和轻量索引位于 `$R/extension/dual_scale`。方向、风险、掩码与六个待比较静态端点各有名录。一条风险一个档案分块，以签收哈希断点续跑。首次分块的开始凭证约束启动时窗。同一范围的 `--verify` 重算全部分块并与签收内容逐字节核对。

`du_run.open_grid()` 返回 `(base, receipt, axes)`。用 `axes[risk]` 取风险阈值，`axes[f'{risk}-{phase}-{dataset}']` 取逐图风险。 `du_grid.read_masks(grid, dataset, phase)` 返回逐图逐掩码的布尔矩阵，`du_grid.read_scores(dataset, phase)` 返回原序样本和命名 FP64 分数。 `du_run.tasks()` 返回 `(risk, 0, 112)`，`du_run.read(grid, job, fields=None)` 读一块。 `counts` 是掩码×方向×判据的 112×8×14 数组。决策行的平铺坐标为 `u * 8 * 16400 + line * 16400 + state`。所有齐备位置保留三库读数和两库单删最小余量。
