# P45 原生扫描

Tier 3，gpu41 CPU。扫描使用 P39 的 5 条混合风险轴、P34 原始 3 条风险轴和 P39 的 15 个 CP31 门限。每条风险轴有 16,400 个状态，共扫描 314,880,000 个位置。风险和集中度均沿用闭高侧。低于风险阈值走 L，同时达到风险和集中度阈值走 U，其余走 B。40 个 U 使用 P26 已有臂名，包括 `ST`、`B1`、`B_progress_linear_max_0p2`、`D1_neighbors_10` 和 λ=0 的 `V`。

P34/P39 的四条重合方向与 P45 的对应索引为 `(2,24),(3,25),(6,102),(7,103)`，均从零起算。每个重合切片比较完整的 14 项条件计数、原序控制和合并读法决策位图、额外判据位图、完整状态坐标、三库原始读数及两库单删最小余量。P34 的 CP31 位置取真实轴上的左侧检索插入点。P39 直接使用原标签索引。P40 两个见证位于 MS0297、CP31=0.435，风险阈值 1.2 和 1.25，方向为 `X_RO_2_LR → X_OO_16_ZO / A5_side_3`。用签收的压缩数据确认其位图和完整读数。P34 和 P40 的 FP64 读数采用上游原协议的 `1e-14` 绝对容差。

从 E006 工作树运行。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/upper_action"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B -u test_ua.py
"$PY" -B -u ua_probe.py --cube
"$PY" -B -u ../operations/control.py run ua_run.py seal
"$PY" -B -u ../operations/control.py run ua_run.py run --workers 8
"$PY" -B -u ../operations/control.py run ua_run.py run --workers 8 --verify
```

首次正式扫描生成 `$R/extension/upper_action/protocol.json`、方向和风险清单及其块汇总。原生档案位于 `$R/runs/$(cat "$R/control/upper-action-id")`。每条风险的档案和接受回执单独封存，可用相同命令续跑。复验重算全部块，要求与原始档案和签收哈希一致。执行命令依赖已签收的 P26/P34/P39/P40 证据及已存在的原生 CPU 内核。

`ua_run.open_grid()` 返回 `(base, receipt, axes)`，`tasks()` 按风险顺序返回 `(risk, 0, 15)`，`read(grid, job, fields=None)` 读取单个风险块。字段沿用 P39。每块按照 CP31 标签、动作序、真实风险阈值排列，`counts` 的形状为 15×160×14。风险阈值在 `axes[risk]`，单张图的风险与集中度在 `axes[f"{risk}-{phase}-{dataset}"]` 和 `axes[f"CP31-{phase}-{dataset}"]`。

后续索引、逐点复核和配对重抽可从 `tail_mixture` 的同类入口适配。由 `ua_grid.COLUMNS` 和 `ua_grid.ACTIONS` 绑定 160 个动作，确保 P34/P37 复用函数的私有全局也用此动作表。`ua_grid.read_scores(dataset, phase)` 返回原输入顺序的样本列表和按列名索引的 FP64 原分。判据、与原分的行对齐和 24 个对照的顺序与已签收 P34/P40 一致。
