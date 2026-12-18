# P48 原生扫描与 P32 重合核对

按 [方案](PLAN.md) 的顺序扫描 13 风险轴 × 79 掩码 × 48 方向 × 16,400 原状态，共 808,454,400 个位置。第一个风险状态使全部图进入高侧，最后一个正无穷状态使全部图进入低侧。风险轴来自 P34 原三种 MS 和 P39 签收的十种尾部混合。轴序沿用 [P47 方案](../dual_scale/PLAN.md) 的风险清单。

按 P32 签收顺序列出全部 CP47 门，再列出全部 CP48 门。两组各 38 门，保留原历史门、35 个参考正常分位和两个退化端点。末尾为 CP30 的 AC0023、AC0071、AC0075 同门，跨三个 MS 风险使用相应的原 AC 轴。CP 和风险保持原顺序和 FP64 阈值。扫描逐方向根据掩码重新校准，逐库保留原始两检一报、1/8 分数归并、等误报、主对照判定、27 次产品单删和所有完整位置读数。

三个 MS 的 3 × 79 × 42 条共用方向使用 P32 原签收分片，覆盖 163,245,600 个状态。检查原逐图风险、布尔门、FP64 风险轴、24 个对照位、三组各 12 个读法掩码和 10 个完整条件位。用两侧游程切换点的并集检查每个状态。完整位置的坐标、离散读数及单删标志逐项相同，FP64 秩读数与产品单删最小余量采用 P34 核对历史原生表的绝对容差 `1e-14`。配对重抽使用本扫描公布的共用坐标接续 [P32 原配对结果](../adaptive_coverage/API.md)。

从 E006 独立工作树运行。长任务放入各自的 tmux。正式命令待执行。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/suppression_mixture"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B -u test_sm.py
"$PY" -B -u sm_probe.py --risk MS0298 --levels 0 76
"$PY" -B -u sm_probe.py --risk MS0298 --levels 38 77 78
"$PY" -B -u ../operations/control.py run sm_run.py seal
"$PY" -B -u ../operations/control.py run sm_run.py run --workers 8
"$PY" -B -u ../operations/control.py run sm_run.py run --workers 8 --verify
```

扫描档案放在 `$R/runs/$(cat "$R/control/suppression-mixture-id")`，封存及名录输出到 `$R/extension/suppression_mixture`。一条风险一个分块，按签收哈希断点续跑和复验。每块按掩码、方向、状态升序。平铺坐标为 `u * 48 * 16400 + line * 16400 + state`。

`sm_run.open_grid()` 返回 `(base, receipt, axes)`。风险阈值见 `axes[risk]`，逐图风险见 `axes[f'{risk}-{phase}-{dataset}']`。`sm_grid.read_masks(grid, dataset, phase)` 返回 79 列布尔矩阵，`sm_grid.read_scores(dataset, phase)` 返回原序样本和命名 FP64 分数。`sm_run.tasks()` 返回 `(risk, 0, 79)`，`sm_run.read(grid, job, fields=None)` 返回校验过的单块数组。`counts` 为 79×48×14。`sm_grid.prior_name(risk, mask_index)` 给 P32 共用的 AC 轴名，`sm_grid.HISTORY_LINES` 给从零起的 `(P32 line, P48 line)`。

CPU 小试覆盖 MS0298 的 CP47、CP48 各一个历史门及三个 CP30 门。共核对 3,444,000 个风险状态位置和 17,175 个重合完整位置，所有比较一致。五项 CPU 合成测试通过，含有签收分块回读和错轴拒绝。小试日志为 `$R/tmp/p48-scan-smoke.PNUSdw/output.log` 与 `$R/tmp/p48-scan-review.kyeIU8/native.log`。
