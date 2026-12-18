# P49 原生扫描

P49 按[方案](PLAN.md)使用 gpu41 CPU。风险沿用 P47 的 13 条轴及顺序，CP31 沿用 P45 的 15 个阈值。每条风险轴遍历 16,400 个真实状态，含正无穷末端。每个状态用 `z < t` 选择 L，风险高侧再用 `CP31 >= u` 选择 U，其余走 B。最小风险值对应区间从负无穷开始。按 P45 的 40 个动作依次替换 L，随后按 U、B 各两个动作交叉，共 511,680,000 个可部署位置。诊断顺序为 ZO、FO、FR、LO，每个替代先只换校准、再只换测试，U 按原顺序交叉，B 固定为 3×3。诊断共 51,168,000 个位置，单独保留判据计数并从最佳方案排名中排除。

低档分侧动作在档案中带 `@cal` 或 `@test`，名字所指集合用替代动作，另一集合用 X_RO_2_LR。原位样本和命名 FP64 分数来自 P45 使用的已签收 P40 分数库。风险和 CP31 逐图行序由 P34、P39、P45 校验。原生扫描逐产品重新计算正常校准阈值，保存原 24 项对照、12 种读法、两检一报、等误报、27 次单删和附加余量的完整状态。逐产品分数索引和固定 2,000 次配对重抽另行复核。P46 六个公共静态动作的结果经相同配对重抽计算，保持与原 24 项的余量判据分列。

P45 与 P49 按零基方向索引对应 `(104,64),(105,65),(102,66),(103,67),(24,76),(25,77),(22,78),(23,79)`。全量扫描对 8 风险×15 阈值×8 方向共 960 片完整重合逐状态核查。比较完整读数的原生状态坐标、14 项计数、24 项原样及合并判据、额外判据的编码与连续段边界、三库原始指标，以及 VisA、MVTec 的最小单删余量。离散量逐项一致，原始指标和余量的浮点量采用 P45 的绝对容差 `1e-14`。后续分数索引和重抽还须在这些重合坐标核对原位 FP64 分数及已签收配对结果。

从 E006 工作树加载运行环境，在已授权的 tmux 会话中执行扫描和复验。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/low_crossing"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B -u test_lc.py
"$PY" -B -u lc_probe.py
"$PY" -B -u ../operations/control.py run lc_run.py seal
"$PY" -B -u ../operations/control.py run lc_run.py run --workers 8
"$PY" -B -u ../operations/control.py run lc_run.py run --workers 8 --verify
```

`lc_probe.py` 只读两个历史风险和各一个 CP31 阈值。生产每风险保存一个分块。首块记录启动凭据，已签收分块以哈希校验续跑，`--verify` 重算并核对档案哈希。运行档案位于 `$R/runs/$(cat "$R/control/low-crossing-id")`，协议与方向、风险、掩码、端点和分块汇总在 `$R/extension/low_crossing`。

`lc_run.open_grid()` 返回 `(base, receipt, axes)`。用 `axes[risk]` 读取风险阈值，用 `axes[f'{risk}-{phase}-{dataset}']` 读取逐图风险。 `lc_run.tasks()` 按固定风险顺序返回 `(risk, 0, 15)`，`lc_run.read(grid, job, fields=None)` 读取签收分块。每块的 `counts` 形状是 15×176×14，决策的平铺坐标为 `mask * 176 * 16400 + line * 16400 + state`。`lc_grid.read_masks(grid, dataset, phase)` 返回逐图逐掩码的布尔值，`lc_grid.read_scores(dataset, phase)` 返回原序图像和命名 FP64 列。按 `DEPLOYABLE_LINES` 和 `DIAGNOSTIC_LINES` 区分两类方向。`labels()` 记录两集合各自的实际低档动作，`mask_labels()` 记录 CP31 阈值。
