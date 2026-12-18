# P26　完整证据与复算

从 E006 目录加载 `runtime.sh`，进入 `extension/host_frontier`。以下在 gpu41 独立 tmux 窗口内核验既有结果。脚本按原签收验证输入，复算时不改旧数据。

```bash
frontier_check() { "$PY" -B -u ../operations/control.py run "$@"; }
frontier_check hf_compute.py check
frontier_check hf_compute.py run --workers 12 --verify
frontier_check test_hf_report.py
frontier_check hf_report.py --workers 6 --verify
frontier_check hf_publish.py --verify
frontier_check hf_decompose.py check
frontier_check hf_decompose.py run --workers 8 --verify
frontier_check hf_effects.py --verify
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
"$PY" -B charts.py --verify
```

首次扫描 `hf_compute.py seal` 锁定方案、源码、原分数、P22 与 P23b 签收。网格出表后按 [补充方法](MECHANISM.md) 锁定 `hf_decompose.py seal`。各阶段首次生成不加 `--verify`。计算封存为 `$R/extension/host_frontier/protocol.json` 和 `diagnostic.json`，汇总张量位于该目录 `panels/`。日志 `compute-01`、`verify-01`、`hf_report-01`、`hf_publish-01`、`decompose-01`、`hf_effects-01`、`plots-01`。注册指针为 `$R/control/host-frontier-<signal>-id` 及 `host-frontier-recheck-id`，各指向 `$R/runs/<run>`。独立复核目录 detail 直接以信号名、panels 和 recheck 区分。

## 信号与分片

- `directions_0..2.csv` 依序组成 50,400 对，零起始。`left/right` 是 225 个低、高端点的列序，`reverse` 是方向表索引。列见 `accepted.json` 的 meta 中各库 columns，末尾附三个外部热图对照。`axes.npz` 保存共同轴 joint、各库原生轴和静态读出。每状态为 (前一右界, 当前右界]，首状态包含负无穷，末状态右界为正无穷。低档风险小于门限，高档大于等于。用 `np.searchsorted(库轴, joint)` 还原共同状态对应位置。
- 每个信号 525 个 `pieces/<first>/states.npz`，每个 96 行。`<库>_counts` 的轴为方向、库轴、7 项计数，微小检出、误报、总检出、归并含并列的微小检出与误报、归并严格的微小检出与误报。`<库>_rank` 为原分、最近 1/8 两组宏 AUROC、AP、等 5% FPR 的插值微小召回，均用 0 到 1。`<库>_static` 按同一次序拼接 7 与 6 列。分母 VisA 为 722、MVTec 为 123、KSDD2 为 8。
- 全部 `_first` 与 `_values` 是展平的方向 × 状态顺序的无损游程编码，每行首值必存。用 `length = np.diff(starts, append=96 * len(axis))`，`np.repeat(values, length, axis=0).reshape(96, len(axis), -1)` 恢复。库轴末维取对照位串，从低到高按 `accepted.json` 的 controls 顺序。VisA 和 MVTec 共 5 列，前三列分别对应原分、归并严格、归并含并列报警下微小检出与误报的联合胜负，后两列为原分和归并的宏 AUROC。KSDD2 末维为两种 AP。`joint_*` 末维的前 3 列为 AP192、前十二项、全部 24 项的读法位串，末列为原分胜负的 24 对照位串。读法位从低到高按三种报警、两种宏 AUROC 与两种 AP，AP 最快变化。原分取最低位，4095 为全过。
- 每个原分胜 24 的格有 `line` 分片内行号、`state` 共同位置。`<库>_held` 是逐一删除产品后候选微小数减对照最大值、对照最少误报减候选误报、宏 AUROC 减对照最大值，产品序同 meta 中 cats。`_retained` 计本库通过的产品数。`diagnoses` 为 raw、all12、spare、iso、omit27、adverse、all12_iso、spare_iso、all12_omit、spare_omit、all12_iso_omit、spare_iso_omit。spare 在 12 读法全过的基础上要求两库三类报警都留一检一报余量。iso 要求两库在 5% FPR 的插值微小召回高于所有对照。omit27 在原分下查 27 次，adverse 为原分过线且两库用自身最少微小数、最多误报对照参考方最好计数。
- `panels/<signal>.npz` 按上述方向全表拼接，line 为全表行号。counts / runs / width 为每个条件的状态数、段数、最长宽度，segments 为方向索引、条件序、首末状态（含）。`panels/accepted.json` 给出条件次序和 summary 列序，retain26 包含 27 次全过。`control` 为每项对照单独通过的状态数，`histogram` 从 0 到 24 项胜的完整分布。其余数组为原分全部成功格的读法位串、三库数值、删除与交集。`results/lines/` 含失败方向和反向，缺少成功格的剔除、读法极值用 −1。`intervals/` 覆盖原分胜 24 后的各条件，每段数字为该段实数中点处的原始读出。

## 重放

`recheck/accepted.json` 绑定 `products/00..27` 的次序、输入与效果以及 `totals.npz`。产品顺序见 `order.json`。每个点按 `results/cases.csv`，`origins.csv` 保存七组区间的全部来源。多个门限落入同一状态时共享一次读回。`direct*`、`ks_*` 的点轴为 1,506 个位置，`eligible` 索引出其余张量的 1,488 个位置。方向依次正反，精度为原分、归并严格。`direct` 汇总为库 × 点 × 方向 × 精度 × 指标（微小、误报、总检出、宏 AUROC、宏 AP、等 5% FPR 微小召回）。`direct_rules` 为点 × 方向 × 12 读法 × 24 对照。`ks_high` 给高档分配，`ks_preference` 追加精度、低高档、AP / AUROC，低档 L−U，高档 U−L。`ks_omit` 追加精度、所删图、AP / AUROC。`ks_stage` 追加两档均偏好、再要求高档 AP 单删、再要求全部单删三个判据。原点与反向独立校准。

其余数组沿用 [P24 分片](../switch_effects/API.md) 的 12 个方法与轴序。逐库等误报率项的产品原值为插值检出数，汇总后除以微小图数。`results/recheck/*_region.csv` 按正图再负图编码，HH 为高档内部，HL、LH 为跨档，LL 为低档内部。`*_position.csv` 为 W 相对 Bm 的召回差，worst 为删一产品后的最小值。`*_transitions.csv` 标明相对 L 或 AP192 的增减。`point.csv` 的 low/high 沿用正向标签，reverse 互换实际端点，held_forward 固定显示正向删除次数，mask 与 controls 的顺序从左至右对齐。`comparison_*.csv` 为原读法全部方法与方向。`complement.csv` 在 1,488 个诊断点上取 12 种读法、两库 W 在等 FPR 均胜 Bm、KSDD2 双侧偏好且全单删通过的正向交集，未按乘积或总分排序。
