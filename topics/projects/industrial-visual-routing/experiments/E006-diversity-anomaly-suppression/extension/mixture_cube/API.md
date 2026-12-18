# P42 复验和全量结果

从 gpu41 的 E006 工作树执行。长任务分步用 tmux 执行。首次生成时去掉各处 `--verify`。输入与门限见 [方案](PLAN.md)，位置与重抽见 [索引](INDEX.md)。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/mixture_cube"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
check_cube() { "$PY" -B -u ../operations/control.py run "$@" --verify; }
check_cube mc_run.py seal
check_cube mc_run.py run --workers 16
check_cube mc_index.py seal
for dataset in VisA MVTec KSDD2
do
    check_cube mc_index.py "$dataset"
    check_cube mc_points.py "$dataset" --workers 3
    check_cube mc_replay.py paired "$dataset" --workers 3
    check_cube mc_replay.py joint "$dataset" --workers 3
    check_cube mc_replay.py prior "$dataset"
done
check_cube ../operations/cube_results.py P42
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u ../operations/cube_charts.py P42 --verify
```

## 结构

- `$R/control/mixture-action-cube-id` 给出 `$R/runs` 下对应目录。`mc_run.open_grid()` 与 `mc_run.read(grid,gate,fields=None)` 按 [gates.csv](results/gates.csv) 的零基顺序读 320 个门。每门 `scores.npz` 中 `decisions` 对应 341³ 个有序三元组，编号 `(L×341+U)×341+B`，见 [endpoints.csv](results/endpoints.csv) 的前 341 列索引。后 24 项是参照。低 24 位给出原样逐对照的三库联合胜出，上面三组各 12 位分别是 AP192、旧 12 项与全部 24 项在各读法下的结果。
- `raw` 为三库原样同时过 24 的三元组编号，`conditions` 与之同序。低至高依次为 all12、spare、iso、omit27、adverse、spare_iso、all12_iso_omit、spare_iso_omit、drop_fp、drop_both。第 7 位给出 `full` 编号，末两位要求任一对称单删后仍有误报余量和两检一报余量。完整位置才存逐库 `_counts`（微小检出、误报、全部检出、含等号微小检出和误报、严格微小检出和误报）、`_rank`（AUROC、AP、等误报微小召回及 1/8 归并三项），两主库另存 `_minimum`（产品单删后最小检出增量、误报减少数、AUROC 增量）。每门同名回执留有序读数哈希与计算量。重合核验覆盖P39 所用的 8 个方向和 P40 的 15 个完整重合门。
- [results/tree](results/tree/) 的 `positions-*.csv` 逐位置对应全部 `full`，`over_half.csv` 只含三库各自同抽过 24 超过 1,000 次者。`score` 按三库全体产品逐图校准与测试 FP64 同分合并。`pools.csv` 为候选池汇总，`gate_pool-*.csv` 为逐门明细，`decisions.csv` 为空白或该门该候选池的最佳最弱库胜次与位置。`distance` 是与原八条最近一条的动作差异个数。`controls.csv` 的每项单独比较不得拼作同时胜过全部 24 项。`support.csv` 和 `triples.csv` 保留按门和三元组的拆分。分母 2,000 次。完整位置有逐对照计数、联合位图和逐产品重计算，原样失败位置保留全部判定位。
- `$R/extension/mixture_cube` 中的 `protocol.json`、`tree_summary.json`、同名的 `*.log` 与 `*.rc` 给出来源、汇总和运行记录。回归用 [cube_results.py](../operations/cube_results.py) 和 [cube_charts.py](../operations/cube_charts.py)。

为避免把压缩对照混入纯公式组，另执行 `"$PY" -B ../operations/cube_family.py P42 --verify`。按 [endpoint_class.csv](results/endpoint_class.csv) 互斥划分。在任一支使用同宿主 21 项参照均计为 reference，包括关掉异常项的 V。余下含 AN、D3 配额或 P17 位置干预者计为 separate_selector，其余按五项公式计为 formula，含 P19 的覆盖型 D。按方案标签而非同分关系分类。见 [逐门 · gpu41](results/README.md#f2776) 与 [汇总](results/class_summary.csv)。[support.csv](results/tree/support.csv) 给每个端点分别作 L、U、B 的结果。

