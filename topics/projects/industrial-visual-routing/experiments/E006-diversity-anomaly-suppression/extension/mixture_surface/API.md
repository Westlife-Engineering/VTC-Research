# P44　签收与复验

服务器 gpu41，E006 隔离工作树，按 [方案](PLAN.md) 复用原图风险与分数。原生签名 `475597f62d883bae494e9cf992a9ed69e4d0b3ec0673134442cbff61a88a503c`。按依赖列出已有签收的只读重算入口，原始生成不加 `--verify`。生产分片与复验均在 tmux 进行，日志及退出码位于 `$R/extension/mixture_surface/`。不涉及新 GPU 推理。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/mixture_surface"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
surface_recheck() { "$PY" -B -u ../operations/control.py run "$@" --verify; }
surface_recheck ms_run.py seal
surface_recheck ms_run.py run --workers 12
surface_recheck ms_index.py seal
for dataset in VisA MVTec KSDD2
do
    surface_recheck ms_index.py "$dataset"
    surface_recheck ms_points.py "$dataset" --workers 3
    surface_recheck ms_replay.py paired "$dataset" --workers 4
    surface_recheck ms_replay.py joint "$dataset" --workers 4
    surface_recheck ms_replay.py prior "$dataset"
done
surface_recheck ms_ranges.py
surface_recheck ms_results.py
surface_recheck ms_intersection.py
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u ms_chart.py --verify
```

## 字段与定位

1. `ms_run.open_grid()` 返回目录、签收及实际断点。按 `tasks(axes)` 传入 `read(grid,job)`。原生 `surface/*/cells.npz` 每片同一信号至多 96 个 u，展开顺序为局部 u、动作、t。`change` 为游程起点。`decisions` 的低 24 位逐项胜出，其上三组 12 位为 AP192、旧 12 和 24 项不同读法。`conditions` 低位起为 all12、spare、iso、omit27、adverse、spare_iso、all12_iso_omit、spare_iso_omit、drop_fp、drop_both。仅原样全胜后计算条件。完整位置的 `u,line,state` 对应 u、动作与 t 下标。库别 `_counts` 依次为微小检出、误报、全部检出，以及含等号、严格口径各自的微小检出和误报。`_rank` 为 AUROC、AP、等误报微小召回及 1/8 归并版。主库 `_minimum` 是单删一产品相对 24 项的最少检出增量、误报减少量和 AUROC 增量。
2. [INDEX](INDEX.md) 解释前 24 列对照、逐产品原分与分库配对结果。位图长 250 字节，大端排列。先在同一库对全部选中位置逐位取交，然后各自计数并取三库最低。产品、校准与测试重抽同步。
3. [RANGES](RANGES.md) 给出 `loc`、路线、分数组及门限映射。信号按 TM0133、TM0148、TM0177、TM0190、TM0448 排列。边界为左开右闭。[INTERSECTION](INTERSECTION.md) 说明同次胜出矩形与相邻失败检查。`drop_both` 为主库删任一产品仍至少多检 2 且少报 1 的额外条件。`over` 以严格大于为准。`cells`、`area`、`scaled_width` 分别优化状态数、实数面积和尺度化短边。
