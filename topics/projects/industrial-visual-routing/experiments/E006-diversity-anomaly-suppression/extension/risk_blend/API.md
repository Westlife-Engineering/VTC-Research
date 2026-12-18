# P30　压缩存档与复验

gpu41 的 E006 独立树。原生协议 `101e79603e0a26d0153d403add86c95db27356b51ccb1dd2568e0e8206eb76b6`，重抽协议 `2d4ef549b319727e81ee2ffd8d9fd354e4934fdbdf59acadf43dd1736fa743b7`。[计划](PLAN.md) · [重抽](REPLAY.md)。下面重算已签收数据，原始生成时不加 `--verify`。在 tmux 执行，机内日志和退出码在 `$R/extension/risk_blend/`。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/risk_blend"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
verify_blend() { "$PY" -B -u ../operations/control.py run "$@" --verify; }
verify_blend rb_run.py seal
verify_blend rb_run.py run --workers 32
verify_blend rb_extract.py --workers 6
verify_blend rb_tables.py --workers 3
verify_blend ../operations/axis_replay.py P30 seal
for d in VisA MVTec KSDD2
do
  verify_blend ../operations/axis_replay.py P30 "$d" --workers 5
done
verify_blend rb_paired.py
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B ../operations/axis_charts.py P30 --verify
```

1. `$R/runs/$(cat "$R/control/risk-concentration-blend-id")` 对应原生签收。[signals · gpu41](results/README.md#f4378) 给出轴和各库状态数，[directions · gpu41](results/README.md#f4235) 标出零基方向及逆向。各 RB 信号的 `axes.npz` 中 `joint` 是原阈值闭上端，段内动作不变。原始步变见 [rb_compact](rb_compact.py) 的 `compact`。`segments` 列为片内方向、判据号、首状态和末状态，两端包含，`counts`、`runs` 为相应位置数和段数。`fixed` 的位序同 `PANEL`。`line,state` 在原生文件列原分通过点，在 `extract/RB*.npz` 中只列完整点。库别 `_step,_alarms` 是报警读数游程，`_ranks` 是原分通过处的排名读数。`_first,_values` 保留对照胜负变化，`joint_first,joint_values` 是三库联合。具体顺序见 [rb_extract](rb_extract.py) 的 `COUNTS,RANKS,MINIMUM,FIELDS` 和 [rb_run](rb_run.py)。
2. `spare_iso_omit` 要求 24 项原始、12 种读法、余量、等误报和单删通过。`drop_fp` 进一步要求主库删一产品后仍至少少报 1，`drop_both` 还要求至少多检 2。最不利读法另列。原始拟合、方向、规则、固定 u、连续段、完整点和逐图路线重合对照见 [panorama](results/panorama/)。同名编号文件逐份纵向拼接。`policy_sha256` 按实际动作分派，`direct_z` 是纯 z 能复现的同一分派。
3. 各库重抽运行标识为 `risk-concentration-blend-all-paired-$d`。`loc` 给出轴、方向、状态、两个单删额外标志，按轴、方向、状态升序，索引从 0 起。`expected` 是原始微小检出、误报、全部检出、含等号与严格口径的微小检出和误报、AUROC、AP、等 5% 微小召回以及归并后三项。`slots` 映射本库每产品全部原分相同的位置。`counts[slots]` 按 24 项、21 项、AP192、单独满足检出、误报、AUROC、仅误报失败和最难单项计数，`against` 保留每个对照，`mask` 保留全部 24 项同时通过的 2,000 位。KSDD2 按 AP 判断。[paired](results/paired/) 的 `minimum` 为三库最低联合胜次，`strict` 要求超过 1,000。
4. `summary-01` 在汇总固定门时报形状 (0,0) 和 (0,7) 不兼容。九条原始 c 按设计只扫断点，没有七档标准分。使用 [rb_paired.py](rb_paired.py) 核对每条信号的实际固定门数量及状态，非原始轴均保留七档。`summary-02` 生成与复验成功，未修改原始信号或引入新位置。
