# P43 压力对照与折中边界的复验

[原序与联合读数](INDEX.md)给出输入、逐产品、重抽、校正和核验命令。先用其中的 `run_pressure` 依次执行各步骤，各命令加 `--verify` 即可核验原件。然后执行下列命令。所有长任务在 gpu41 的 tmux 内运行。

```bash
run_pressure mp_results.py --verify
run_pressure mp_frontier.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```

原读数 `observed` 的 13 项依次是微小检出、正常误报、所有检出、1/8 归并下的含等号微小检出和误报、严格微小检出和误报、AUROC、AP、等误报微小召回以及相应的三项归并读数。`productXX` 另含各自正常校准切点。主库的排序条件用宏 AUROC，KSDD2 只比较全异常 AP。

`mp_results.read()` 核对来源后返回汇总签收与 `$R/extension/mixture_pressure/summary/` 中的四组数组。`counts` 为路径 × 19 角色 × 三库 × 七种计数。末轴依次为角色同时胜过 24、W 胜角色、角色胜 W、W 同胜 24 和角色、角色同胜 24 和 W、相对角色 W 从不胜 24 到胜、从胜到不胜。`scores` 按逐图校准和测试 FP64 位模式在每个角色内部去重。`sets` 和 `point_sets` 为路径 × 13 组 × 三库的配对次数和原始通过标记。组序见 `mp_results.GATES`，均在 24 项基础上附加比较项。第 11 组从 0 起数，同次额外胜过静态 L、U、B。

- [roles · gpu41](results/README.md#f2824)、[balanced · gpu41](results/README.md#f2811) 和 [delete · gpu41](results/README.md#f2815) 按总体、分库和产品单删报告。`plus_omit`、`plus_strong` 在原始过 24 上再要求单删及强化余量，未要求过 12 种读法。[joint](results/joint.csv) 按角色组比较同次交集。[cores](results/cores.csv) 将同一区域内所有位置的 2,000 位掩码求交。
- [所有分表](results/)中的 `components-*.csv` 和 `products-*.csv` 以 ST 或另一个窗口为起点，分别用 W 替换校准、测试、双侧。交互项由双侧变化减去两种单侧变化得到。正常均值替换和超出均值变化的项另列。原始与配对均值分开。
- [代表位置 · gpu41](results/README.md#f2823)按最低保持率、三库次数之和、最早位置依次选择。一个位置展示所有 19 个角色。`t` 为所在实数区间的闭上端，可能与实验时手工记录的简单小数不同。
- [joint_counts · gpu41](results/README.md#f2818) 按动作、主比较最低次数和附加常量比较最低次数对全部 136,139 个位置计数。另列具有单删两检一报余量的数量。[joint_frontier · gpu41](results/README.md#f2819) 保留附加比较过半者、两目标上非支配者以及仅在强余量组中的非支配者的并集。非支配要求没有同时两项不低且至少一项更高的位置，同值位置保留。阈值定位见 `t_lo < t ≤ t_hi`，风险权重为 `(i,20−i−j,j)/20` 对应前三个尾均值，再减 g 倍全图均值。计算脚本、表、原始信号及上游签收的摘要列在 `$R/extension/mixture_pressure/frontier.json`。
- 所有数据保存在本机签收和可追溯分区内，无新增模型推理。每个命令的日志和退出码在 `$R/extension/mixture_pressure`。
