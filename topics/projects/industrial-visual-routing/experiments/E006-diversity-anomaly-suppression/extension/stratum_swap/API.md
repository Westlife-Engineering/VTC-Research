# P21e　签收与复验

加载 E006 的运行环境并进入 `extension/stratum_swap`。所有长任务在独立 tmux 窗口执行。文件描述符的软限只作用于当前读取 P21d 证据的进程。首次创建在输入签收后先用 `ss_compute.py seal`，随后 run、出表、绘图均去掉 `--verify`。本机已有归档的复算使用以下命令。

```bash
ulimit -Sn 8192
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
run_swap_check() { "$PY" -B -u ../operations/control.py run "$@"; }
run_swap_check ss_compute.py check
run_swap_check ss_compute.py run --workers 8 --verify
run_swap_check ss_parent.py
run_swap_check ss_report.py --verify
"$PY" -B charts.py --verify
```

`$R/extension/stratum_swap/protocol.json` 锁定协议、计算源码、P21d 输入签收与方向索引。`$R/control/stratum-swap-KSDD2-id` 指向 `$R/runs/<run>`。独立复核时该目录位于 detail。顶层 accepted 绑定全部 331 个分片及原图顺序。文件逐一复算比较字节。逐图序、上游 11,186 项索引和种子说明见 [P21d](../two_sides/API.md)。

- `truth.npy` 为正常 0、微小 1、其余异常 2，`y.npy` 合并两类异常。`singleton.npy` 表示单例。`ranks.npy` 为真值内 AP192 一基同分中秩，`bands.npy` 按真值内 1、2、4、8、精确值分层。`masks.npy` 顺序为 1 档与 8 档、只换正常 / 只换异常 / 两类都换、4,096 次分配、1,004 图。True 为高档，分配 0 是原图分配。沿用前序 PCG64 子序列，同一层的两种局部置换来自同一次完整配对置换。
- `index.npy` 为 P21d 原方向索引。`prior.npy` 保存原两侧偏好、两侧逐个单删、W 的全库 AP 胜 L、胜 U 及其交集。`control.npy` 为原 P22 三库联合胜负，第三列 AP192。分片和方向表零起始，最后 CT4411 仅作附加参照。
- `pieces/000..330/metrics.npy` 依次是匹配、置换方式、分配、精度（原始和归并到最近 1/8）、方法（L、U、W）、范围（高、低、全部）、指标（AP、AUROC）。`pairs.npy` 前五轴相同，末轴为高正高负、低正低负、高正低负、低正高负的 AUROC 绝对贡献，用全库正负图对数作分母，同分计半。方法 W 为每图实际所选端点，原图回答不重标化。
- `results/aggregate.csv` 和 `draws/*.csv` 以方向数计，high 和 low 要求该档两指标两精度都符合偏好，both 为两档交集，whole 为原始和归并下 W 的全库 AP 分别超过 L 和 U，joint 为 both 且 whole。`effects.csv` 和 `responses/*.csv` 用 0 到 1，high 为 U−L，low 为 L−U，W_L、W_U 在全库中计算。interaction 为全部改变减两种单独改变再加原值，其 observed 恒为 0。正负对 highpos 和 lowpos 是正图分别在高、低档的跨档项。
- higher 是严格高于原分配的次数，tied 为绝对差在 1e−14 内，atleast 为至少相等，positive 为严格高于零，仅在随机的 4,095 次上计。q025 与 q975 为分配内经验分位，不作为独立图的区间。`support.csv` 给出每组可动规模，`parent.csv` 保存按 P21d 原始排序重新计算的五种匹配。
