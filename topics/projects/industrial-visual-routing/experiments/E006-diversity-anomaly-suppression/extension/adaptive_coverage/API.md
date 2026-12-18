# P32　重放全表和分散支替换

在 gpu41 的 E006 独立树运行。以下复验已签收原件，耗时命令应放入独立 tmux。首次执行去掉 `--verify`，预先完成 `arc_run.py seal`。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/adaptive_coverage"
verify_coverage() { "$PY" -B -u ../operations/control.py run "$@" --verify; }
verify_coverage arc_run.py run --workers 18
verify_coverage arc_extract.py --workers 6
verify_coverage arc_tables.py --workers 4
verify_coverage ../operations/axis_replay.py P32 seal
for d in VisA MVTec KSDD2
do
    verify_coverage ../operations/axis_replay.py P32 "$d" --workers 5
done
verify_coverage ../operations/axis_summary.py P32
verify_coverage arc_matched.py
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B ../operations/axis_charts.py P32 --verify
```

[信号 · gpu41](results/README.md#f0156)、[第二门来源](results/quantiles.csv)和[动作 · gpu41](results/README.md#f0058)按原序对应。每个 AC 包含 800 个方向，`line` 从零开始，每行的风险切点为 `joint[state]` 右闭。`cal-<库>` 与 `test-<库>` 为逐图信号，`-concentrated` 标志 CP≥u。读数原始、1/8 归并、额外余量、等 5% 误报、产品单删与子组位次按 [arc_data.py](arc_data.py) 和 [arc_extract.py](arc_extract.py) 的 PANEL 及各列顺序还原。各产品原样比较和并列 AP 用原协议。

- `$R/control/conditional-coverage-id` 定位 `$R/runs` 下的原始记录，`signals/AC*/axes.npz` 与每 64 个方向的分片给各状态与联合判定的完整游程。`$R/extension/adaptive_coverage/extract/AC*.npz` 存放重算验证的原生表，`segments` 四列是方向、PANEL 序号、首末状态（含端点）。`counts` 按方向和 PANEL 给出状态数。`line,state` 列出完整位置。单删 `drop_fp` 要求每次仍少报至少一张，`drop_both` 还要求多检至少两张。
- 每库 `conditional-coverage-all-paired-<库>-id` 的 `loc` 五列为轴、方向、状态、两种单删标志。排序先轴后方向再状态，表中 `position` 是共用零基下标。`expected` 原样依次为微小检出、误报、全部检出、含等号和严格报警下各自的微小检出与误报、AUROC、AP、等误报微小召回和后三项的归并版。`slots` 映入库内同分组，`counts[slots]` 首列为重抽时同次胜过 24 项的次数，`against[slots]` 是逐项次数，`mask[slots]` 每行 250 字节大端序组成 2,000 位的联合掩码。见 [重抽计划](REPLAY.md)。
- [全域表 · gpu41](results/README.md#dir-panorama) 的 `B_vs_L_factors` 对应同位置 B 与回退 L、`B_patterns` 枚举同位置八个 B 的通过组合。[配对表](results/paired/) 的 `panels`、`axes`、`directions` 分列原点和同分关系，`majority_intervals` 给所有连续过半段，`registered` 检查原定 11 个 t。分表按数字升序纵向拼接。原始全域先算，再单独在 1,256 个过半位置上做八种原位替换。`matched` 聚合各方向和 B，`replacements-*.csv` 为 10,048 项逐点替换。若新动作未过完整条件，保留各层是否通过，重抽留空。每个原始方向都和本身对齐并核对原位置。
- 扫描封存 `ba0603fe3b8e67e7d21c2536e22deb42ce291fd6de31cf395455ed230b7de087`，重抽 `1eab722148e1150bfaa5308b1049ff49df5b0bb65ac14c135da3addd4b1083b6`。`$R/extension/adaptive_coverage` 留有协议、抽取、汇总、同位比较、阶段日志和返回码。`matched-01` 在接口解包时失败，修正为取四个返回值后 `matched-02` 全量生成与复验均通过。
