# A9d · 三次初始化救回和丢失的是同一批工件吗？

2026-12-28 · gpu41 · Tier 3。CPU 补充分析预登记，设计时未读取 A9 复查预测或结果。沿用 [A9](SEED-REPLAY.md)、[冻结与判分](SEED-AUDIT.md)和 [A9b 的输入验收](SEED-UNCERTAINTY.md)。只描述当前三个初始化下同一批工件的变化，不改主判据、训练、选步或复查。

## 先锁比较

**主读数**为可见件的三道单问原生首符号全对（`singles`）。同工件同初始化的 repeat 为基准，original 为比较臂。MLP-512 和 Transformer-320 分开报告。先看固定 384 步，两个训练臂均为 3,072 件次、9,216 题次，新件臂连续见 3,072 件，重复臂把前 768 件看四遍。再看 `chosen`，每个网络、初始化、训练臂各自沿用 A9 冻结的四选一步数，可能有不同训练曝光。若选中共同的第 96 步，复用同一个物理端点。选步比较的差异可能同时来自初始化和所选步数。

沿用 [E001 的版本](../PLAN.md#gpu41-实施记录与比较约定)和训练域 B3 的 `a6_recheck`，固定 24 产品、576 件，每件一个视角。三问独立，每问待检 64 个视觉token、正常参考 16 个视觉token，无额外视觉token。按既定次序轮换 Global、DIV、Pool。可见 288 件，正常和异常件当前视角不可见各 144 件。另看这三组各自的 `vis_alarm`。可见件报警为召回，正常和不可见件报警均为误报，分母分别为各自全组。沿用原生回答严格匹配，无效回答计错且不算报警。三问全对不要求模型先报出可见才进入分母。

## 分开看净差、换人和方向

以下为预定统计口径（workspace-inference）。对每个工件按种子 42、17、2026 对齐，每次记录一对值，顺序为 repeat、original。

- `00` 与 `11` 该次没有变化，`01` 为上升（up），`10` 为下降（down）。三问全对的上升是救回，下降是丢失。两种误报的上升表示新增误报。逐种子报四格，净件数为 up 减 down，变动件数为两者之和。净差率为净件数除以该组工件数。
- 每件有上升次数 U 和下降次数 D。分别数恰好 0、1、2、3 次的工件。`changed` 数 U+D>0 的不同工件，`conflict` 数 U 和 D 都大于零的工件。两种边缘分布都会包括方向冲突。另列 `repeat_up` 和 `repeat_down`，分别要求 U≥2 且 D=0、D≥2 且 U=0。三次完全同向看 `up3` 和 `down3`。不把两次上升一次下降列为方向稳定。
- **主要看**同向至少两次且无反向的救回和丢失，各自与下面的重排期望比较。并看三次同向及冲突，避免用较小的净差推断变动少。两个网络和两种策略分列，保留复查方向相反的结果，不据此再选步或选网络。

## 产品内的重排参照

每个网络、策略、读数与子组分别计算。固定每个产品内每个种子的 00、01、10、11 件数，将成对结果在该产品的工件间独立均匀重排，各种子独立。对有 n 件的产品，令每次的四格计数为 $n_{s,ij}$。任取该产品一件，重排后的 U、D 联合概率是下式中 $x^U y^D$ 的系数。

$$
\prod_s \frac{n_{s,00}+n_{s,11}+n_{s,01}x+n_{s,10}y}{n}
$$

各事件的系数求和乘 n，再跨产品相加，得到精确期望件数，不模拟重排。超额件数为实测减期望，超额率再除以全组件数。按 A9 同一 24 产品配对有放回重抽 2,000 次，种子 20261228。每次同时累计实测、期望和分母，给超额率 2.5% 与 97.5% 分位区间。三次初始化共用同一工件，工件只计一次。仅将超额率区间下界大于零的主读数描述为在产品重抽下仍高于参照。该区间不是置换检验，不推断初始化总体方差。未校正多重比较，工件难度、机位、路由等共同因素仍可能造成重叠。结果限于当前训练域与预算。

## 运行与验收

先完成 A9 两阶段评分。把 `SELECT` 与 `RECHECK` 设为 A9 选择与复查目录的绝对路径，两个 `_SHA` 变量取验收登记的 summary.json SHA-256。在 E001 目录执行，正式命令 unverified。

```bash
source ./env.sh
A6SELECT="$LT_ROOT/scores/fit-select-20261228T070844Z-gpu41-b9e1d1ed-a373-465a-92fe-673b6a9fb7fe"
A6RECHECK="$LT_ROOT/scores/fit-recheck-20261228T073035Z-gpu41-712305d4-d25e-4cb5-b16b-370d151c2958"
OUT="$LT_ROOT/scores/seed-transitions-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 taskset -c 36-37 timeout 600 "$LT_PY" -B -m unittest discover -s tests -p 'test_seed_transitions.py' -v
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 taskset -c 36-37 timeout 600 "$LT_PY" -B -m lt.seed_transitions \
  --a6 "$A6SELECT" --a6-recheck "$A6RECHECK" --select "$SELECT" --select-sha "$SELECT_SHA" \
  --recheck "$RECHECK" --recheck-sha "$RECHECK_SHA" --out "$OUT"
```

[入口](../lt/seed_transitions.py)先独占新输出目录。验收 A6 与 A9 选择、复查摘要和冻结选择凭据，保留 A9 的训练审计与权重来源。只读所需复查端点的登记、配置、布局和预测，逐问核对工件、视角、支持、题面、位置、候选、标签与首符号。任何失配即停，不重选或加载训练样本与权重。失败目录不沿用，成功以最后写出的 summary.json 及打印的 SHA-256 为准。

- `sources.csv` 每个物理端点一行，从 run 追至 `$LT_ROOT/runs/<run>/`，保留父运行、登记、权重、配置、证据、布局和预测摘要。
- `pairs.csv` 与 A9 复查 comparisons.csv 对齐 64 行，逐种子及均值核对分母、两臂率、净差率及产品配对区间、种子范围，逐种子另核对 up、down。计数精确相等，率的容限 1e−12。均值行的四格为三个种子的平均件数。
- `transitions.csv` 为 16 行，列三种子的平均净件数和变动件数，以及各组工件的方向频数。`overlap.csv` 逐项列实测和期望件数、超额及超额率区间。所有率用 0 至 1 的比例尺度，差值保留正负号。
