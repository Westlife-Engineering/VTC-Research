# P29c　从全量交集到配对比较

Tier 3，gpu41 CPU。输入为 [P29 已签收的全轴与复读](../three_actions/PLAN.md)，共 117 个 H 和 CP 组合。先锁定[提取与支配](PLAN.md)，看到集合规模后锁定[回看](REPLAY.md)。从 E006 目录在独立 tmux 运行。首次建立各层去掉 `--verify`。用本地 g++ 编译 `skyline.cpp`，临时库在退出时释放。

```bash
set -e
source runtime.sh
cd "$E6/extension/tri_frontier"
frontier_check() { "$PY" -B -u ../operations/control.py run "$@"; }
for step in extract skyline profile replay stats
do
  frontier_check "test_tf_$step.py"
done
frontier_check tf_extract.py --workers 5 --verify
frontier_check tf_skyline.py --verify
frontier_check tf_profile.py --verify
frontier_check tf_replay.py VisA --workers 10 --verify
frontier_check tf_replay.py MVTec --workers 8 --verify
frontier_check tf_replay.py KSDD2 --workers 4 --verify
frontier_check tf_stats.py --verify
frontier_check tf_individual.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```

## 目录与对应

原始文件在 `$R/extension/tri_frontier` 及 `$R/runs`。先取每层 `accepted.json` 的摘要，再读相应分片。`results` 下大小超过单表目标的按 `part-001.csv` 等拆分，按编号拼接，均带表头。所有数组位置从 0 起。

- `extract/Hxx-CPyy.npz` 只收 P29 同一配置三库通过完整交集的状态。每行含 row（端点三元组）、side（0 为集中侧用 U，1 为分散侧用 U）、state（按 CP 断点递增，从 0 开始）、left、right（实数门限区间左开右闭）、H 及 U 图数、实际动作数、指派编码 code、交集和简化比较。U 是 H 内一侧的动作，B 是另一侧，H 外为 L。W2 与 W2B 分别把 B 或 U 改回 L，GU 与 GB 将 H 内统一成 U 或 B。`full_all` 要求再赢 GU、GB、W2。`over_W2B` 仅对这 2,347 个状态有测量，其他存 −1。`drop_both` 要求 27 次产品单删均多检至少 2 且少报至少 1。`drop_four` 还要赢四种简化。`control` 与 `single_factor` 沿用 P29 端点标签。
- 逐库 `_counts` 为微小检出、正常误报、全部异常检出、归并至 1/8 后含同分的微小与误报、归并后严格大于的微小与误报。`_rank` 为宏 AUROC、宏 AP、等 5% 误报的微小召回及归并后的对应三项。两主库的 `_min` 是对称地逐一删除产品后，微小净增、少报、宏 AUROC 差各自最小值。同一产品未必同时最弱。主库两项检出与误报以张计，KSDD2 的主判据为全异常 AP。
- `maxima/positions.npz` 按签收中 `config.order` 给出各块起始序号和总行数。各组的 `ix` 是排序后的全域位置，`comparisons` 的四列为同七项读数的代表序号、四项报警的支配者、同四项报警条件下的支配者、七向支配者。后三列负值表示没有相应支配者。将误报数取负，三库排序乘 $10^{12}$ 后舍入为整数。逐个核验每个支配者的有效性，同时核验保留代表间互不支配。`maxima.csv` 的每列极值独立取得。
- `membership.csv` 将各组的报警和七向前沿映射到位号。`selections` 的 membership 是对应位掩码。ordinal 是提取层位置。`first/last` 是同方向整段通过完整交集的首末 state，`before/after` 是左右剩余状态数，`radius` 取小。`start/end` 是该段实值边界，`t` 取当前状态的实值中点。H 为第一层风险触发张数。U、B 为第二层分流张数。`replay/paths.npz` 中 mapping 从标签到去重指派，unique 为每组首标签下标。instructions 每行按原签收 order（每库先校准再测试）列出 16,399 张图的端点编号，对应 `design.inputs.endpoints`，stops 为各段累计长度。指派签名 `86a8a20898955af5d544eaa3428fd5da0537bca15279b82b898b78e8e20579d0`。
- 原始和重抽数据分别由 `$R/control/tri-frontier-raw-<库>-id`、`tri-frontier-paired-<库>-id` 定位。重放协议 `93528d74c884f8d6366760d03c6507cbbe470583c75b3ed5ad5da9b28799a5c6`。每库 `readout.npz` 的 slots 将标签映到当库分数列，cal/test 为图×列，cuts 为产品×列。quality 按上述 7+6 排列。首 24 列固定对照。在 `scores` 中每个保留列对应该库校准和测试分数的共同签名。`paired` 下批次按目录号给出首列，`draws.npy` 各轴依次为六项指标、原样与 2,000 次配对重抽、列。指标为微小检出、误报、全部异常检出、宏 AUROC、宏 AP、等误报微小召回。抽样单位为产品内的整组，种子 42，正常校准与测试各自重抽。每次都重算每个产品的报警阈值。
- `combined` 对齐三库。`paired/<库>` 保留各压缩对照的胜出次数，`comparison.csv` 与 `ties.csv` 为各组选拔结果及所有并列标签。`best24` 要求在同一次重抽中胜过 24 个对照，`best21` 额外排除 DINO192、PC_MAP_1、PC_MAP_5。主库的 `only_fp` 为微小和 AUROC 过，误报未过。`individual` 是对既有对照计数的补充汇总，取每库每个对照**各自**的胜出次数后再取最小。没有更改逐库判据。`leader_omissions.csv` 给出并列最高标签各产品及去掉该产品后的余量。表中频次均除以 2,000，三库取最小，不相乘。
