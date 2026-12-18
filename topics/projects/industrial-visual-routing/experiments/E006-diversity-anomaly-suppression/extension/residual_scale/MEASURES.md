# P25 指标和数组

## 三库静态

- 连续量取第一个回答位置的 Yes 减 No 对数概率。每产品按独立正常校准分数第 $\lceil0.95n\rceil$ 小取阈值，严格大于才报警。微小检出是异常检出的子集，误报为正常图中越线的张数。VisA 分母 722、962、1,200，MVTec AD 为 123、467、1,258，KSDD2 为 8、894、110，顺序均为微小、正常、全部异常。
- AUROC 和平均精度 AP 先分产品计算再等权宏平均。AP192 是一个压缩端点的名字。`micro_at_05` 表示同 5% 误报率插值的微小召回，不等同于用校准阈值数出的 `micro_tp`。VisA 和 MVTec 要求候选微小严格更多、误报不增、宏 AUROC 不降。KSDD2 主要看 AP 严格更高。同库的所有方法用同样的图和分组。
- [VisA](results/evaluation/VisA/index.csv) · [MVTec](results/evaluation/MVTec/index.csv) · [KSDD2](results/evaluation/KSDD2/index.csv) 的 `index.csv` 标明源表、切片、行数、摘要、Run 和原始签收。每个 `quality.csv` 有 302 列配置的逐臂读数，原 231 项里已含 15 个见证。`p25_new` 和 `p25_witness` 合计 86 个科学端点，覆盖五种状态的 17 个正权重和共用零点。`controls.csv` 给每端点对 24 个对照及九种报警阈值扰动的结果。跨库合取、去重和新增顺序见 `static-summary/`、[静态口径](STATIC.md)和 [rs_routes.inventory](rs_routes.py)。
- 每库的重抽保持产品与组标签组成，校准和测试分别抽取，方法间共享索引。`paired.csv` 的 `low,high` 是 2,000 次差值的分位区间，`joint_low,joint_high` 用同库同指标同族的最大中心误差控制。方向始终为候选减参考，误报以负差为改善。`transfers.csv` 给同一张图的双向转移。原始块由 [rs_assess.read_draws](rs_assess.py) 恢复为逐指标 (2,001, 302) 数组，0 为原分，其余为 seed 42 的配对重抽。

## 测试图的变化

[支持表](SUPPORT.md)分阶段留存。公开的 [all_pairs · gpu41](results/README.md#f4067) 每库给出 490 行，含额外的 85 个零点对照。[ascending · gpu41](results/README.md#f4068) 只取每档向上时的变化，`left` 为较大 λ，`right` 为较小 λ。每库对五状态共 85 条边。`order_changed` 比较完整 192 步选序，`set_changed` 比较最终集合，`score_changed` 比较首位连续分差，`text_changed` 比较完整生成文本。`alarm_gain/loss` 对所有图计越过阈值和降至阈值以下或相等，不能直接解读为净救回。正负图分列见全量支持表。`full_reply_changed` 还检查对数概率和停止原因。

[normal_drift · gpu41](results/README.md#f4073) 每库列 86 端点和 AP192。显示正常测试和正常校准的均值、离散度、中位数及两种第 95 分位差。库级统计对图等权，报警数使用逐产品阈值。完整分产品表存在 `support-v1/test-<库>/cal_test_normal.csv`。

## 有向切换

先逐条读 [五信号的全部有向轨迹](SWITCH.md)，再看 [代表点](WITNESS.md) 的重抽。通过数既有位置数，也有区间数、方向数和信号与方向组合数，不能相加。每一位置为固定信号、低端、高端和三库共享门限。两端静态及区间沿用 P23 的左开右闭规则。代表点以已见图像筛选，仅用于描述给定规则下的不确定性。校准和测试同改，禁止根据真实标签切换端点。

[剂量对](results/support/dose_pairs.csv)覆盖 18 × 18 减去零到零的 323 组有向剂量。每个非零异剂量对包含两侧各五种状态、五个信号，共 125 条线。`raw` 表示同参数过 24 项，`all12` 为报警 3 种读法和两类排序各 2 种的笛卡尔积均过。`omit27` 为逐一剔除主库任一产品仍过。`spare_iso_omit` 还要求 12 种全过且有余量、等误报率下的两库微小召回都严格胜过最强对照。[合并读数](results/support/midpoints.csv)给每个代表点的区间、观测和逐库重抽计数。独立按行核对了所有过线区间的次序、端点、计数、反向，以及另一评分实现的每库六项观测值。
