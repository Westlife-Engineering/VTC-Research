# P4 公开表接口

[P4 协议](PLAN.md)定义三库各 9,087 个策略的比较、成对区间、阈值和风险分层。表内观测值及签收区间沿用原记录的 `local-measurement` 来源。公开器生成的分类计数、点估计差和事后参照系由签收数据确定，解释属于 `workspace-inference`。本文描述接口和复验范围。

## 命令

进入 E006 的 `extension/conditional`。各库的统计、效果和保留分析回执到齐后可单独生成或校验对应公开表。省略 `--dataset` 使用全部三库，并生成跨库表。

```bash
source ../../runtime.sh
cd "$E6/extension/conditional"
"$PY" -B publish_conditional.py --dataset VisA
"$PY" -B publish_conditional.py --dataset VisA --verify

"$PY" -B publish_conditional.py
"$PY" -B publish_conditional.py --verify
"$PY" -B -m unittest -v test_publish_conditional
```

生成器只使用 CPU，按 `checked_csv` 比较现有文件的字节并独占创建新文件。公开文件位于 `results/`，单个 CSV 上限为 5,000,000 字节。`--verify` 逐字节校验整套已公开的 CSV。合成测试通过临时目录里的模拟回执走完整 9,087 列，包含签收链断裂、缺失列、重复或错库键及拒绝覆盖的回归检查。上面的正式运行命令需在回执所在环境核验。

## 策略和结果键

`results/inventory.csv` 的 `arm` 是三库共用主键。223 项对照含原 219 列、P2 与 P3 见证以及 `NORMAL_LOW` 和 `NORMAL_HIGH`。8,864 条切换用 `low`、`high` 连接其固定分支。90 格坐标中的 `beta=off` 行留空 `C`。开关状态变化记作一次 `activation`。`low_added`、`high_added` 指示分支属于新增 155 项中的哪一侧。外部切换中保留参考对参考、固定低分支或固定高分支的方向组，因子数留空。

每库 CSV 位于 `results/<dataset>/`，共有以下接口。

| 文件 | 粒度与主要字段 |
| --- | --- |
| `cohort.csv` | 一行包含产品数、正常、微小异常及全部异常分母。微小异常是全部异常的子集。 |
| `comparison.csv` | 全部 9,087 项，`arm` 可关联清单。含实际微小检出、误报、总检出、宏 AUROC、宏 AP、5% FPR 插值、相对 AP192 和事后最强静态参照的点估计差、签收筛选、端点筛选及双胜。 |
| `static_references.csv` | 每库事后静态主参照和各单项无约束峰值。误报峰值一栏取最少误报。 |
| `robustness.csv` | 全部 9,087 项，保留阈值 ±10⁻⁶ 的微小检出、误报，两侧和原阈值共三点通过次数，逐产品移除通过次数，高纹理正常误报和相对 AP192 的三类双向报警转移。 |
| `endpoint_comparison.csv` | 全部 8,864 条切换，按低、高固定端点给六项指标的带符号点差和同族区间方向。另给按指标挑选的较优端点点差。 |
| `single_switches.csv` | 738 条单开关。列出变化项和有向水平、端点比较及切换策略实际分数。 |
| `nonadditivity.csv` | 7,272 条多开关。含变化项及个数、五项指标的非加性点估计与各自同时区间方向。 |
| `external_switches.csv` | 全部 854 条格外切换，保留子组、方向、端点比较及切换策略实际分数。 |
| `family_bands.csv` | 35 行。五种固定或公共参照 × 六项指标，以及非加性同族的五项指标。记录半宽、有效抽样数和带正负号的成员数。 |
| `contexts.csv` | 七种背景 × 93 项有向对照 × 五项指标，共 3,255 行。含效应区间、子背景点估计范围、符号反向计数和二阶同族区间。 |
| `risk_by_product.csv` | 每产品的 H=0 和 H=1 样本数，分别统计正常、微小、全部异常，给出两个正常极值端点的实际公式和门控回执。 |
| `partition.csv` | 全部 9,087 项的宏 AUROC 同低、同高、跨风险三项贡献，附三类配对量占比和相对 AP192 的同侧合计、跨风险差。 |
| `retention_prefix.csv` | 9,084 项可追踪策略。按 32、64、192 格前缀记录触达、保全目标格、平均保留面积及最终报警漏检。 |
| `retention_transfers.csv` | 26,812 项微小异常的双向转移。键为 `arm,comparator`。全部可追踪策略对比 AP192，切换另对比自身两个固定端点。 |
| `product_comparison.csv` | 各产品的全部 223 个对照分数、同 5% FPR 插值、相对 AP192 的点差及校准阈值。 |
| `product_summary.csv` | 每产品、策略组及变化子组的全量汇总。含分母、AP192 和静态参照筛选数、双端点通过数、各项点差的均值与范围。 |
| `family_summary.csv` | 全库整体、静态、见证、单开关、多开关和格外子组汇总。单开关细分变化水平和方向，多开关细分变动数和部件组合。覆盖转移计数以策略与微小图的组合为单位，图像可以在多个策略中计数。 |
| `source_tables.csv` | 每张签收表的 `$R` 相对路径、查询键、行数、字节数、文件与回执 SHA-256、统计回执和协议戳。 |

`results/cross_dataset.csv` 按同名策略串联三库的筛选和点差。`results/cross_summary.csv` 按同一公开分组统计每库与跨库筛选通过数，以及相对 AP192 和事后静态参照的 AP 正差数，只使用同一策略名作交集。各库的事后最强静态参照可能各异。三个数据集的结果与本轮之外的结果没有联合覆盖保证。

## 字段口径

- `primary` 为同 192 格预算的 213 条固定宿主压缩路径中的事后点估计参照。VisA、MVTec 先限制误报不高于该库 AP192，再依次最大化微小检出、宏 AUROC、宏 AP。KSDD2 依次最大化 AP、AUROC、负误报。剩余并列沿冻结清单顺序取首项。其他峰值对各自指标独立取极值。全部参照的 `posthoc` 为 1。
- `strict` 表示微小检出更多、误报不增且宏 AUROC 不降。AP192、AnomalyDINO672、P3、ST、AN 的签收筛选应用四倍浮点精度容差，`passes` 允许多九次误报且 AUROC 下降至多 0.005 加该容差。端点和事后静态参照筛选应用逐项点估计。两端的 `strict` 同时成立才记 `both_endpoints_strict=1`。静态与见证行的端点筛选留空。逐产品移除沿用签收的 AP192 规则，KSDD2 仅一个产品，此字段留空。
- 点差一律为策略减参照。误报差小于零表示误报减少。相对较优端点逐指标独立选择，误报用两端点的较小值，其他指标用较大值。`*_joint_sign` 依据已签收区间与零的关系取 +1、−1 或 0。区间方向使用完整精度判断。派生小数按 12 个有效位呈现，离散报警计数保持整数。
- `micro_at_05` 为 5% FPR 下的插值微小检出率，`micro_tp_at_05` 对应插值检出张数。宏 AUROC、宏 AP 和面积比例采用 0 到 1 的单位。
- 风险排序贡献按产品以全部正负对为分母，然后对产品等权平均。三项贡献相加为该策略的宏 AUROC。同侧贡献及跨风险变化可以同时出现，跨风险变化可能来自两分支的正常回答偏移。
- 保留面积相对于微小图的目标像素质量，`hit` 统计至少触达一格，`all_cells` 统计所有目标格都选中。`retained_but_missed` 统计 192 格选择保全了目标格但最终仍未报警。`gain` 和 `loss` 按候选与参照各自校准报警，`more/same/less` 比较候选减参照的 192 格面积差，在 ±10⁻¹⁰ 内视为相同。`gain_reference_full_missed` 计入参照本已保全目标格而被候选救回的例子。`loss_retained_but_missed` 计入候选仍保全目标格却丢失报警的例子。`D`、`PatchCore224`、`AnomalyDINO672` 没有适用的 192 格轨迹，因此覆盖表保留其余 9,084 项。
- `nonadditivity` 的每项点估计为多项切换效应减去该低端点出发的各单开关效应之和。误报的正非加性对应额外成本。`contexts` 的二阶项表达不同背景下的效应差，各背景及指标分别校正。

## 从公开表查原始签收

`source_tables.csv` 的 `vs_AP192`、`vs_AnomalyDINO672`、`vs_Z4_post_three_1_0_above`、`vs_low`、`vs_high` 与 `nonadditivity` 保存每项比较的未舍入点估计、单项区间和同时区间。`by_product`、`thresholds` 使用 `category,arm` 检索全部策略在每个产品的分数与校准，含公开产品表以外的切换策略。`statistics_receipt` 指向已签收分片及其数组清单。`risk_by_product.csv` 的门控回执给出逐图数组的正式路径和签收哈希。

公开器校验签收表的字节数、SHA-256、列集合、库名和完整键集，并交叉检查同一策略在产品、校准、总体、区间、排序分层、覆盖与报警转移表中的分母及相关量。分片检查覆盖统计回执、全部分片回执、列边界和名称摘要。正式重抽、回答、排序与逐图覆盖由原运行器及其回执保留。
