# E001 · 工业报警的历史对照

2026-12-21（UTC+8） · gpu41 · Tier 3 已授权范围内的 CPU 核查。表中数据与配对计数均为 `local-measurement`，来自旧测量复算或已完成的同图重放。对适用范围的判断为 `workspace-inference`。[E001 计划](PLAN.md) · [执行锁](FALLBACK.md) · [公开下游结果](PUBLIC.md)

## 哪些历史结果可以接到本轮

工业路由的 **R1** 在 MMBench EN dev 和 POPE 的两个工作点逐题复现了 14,658 条本机 S²Prune 记录，验证了原入口和评分链。**R2** 在 OCRBench 将图补方后缩至 1008²，共 1,296 个视觉行，用 512/256 行比较 DivPrune 和 CDPruner。完整输入由 eager 的 755/1,000 升至 SDPA 的 840/1,000，CDPruner 两档仍与论文相差 170/223 分。它们只支持各自宿主、选格预算、问题和评分器内的比较。E001 的 DIV 承接本地多样性选格逻辑，公开 OCR 分数和 POPE F1 只用于追溯实现与评测风险。[R1 原路径回归](../../../industrial-visual-routing/experiments/E001-qwen-public-replay/REPORT.md) · [R2 工作点复核](../../../industrial-visual-routing/experiments/E002-qwen-ocrbench/REPORT.md) · [E008 本地基线 `uniform_grid`、`paper_orders`](../../../industrial-visual-routing/experiments/E008-native-compression-ratios/e008/baselines.py#L37)

工业路由 **E003/E004** 已用同一批工业图验证了配额、去重和后端。E003 的 U/V/N/Q 在语言入口保留 192 行，A/B/C/L 首层仍过 576 行。预算相同的两条路径所用计算和信息不同。E004 只换后端时，KSDD2 完整输入的 AUROC 增 5.83 个百分点。旧 eager 工作点检出 36/110、误报 33/894。改用 SDPA 后沿用 eager 阈值为 13/110、1/894，用 SDPA 正常分重校准则为 55/110、45/894。这组设计说明需把排序、阈值和实际报警一并追踪。[E003 工业质量](../../../industrial-visual-routing/experiments/E003-industrial-quality/REPORT.md) · [E004 后端敏感性](../../../industrial-visual-routing/experiments/E004-deployment-cost/BACKEND.md) · [校准区间](../../../industrial-visual-routing/experiments/E004-deployment-cost/results/sdpa/calibration/calibration_intervals.csv)

**E006 的 Full、AP192、P61-160510 可直接桥接到 E001 的单图全序列投影重放。** 模型固定为 Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`，BF16、SDPA、B1、单图 672² 双三次缩放、同一 Yes/No 提示与原 M-RoPE。Full 的视觉行全留（旧表名 D），AP192 与 P61 都保留 merger 后的 192/576 行，并使用品类正常库。AP192 用第 16 块的近邻异常分乘以 `0.5 + 0.5 × 首张模板相似度`，取前 K。P61 用 merger 和第 8、16、24 块的风险与集中度，在五个冻结的动作间按图选路。两者都只在语言端输入待检图。后面的无库两图问答另有一张完整参考图进入语言模型，问题和生成契约也改了。[旧 `Engine.decode`](../../../industrial-visual-routing/shared/engine.py#L411) · [旧 `Router.route`](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/online.py#L98) · [本轮 `BankRouter.route`](bank/router.py#L135) · [本轮 `policy`](bank/policy.py#L59) · [模型及上游锁](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/RUNBOOK.md#2版本和证据)

## 672² 全量旧测试按相同规则校准后，多层路由比单层多检出多少

旧判分取第一答案位的 FP32 `log_softmax`，取出 Yes 和 No 的对数概率后以 Python 浮点相减。每品类、每臂用独立正常图的升序第 ⌈0.95n⌉ 值作阈，测试分数严格大于才报警。微小组只含原图非零掩码面积低于 0.25% 的真实异常。整套校准有 11,508 张正常图、28 个品类，测试 4,891 张。按品类等权平均 AUROC 和 AP，KSDD2 只有一个品类，AP 用全部 110 张异常和 894 张正常计算。5% 是校准分位目标，测试误报率由各工作点和域偏移共同决定。以 KSDD2 为例，Full、AP192、P61 在 1,668 张正常校准图分别有 79、54、78 张严格越线。[旧分组与判分](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/REPORT.md) · [阈值原表](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/results/statistics/thresholds.csv) · [E001 全量复算](results/bank/historical_quality.csv)

| 测试库（正常校准数 / 测试数） | 视觉路径 | 微小检出 | 全部异常检出 | 正常误报 | 宏 AUROC / AP |
|---|---|---:|---:|---:|---:|
| VisA（6,932 / 2,162） | Full 576 | 287/722 | 579/1,200 | 47/962 | 76.41% / 81.00% |
| | AP192 | 299/722 | 596/1,200 | 55/962 | 77.96% / 81.82% |
| | P61-160510 | 337/722 | 646/1,200 | 33/962 | 82.61% / 85.18% |
| MVTec AD（2,908 / 1,725） | Full 576 | 73/123 | 864/1,258 | 18/467 | 90.32% / 95.34% |
| | AP192 | 69/123 | 825/1,258 | 17/467 | 89.74% / 95.20% |
| | P61-160510 | 87/123 | 895/1,258 | 7/467 | 92.14% / 96.17% |
| KSDD2（1,668 / 1,004） | Full 576 | 1/8 | 55/110 | 45/894 | 83.28% / 53.04% |
| | AP192 | 1/8 | 45/110 | 38/894 | 80.87% / 45.51% |
| | P61-160510 | 1/8 | 58/110 | 40/894 | 83.59% / 53.85% |

同图配对下，P61 相对 AP192 在 VisA 微小组挽回 66、丢 28 张，正常组新增 12 次误报、消除 34 次，净增 38 次微小检出、净少 22 次误报。MVTec AD 对应为挽回 20、丢 2 张，新增 2、消除 12 次误报。KSDD2 的微小报警换了一张，净增为零。全异常挽回 14、丢 1 张，误报新增 16、消除 14 次，AP 增 8.34 个百分点。P61 相对 Full 在 VisA、MVTec 的微小组分别挽回 73、丢 23 和挽回 17、丢 3，KSDD2 亦挽回 1、丢 1。继续保留异常与正常两个方向的变化，避免把净增当成挽回张数。[AP192 与 P61 逐图转移](results/bank/historical_pairs.csv) · [Full 与 P61 原转移表](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/results/transitions.csv)

这组差值回答的是**已见样本上，完整路由策略和各自校准工作点的联合效果**。正常库权限相同的 AP192 对照更接近“是否值得加复杂路由”，但 P61 同时改变所用层、风险与集中度、局部覆盖、分支动作和阈值，无法把差值分摊到单一组件。VisA 和 MVTec AD 提供较多微小正例，KSDD2 的 8 张只宜列计数看方向。原搜索在同一批测试图反馈上挑过动作与门限，事后的同图配对不能去掉这一择优。另如 E006 中 AN16 加参考权重变为 AP192 后，VisA 多检 22 张微小异常，但同一测试正常误报率插值到 5% 时顺序反转。插值是工作点敏感性诊断，只涉及该对方法。[P61 搜索记录](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/peak_prefix/RESULTS.md) · [E006 质量](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/REPORT.md) · [工作点插值](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/results/statistics/interpolation.csv)

历史在线证据也解释了 E001 为何同时检查廉价路线。E006 单卡 B1 的 100 图正反轮中，P61 的判分 P50 由 423.2 升至 473.1 ms（慢 11.8%），原生完整回答 P50 由 477.3 升至 526.9 ms。前者止于 Yes/No 分数回主机，后者止于完整输出。两臂分别有 200 个自然请求，均为 3 个 ID。这个同卡工作点显示三分之一的视觉行也可能提高总等待时间。E001 的末位投影和不同输出边界各用当轮配对 Full。[E006 主测原表](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/results/natural.csv) · [计时定义](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/REPORT.md)

## E001 单图重放中的分数一致性与阈值差异

重放用旧清单的 100 张测试图，VisA、MVTec AD 分别各 34 张，KSDD2 32 张。每库正负各半，只有 11 张微小异常（VisA 10、MVTec AD 1），另有 10 张预热图。按同图 ID 对照首个合格配对的正向自然请求和旧分数，Full、AP192 的 192 档、P61 的 192 档在全序列投影列合计 **300/300 分数逐值相同**。末位投影列这三臂分别有 6、6、12 张分数变化，最大绝对差约 0.125、1.27×10⁻⁷、1.34×10⁻⁷，旧同臂阈值下合计 0/300 决定翻转。旧分数能接到这批重放图，投影改法仍需保留独立读数。[清单恢复 `historical`](ivt/spec.py#L124) · [新判分 `Host.result`](ivt/model.py#L219) · [双投影与反向一致性](results/alarms/binary-agreement.csv) · [合格运行及原件入口](RUNBOOK.md)

以下三种读出各自回答不同的问题。**自然生成**接受 `Yes.`、`No.` 中的句点。在 200 组共 20,000 条自然响应记录中（含配对重复的 Full），全部生成 3 个 ID（含 EOS），按严格无点匹配会全记无效，允许一个句点后全有效，且与零阈值完全一致。**共同阈值**在各品类把旧 Full 阈值固定给候选，检查当部署保留原阈值时误报会增加多少。**旧同臂阈值**只在 Full 576、AP192 192、P61 192 三个旧配置有定义。72 行将 P61 的比较前缀从 178 缩至 67、分歧阈值从 4 缩至 2、集中度从前 48/192 行改为前 18/72 行。仅 merger 用旧正常库留一图拟合风险信号的标准化，沿用门限和动作。这两个变化都可能移动分数分布，缺旧同臂报警阈值。[输出格式复核](results/alarm_check/formats.csv) · [报警规则 `decision`](ivt/alarms.py#L21) · [旧阈值范围 `historical_cutoff`](bank/assets.py#L86) · [预算映射](bank/README.md)

| 每图保留行 · 方法 | 自然生成 微小 / 全异常 / 误报 | 共同阈值 微小 / 全异常 / 误报 | 旧同臂阈值 微小 / 全异常 / 误报 |
|---|---:|---:|---:|
| 576 · Full（P61 192 的配对） | 1 / 5 / 0 | 3 / 24 / 1 | 3 / 24 / 1 |
| 192 · AP192 | 2 / 11 / 1 | 7 / 35 / 15 | 5 / 24 / 2 |
| 192 · P61-160510 | 3 / 13 / 0 | 8 / 36 / 13 | 6 / 27 / 0 |
| 192 · 仅 merger | 1 / 11 / 0 | 6 / 32 / 13 | 缺测 |
| 72 · AP192 | 3 / 17 / 2 | 9 / 45 / 34 | 缺测 |
| 72 · P61-160510 | 3 / 19 / 1 | 10 / 45 / 31 | 缺测 |
| 72 · 仅 merger | 2 / 16 / 1 | 9 / 44 / 30 | 缺测 |

分母依次为 11 张微小、50 张异常、50 张正常，列出末位投影的正向统计。举例，P61 192 用共同阈值相对 Full 多检出 12/50，并增加 12/50 次误报，总正确仍为 73/100。沿用旧同臂阈值则多检出 3/50，少误报 1/50，总正确 77/100。在同预算 AP192 对照下，P61 的自然生成两档均净多答对 3/100，逐图重抽区间均为 [0, 7] 个百分点。仅 merger 的 192 档净多答对 1/100 [−2, 5]，72 档差 0/100 [−4, 4]。这些读数显示良好与不利方向会随阈值改变，100 张按正负均分的旧图不足以确认廉价路由的稳定增益或实际部署误报率。[分库计数](results/alarms/binary.csv) · [共同阈值配对](results/alarms/binary-pairs.csv) · [自然生成与旧同臂阈值配对](results/alarm_check/pairs.csv)

## 原分辨率证据能迁移到哪里

工业路由 E007/E008 复用同一批 VisA、MVTec AD 测试图，输入改成原图分辨率，按每图 `round(N/d)` 预算从已跑动作分数回放路由，分品类、分档、分臂独立校准。VisA 在 1/3 实际保留 624–648 行、1/8 为 234–243 行，MVTec AD 则为 208–456、78–171 行。原分辨率路径还改变了缩放、库的特征网格和动作尺度，和 E001 672² 的 192/72 两档只在名义比例上对齐。KSDD2 缺这一组原分辨率实验。[E007 原分辨率报告](../../../industrial-visual-routing/experiments/E007-native-resolution-routing/results/REPORT.md) · [E008 原始比例表](../../../industrial-visual-routing/experiments/E008-native-compression-ratios/results/curve.csv) · [E008 制表 `point`、`curve_rows`](../../../industrial-visual-routing/experiments/E008-native-compression-ratios/e008/collect.py#L247)

VisA 的 P61 原分辨率两档分别检出 350/722、356/722（误报 43/962、48/962），比原图 Full 的 309/722 高 41、47 张，原表配对区间均排除零。相对同档 AP192 的 323、341 张，差 +27 [8, 59]、+15 [−16, 41]。MVTec AD 的 P61 为 77/123、81/123，原图 Full 为 73/123。两档误报 23/467、28/467，高于原图 Full 的 18/467。相对无库 DIV，P61 的微小检出在 VisA 两档多 91 [67, 121] 和 128 [99, 158] 张，在 MVTec AD 多 5 [−2, 14] 和 16 [8, 28] 张。四个误报差的区间均含零，比较还包含有无品类正常库的差异。旧置信区间重抽校准和测试组，未校正整表多重比较，近阈浮点并列的波动另在原报告列出。该组证据支持把输入分辨率和阈值当成结果条件，无法补出 E001 固定 72 行的历史全库结果。[E008 计数与误报表](../../../industrial-visual-routing/experiments/E008-native-compression-ratios/results/curve.csv) · [E008 配对区间](../../../industrial-visual-routing/experiments/E008-native-compression-ratios/results/intervals.csv) · [区间代码 `dataset_series`](../../../industrial-visual-routing/experiments/E008-native-compression-ratios/e008/intervals.py#L51)

## 复核依据

- 以仓库 `24ad5d7e65a52ee235d3001682ae0c3bb0e5ffff` 的 [`old_scores`](bank/audit.py#L44) 核对旧原分和逐图排列，再独立逐品类排序质检，重算阈值、AUROC、AP、双向转移，并核对校准和测试实物组互斥。E006 原固定臂及报警阈值归档为 `f223ad9d2430ef4d6be8172a25ce22963d31f01d`，效率回放归档为 `d0a698f44fdf508881d122c79b4e2b2508af3b07`，原分辨率 E007/E008 归档为 `90b95d25b5bfc282080299dcdbd16354c1fedc32`。[原固定臂测试分数清单](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/results/execution.json) · [旧效率回放原分路径与校验和](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/results/execution.json)
- CPU 私有复算 `~/vtc-runs/efficient-industrial-vtc/bank/recheck-20261220T1724Z/derived/` 与[首次复算](bank/README.md#证据与状态)的三个输出逐字节一致。仅转 LF 后的入库 [`historical_quality.csv`](results/bank/historical_quality.csv) SHA-256 为 `cb1697627f95afc039a5d7ae7693bb0a14e9bd9181410571100530af5dd68fd7`，[两向比较表](results/bank/historical_pairs.csv)为 `506bf67b6599827bc791588d37cc72d88782b2f5faf6ac5e86f865542c1ad4c5`。
- E001 单图读出以仓库 `1be7b153c3721a231621f374d30c2201b5a2b2ea` 的 [`alarm_check.analyze`](ivt/alarm_check.py#L46) 所用合格原始响应为入口，经 [`load`](ivt/alarms.py#L110) 核对日志后，从响应字符串、连续分数与旧分组逐条核对分子和分母。原分辨率数字逐行对照已归档表，这次未重跑其模型或复算其区间。旧样本可继续作选格、判分与输入回归，质量外推仍缺未参与路由挑选的新批次、匹配误报工作点及任务对应的问答验证。
