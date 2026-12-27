---
experiment_id: E003
topic_id: fourier-anomaly-detection
title: 工业异常检测的弹性视觉压缩与计算分配
stage: gpu41 开发 A 和机制复核已收束，B 未打开
finding: R69 对 ag16 等权全异常召回高 3.92 点，提前调度后同场 P50 比 Full 低 11.22%，比 ag16 高 7.01%
next_step: 自主执行结束，保留简单与精简对照，跨产品效果待独立验证
---

# E003 · 工业异常检测的弹性视觉压缩与计算分配

接续 [E001 分辨率](../E001-resolution-sensitivity/README.md) 和 [E002 信号定位](../E002-signal-localization/README.md)。沿用[历史路由课题](../../../industrial-visual-routing/README.md)的实现与实测对照。2026-12-27 修订研究目标，P61、正常库、贪心及频域均可替换。保留原始对照，允许改造视觉表示、分辨率和执行阶段。

**已结束自主研究，复核 B 保持封存。** 单门双动作的 R69 在开发 A 的全异常检出上优于强简单基线 ag16，微小检出有较大不确定性。ag16 使用更小的正常库，完整请求更快。[同一批图的质量与速度取舍](REPORT.md)及[停机记录](records/DEADLINE.md)是最终依据。下方预登记中的计划与条件均不再触发执行。

[按阶段查找运行](results/registry.csv) · [最终质量与成本清单](results/GL16/candidates.csv) · [证据审计](results/closure.json)

[研究报告](REPORT.md) · [离线交互对照](results/explorer.html) · [图表索引](results/README.md) · [代码导读](IMPLEMENTATION.md) · [运行账](records/PROGRESS.md) · [重要更正与独立复核](records/CLOSE-REVIEW.md)

## 从研究问题读结果

| 问题 | 先看结果 | 再查依据 |
|---|---|---|
| 相对最强的简单方法，额外计算是否值得 | [16 个简单策略](results/figures/D120.svg) · [同场时延](results/LATENCY.md) | [比较范围](records/D120.md) · [稳定性](results/D120/sensitivity.csv) · [候选准入](records/CB01.md) |
| 正常图本身是否冗余 | [正常库消融](results/bank/README.md) · [按产品分配](results/CAPACITY.md) | [真实检索与门](results/R69/routes.csv) · [产品分配的理论和实测差距](results/figures/D141.svg) |
| 利用风险和难度应当怎样分配计算 | [选择上界](results/ADAPTIVE.md) · [压缩难度](results/DIFFICULTY.md) · [动态预算](results/BUDGET.md) | [分开改变正常和评价名额](results/D130/compact.csv) · [先判异常和先判正常](records/D112.md) · [低侧免算](records/D113.md) |
| 缺陷像素保留后模型会用吗 | [命中与传播](results/CONTENT.md) · [分层读出](results/READOUT.md) · [门的先验](results/PRIOR.md) | [原位替换](records/R111.md) · [塔前干预](results/figures/D114j.svg) · [外围交互](results/D137j/effects.csv) |
| 选点以外还有哪些方向 | [等像素和多尺度](results/MOSAIC.md) · [合并](results/PARTITION.md) · [分辨率](results/RESOLUTION.md) | [八格几何](results/figures/D108j.svg) · [同尺度换门](records/R122.md) · [gpu39 的启发与界限](records/E002-transfer.md) |
| 改注意力计算后还能继承原有质量吗 | [完整重算与同图换格](results/PACKING.md) · [数值漂移](results/D138j/drift.csv) | [实现对照](records/TA11.md) · [交叉设计](records/R144.md) · [语言层分配](records/TA12.md) |
| 哪些结果能指导下一项研究 | [全局复盘](results/GLOBAL.md) · [任务与协议](PLAN.md) | [样本隔离](SPLIT.md) · [统计](STATS.md) · [延迟验收](records/TA00.md) · [历史拒收](REJECT_AUDIT.md) |

## 研究登记与实现索引

下面保留立题时的假设和计划，包括后来被否定或未触发的分支。执行以[实际登记](results/runs.jsonl)为准。结果日期早于最终协议的，按该批冻结版本解释。

<details>
<summary>自适应、模型利用、系统测量与机制复核</summary>

- [按产品和按图选择上界](records/R95.md) · [风险能否预判换路收益](records/R98.md) · [临界区与分层计算](records/R96.md)
- [视觉塔前的选区](records/R97.md) · [真细节与重建替换](records/R97-gpu.md) · [覆盖与读出](records/D97j.md) · [第二批同场路径](records/TA02.md) · [父与进展](records/TA03-screen.md) · [单请求传输与检索](records/R94.md) · [同算法时序对照](records/TA04.md)
- [两动作上界](records/R99.md) · [多参考共识](records/R100.md) · [背景残差](records/R101.md) · [联合判决上界](records/R102o.md) · [非对称早停](records/R102.md) · [正常组交换](records/R103.md)
- [表示合并与计算分配](records/R104.md) · [分划算法与几何](PARTITION_CORE.md) · [位置、内容与阈值](records/D104j.md) · [合并对照结果](results/PARTITION.md)
- [先看全图再压缩](records/R105.md) · [逐键删除探针](DIRECTED_EVIDENCE.md) · [模型利用反例](records/D105j.md) · [正常图来源诊断](records/R106.md) · [附加样本锁](RESERVE_NORMAL.md) · [同产品来源差](records/D106.md)
- [直接命中与全局传播](results/CONTENT.md) · [九格交叉](records/R137.md) · [等幅与反向](records/R142.md) · [单调相加反例](records/D143.md) · [现有排序与误报容量](results/CAPACITY.md) · [按产品分配大库](records/D141.md) · [分配与实际收益图](results/figures/D141.svg) · [早层读出与格点](results/READOUT.md) · [同累计行数的移交](records/R139.md) · [移交的条件测速](records/TA12.md) · [方向和全部平移](records/R140.md)
- [相邻两峰](records/D107.md) · [等像素几何](records/R108.md) · [全部干预顺序的贡献](records/D108j.md)
- [让难图多用多少计算](records/R109.md) · [匹配用量](records/R109-scale.md) · [动态与固定比较](records/R109-screen.md) · [分配错配](BUDGET_SHUFFLE.md) · [边际价值](BUDGET_VALUE.md) · [固定内容与固定位置](records/R110.md) · [供体核验](records/R110-audit.md) · [缺陷格反事实](records/R111.md) · [信息在视觉塔内的传播](records/R114.md) · [残差方向与表征](records/R115.md) · [一次性复核条件](records/CB01.md)
- [保留正常分布的条件替代](records/D116.md) · [在继续计算的图上逐层定界](records/D117.md) · [双峰是否已在短前缀](records/D118.md) · [两种正常来源](records/D119.md) · [哪一个是最强简单基线](records/D120.md) · [联合单调边界](records/D121.md)
- [降低尺度与重建参考](records/R122.md) · [结果与换门反例](results/RESOLUTION.md) · [同图真实预算](records/R123.md) · [同场计时](records/TA06.md)
- [宏排序按路由分解](records/D124.md) · [正常均移检验](records/D125.md) · [同图差异图](results/figures/D125.svg) · [动态预算的证据](results/BUDGET.md) · [分支重标上界](records/D127.md) · [无标签赔率](records/D128.md) · [判分和改行的区别](results/PRIOR.md)
- [前缀覆盖与压缩难度](records/D129.md) · [分开校准和查询](records/D130.md) · [分派上界与实测](results/DIFFICULTY.md)
- [通用视觉塔掩码](records/R126.md) · [三种执行方式](MASK_REUSE.md) · [同优化对照](records/TA10.md) · [打包局部窗口](records/R138.md) · [打包与复用](records/TA11.md) · [同图分开替换位置和特征](records/R144.md)

</details>

<details>
<summary>实验设计、历史对照与早期删减</summary>

- 先读[实验计划与 gpu41 调度规则](PLAN.md)，再读[每轮决策与恢复](ROUND.md)。[发散参考](BRAINSTORM.md)仅供启发。
- [运行证据与断点](records/PROGRESS.md) · [小批验真](records/R00bc.md) · [首轮机制](records/R01.md)
- [批次与决策](records/B01.md) · [样本与分区](SPLIT.md) · [最简选择器](MINIMAL.md) · [统计口径](STATS.md) · [参考图缩减](REFS.md)
- [支持库覆盖与留一反例](results/bank/README.md) · [分流与偏移](records/R02.md) · [减库对照](records/R03.md) · [速度口径](records/T00.md)
- [按剩余证据更新](records/R04.md) · [动作拆除](records/R05.md) · [选格到报警](records/IMPACT.md) · [复核与修正](records/AUDIT.md)
- [合并分支](records/R06.md) · [门与动作错配](records/R07.md) · [分数偏移](records/R08.md) · [校准和读出分离](records/C08.md)
- [中层缩库](records/R09.md) · [轻量参照](records/R10.md) · [共享取数](records/Q09.md) · [提前确定分派](records/U09.md) · [复核边界](records/R09R10-review.md)
- [两侧动作简化](records/R11.md) · [匹配分支误报数](records/C11.md) · [正常记忆和已选格的联合距离](records/R12.md) · [随机小库身份复查](records/R13.md)
- [分派与选格缩库](records/R14.md) · [动作交叉](records/R15.md) · [读出错配](records/N16.md) · [删背景均值](records/R17.md) · [合并删减](records/R18.md)
- [分段早退](records/U09-gpu.md) · [简化方案现场核验](records/R19.md) · [缩图和锚点时延](records/T01.md)
- [补查两格的上下界](records/D20.md) · [主机和 GPU 实现](records/U20.md) · [分别改变高低侧动作库](records/R21.md)
- [行级压缩](records/R22.md) · [跨图交换选集](records/R23.md) · [按位置建正常参考](records/R24.md) · [覆盖质量与计数](records/R25.md) · [高侧重排](records/R26.md)
- [低侧最近邻及原型](records/R27.md) · [邻域与远处参照](records/R28.md) · [补查上界](records/D29.md) · [删中层与动作的交互](records/R30.md) · [二次补查](records/U31.md)
- [跨层空间对应](records/R32.md) · [低侧的正常参照和已选格](records/R33.md) · [低侧正常尾部](records/D05c.md) · [两次可删能否合并](records/R34.md)

</details>

<details>
<summary>参考库压缩、分支和检索的交叉验证</summary>

- [分散侧去留](records/R35.md) · [共同方向](records/R36.md) · [局部形状的正常模板](records/R37.md) · [检索与拟合交换](records/R38.md)
- [典型行真实请求](records/R39.md) · [三动作真实请求](records/R40.md) · [分支置换](records/R41.md) · [同图匹配](records/R42.md)
- [等量扰动](records/R43.md) · [分支均移](records/D44.md) · [随查询选图](records/R45.md) · [残差分解](records/R46.md)
- [锁双峰交叉](records/R47.md) · [选图与四角同源](records/R48.md) · [主机与设备供给](records/D49.md) · [分散支与删层](records/R50.md)
- [分层错开](records/R51.md) · [真实双层读取](records/R52.md) · [同格越线](records/R53.md) · [逐张删中层供体](records/D54.md)
- [同图邻居](records/R55.md) · [同量缩减通道](records/R56.md) · [冻结距离秩](records/R57.md) · [双删](records/D58.md)
- [高侧同图伙伴](records/R59.md) · [仿射折算](records/R60.md) · [单删重拟合分解](records/D61.md) · [跨层格内错位](records/R62.md)
- [高阶删除](records/D63.md) · [双峰等权门](records/R64.md) · [支持离散度](records/D65.md) · [截断与参考库](records/R66.md)
- [全图需求降幅](records/R67.md) · [累计残差方向](records/R68.md) · [单截断典型行实测](records/R69.md)
- [缩库与分散侧](records/R70.md) · [十邻居与残差方向筛图](records/R71.md) · [低侧正常分数复验](records/D72.md)
- [方向投影](records/R73.md) · [等量逐行筛选](records/R74.md) · [原邻居可见上限](records/D75.md)
- [已选格影响范围](records/R76.md) · [同票改变覆盖](records/D77.md) · [层间平移](records/R78.md)
- [全行低精度方向](records/R79.md) · [互补行与替补误差](records/D81.md) · [格间插值](records/R82.md)
- [共享八位库](records/R80.md) · [只交换首次分歧](records/R83.md) · [仅在提名两格查缺层](records/R84.md)
- [跨库预测报警翻转](records/D85.md) · [边缘同值](records/D86.md) · [缩库与补查交叉](records/R87.md)
- [真实两格查询](records/R88.md) · [换格空间分布](records/D89.md) · [支持名额对照](records/R90.md)

</details>

<details>
<summary>时延验收调整与原始记录</summary>

- [首位原始分数核验](records/R91.md) · [瞬时读数核对](records/D92.md) · [新计时验收](records/TA00.md)
- [设备拒收口径](HEALTH.md) · [连续组失效与备选间隔](records/T-cadence.md) · [同场计时与重新选尺度](records/TC00.md) · [拒收复核](REJECT_AUDIT.md)

</details>

## 执行与证据边界

2026-12-26 在 gpu41 进入 Tier 3。分支 `codex/e003-recursive-routing`，独立工作树 `~/VTC-Research-fad-e003`。原始模型、数据和环境复用。已按 135 个原始张量哈希恢复正常参考并通过留一标定。资源 `ready`，执行里程碑 `small-scale-eval-done`，[已完成的开发评估与反例](results/DEVELOPMENT.md)可循各自的验收记录回查。[小库复查](results/bank/README.md)与双动作联合删减均完成开发评估，运行状态为 `passed`。[两格补查](results/U20/routes.csv)和[第二次补查](results/U31/routes.csv)全量验真通过。[单截断典型行的实际请求](results/R69/routes.csv)核对两个门各自的分派与读出，质量仍限 A。连续计时共 8 次因设备告警记录为 `failed`，唯一通过的 T00c 仅供独立正常选尺度，ag 和 merger-only 均固定为 616²，前者只可作邻近点。间歇负载重新选择时八张卡均触发告警，[全部拒收记录](results/timing_rejections/attempts.csv)已复核。两种原负载均无正式速度结论。2026-12-27 起[完整配对作为测速主结果](records/TA00.md)，单次告警保留，请求对排除分析另列。[TA00](results/TA00/passes.csv) 后完成四轮候选筛选与独立的实现对照。TA11 窗口打包对三条路径节时，但不能共同守质量。TA12 少四分之一累计视觉行，仅省约 4% 端到端时间。 [首分、计时及历史失败](results/LATENCY.md)均有登记。B 保持封存。E002 在 gpu39 的工作已通过 GitHub 核对指定提交，独立保留。
