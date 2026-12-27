---
topic_id: fourier-anomaly-detection
title: Fourier Anomaly Detection
category: project
status: active
execution_milestone: bounded-repro-verified
started: '2026-12-25'
updated: '2026-12-27'
next_step: E002 跨产品复核与 E003 开发已收束。保留各自对照，后续使用未参与选择的产品独立验证。
---

# 状态

## E003 已完成开发评估

2026-12-27 · gpu41 自主执行已结束。[实验入口](experiments/E003-recursive-routing/README.md) · [研究报告](experiments/E003-recursive-routing/REPORT.md) · [同场对照](experiments/E003-recursive-routing/results/explorer.html) · [全局复盘](experiments/E003-recursive-routing/results/GLOBAL.md) · [停机核验](experiments/E003-recursive-routing/records/DEADLINE.md)

**保留 R69 和 ag16 两个对照。** 在 Qwen2.5-VL-7B 逐图首步判断上，R69 保留正常支持图、将中层每个 2×2 格缩为一个典型行，按两峰之和分配一种选择动作。在[预定 16 种简单法](experiments/E003-recursive-routing/records/D120.md)中，ag16 的两库等权微小召回点估计最高。[固定该对手](experiments/E003-recursive-routing/results/D120/sensitivity.csv)，R69 的全异常召回等权高 3.92 [1.94, 5.97] 个百分点，微小高 3.56 [−2.49, 8.91] 点，误报率差 −2.02 [−2.79, 0.75] 点。后两者的区间跨零。均为 2,381 张开发 A 的 local-measurement。预先搬库与检索保持原读出，[TA07](experiments/E003-recursive-routing/results/STA07/ratios.csv) 同场 P50 相对 Full 和 P61 低 11.22% 和 20.74%，相对 ag16 高 7.01%，对 R69 只省 3.72%。未满足直接父的独立进展条件。只凭相对历史基准的节时不能入围。

**公共计算与分层计算。** [同卡的实现对照](experiments/E003-recursive-routing/results/LATENCY.md)中，TA10 在 11 和 Full 两路复用边界与掩码，各省 55.10、56.55 ms。TA11 对同场已复用版，局部窗口打包让三路各省 80.24–80.99 ms，但 [11 两库的误报分别增加 9、4 张](experiments/E003-recursive-routing/results/PACKING.md)。这两场的节时不能相加。TA12 在第 21 层撤出视觉行，11 和 ag16 对自己的父方法守住开发质量点差，完整 P50 分别只下降 3.57%、3.94%。

**复核决定。** 正式候选均未通过 [A 的联合筛选](experiments/E003-recursive-routing/results/LATENCY.md)。[B](experiments/E003-recursive-routing/records/CB01.md) 未打开，不动用留出组解释开发结果。系统机制计时与候选晋级分开。保留[可修复上限](experiments/E003-recursive-routing/results/DIFFICULTY.md)、[误报与分工](experiments/E003-recursive-routing/results/CAPACITY.md)及[模型利用反例](experiments/E003-recursive-routing/results/CONTENT.md)。未来最有判别力的是在未参与选择的产品和成像条件下，事先预测额外计算会纠正哪些错误，独立核对误报与端到端节时。现无续跑任务。

本专题层级的有界复现里程碑延续 E001、E002。E003 仅为 `small-scale-eval-done`，资源在运行时为 `ready`，最后一次任务为 `passed`。运行登记含失败与未完成，R142 初次全量缺退出码，隔离后仅用 R142a。证据由[阶段索引](experiments/E003-recursive-routing/results/registry.csv)与[终检](experiments/E003-recursive-routing/results/closure.json)定位。

## E001 与 E002 的独立结论

- **E001 保留中档 M。** 固定 M 档正常参考和第 16 块，确认集两库等权的微小图召回率为 26.29%，正常误报率为 8.02%。升至 H 在 MVTec AD 2 新类别与 Real-IAD 同类新工件上效果相反。H 相对同网格放大对照 U 的像素 AP 高 1.17 个百分点，微小图召回未可靠提高。暂不统一升档，也不能承诺低档不劣。[结论与边界](FINDINGS.md) · [报告](experiments/E001-resolution-sensitivity/REPORT.md) · [证据](experiments/E001-resolution-sensitivity/results/README.md)
- **E002 旧 P3 保留 M 档白化对梯度的结果。** 固定双窗名义总面积 10%，每个微小区域至少一半入窗计覆盖。八项中仅 Q11 对 Q01 通过，覆盖高 7.08 个百分点，95% 同时区间为 [+0.08, +14.51]。Real-IAD 完全漏窗反而高 1.13 点。按需开窗 0/8 通过。固定窗覆盖不能代替 E001 的图级报警。[八项复核](experiments/E002-signal-localization/results/P3/DETAILS.md) · [开发全表](experiments/E002-signal-localization/results/DEVELOPMENT.md)
- **E002 新 C 只确认 M 档倍频对空间残差的优势。** 新的 Real-IAD 9 个产品和 VisA 12 类各库等权，1,094 张微小图。预留四项，实际比较两项，仍按四项校正。倍频对 Q19 高 6.22 点 [+1.09, +11.49]，对更便宜的曲率只高 1.72 点，普通区间含零。Q11 对 Q01 高 4.04 点 [−0.03, +8.51]，两库反向，未通过。固定产品上的确认不能保证迁移到新产品。[跨产品报告](experiments/E002-signal-localization/TRANSFER.md) · [判定表](experiments/E002-signal-localization/results/transfer/primary.csv)

**E002 已收束。** gpu39 在 2080 Ti 上完成原精度、四档分辨率与参考配置的核验，并完成独立产品划分下的跨产品复核。旧 P3 与新 C 各支持一项限定的固定双窗比较。保留简单信号和几何对照，停止在本批样本上筛选频域变体。后续若检验对模型的价值，应使用未参与选择的产品，在相同预算下统计下游判定的净改对与成本。[2080 Ti 核验](experiments/E002-signal-localization/GPU39.md) · [全局判断](experiments/E002-signal-localization/VALUE.md) · [与 E003 的迁移边界](experiments/E003-recursive-routing/records/E002-transfer.md)

E001 按图计报警，E002 按区域计半覆盖。两项实验的有界复现限于锁定协议，部分样本已有项目内历史暴露。gpu41 和 gpu39 对应批次已结束，运行时资源为 `ready`，最近运行 `passed`。

## 决策历史

- 2026-12-25 完成[频域调研](literature/LITERATURE.md)和[分辨率核查](literature/RESOLUTION-REVIEW.md)，当时处于静态准备阶段，先审阅 [E001](experiments/E001-resolution-sensitivity/PLAN.md) 的样本与档位设计，暂缓方法筛选。
- 2026-12-25 E001 在 P0 后按指示暂停，获准继续后完成流程检查和[三类首轮](experiments/E001-resolution-sensitivity/P2a.md)。
- 2026-12-26 E001 在[七类开发](experiments/E001-resolution-sensitivity/P2b.md)锁定 M，随后完成留出确认，按协议停止。P2b 短答计时及以后只在 0 号卡运行，CPU 读出并发经等值核验。[执行记录](experiments/E001-resolution-sensitivity/DIAGNOSTICS.md)
- 2026-12-26 按 [E002 定稿](experiments/E002-signal-localization/PLAN.md) 在 gpu41 完成四档独立开发和冻结复核。未在确认数据上重新挑选参数或对手。
- 2026-12-26 在完成[补充研究](experiments/E002-signal-localization/ADDITIONAL-RUNS.md)后结束 gpu41 批次，剩余问题交接到 2080 Ti。
- 2026-12-26 按[接手记录](experiments/README.md#gpu39)从已合并的 main 分出独立工作树。完成[局部频谱](experiments/E002-signal-localization/REDISTRIBUTION.md)、[相位与正常变化](experiments/E002-signal-localization/HARMONICS.md)、[选窗聚合](experiments/E002-signal-localization/AGGREGATION.md)、[同分与几何](experiments/E002-signal-localization/TIES.md)、[同场景光照](experiments/E002-signal-localization/ILLUMINATION.md)五项研究，保留反例和未通过结果。
- 2026-12-26 按[预设分组](experiments/E002-signal-localization/transfer/DESIGN.md)完成跨产品主判定。开发 A2 的 RingPhase 未晋级。B 后未新增候选。C 两项正式比较通过一项，MVTec AD 和 KSDD2 只作压力检查。没有改变对手、统计或停止规则。
- 2026-12-27 完成[跨产品计时与核验](experiments/E002-signal-localization/transfer/RUNBOOK.md)，单独执行[全局综合分析](experiments/E002-signal-localization/VALUE.md)。旧 P3、P2b、A、B、C 均不再作为新方案的独立验证集。

### 2026-12-26 至 27 日 E003 的前期判断

以下是截至 TA03 的开发选择过程，以本页顶部及[最终报告](experiments/E003-recursive-routing/REPORT.md)为准。

**[E003 工业异常检测的弹性视觉压缩与计算分配](experiments/E003-recursive-routing/README.md)** 已在 gpu41 独立工作树进入 Tier 3，限开发 A。[全开发组回归](experiments/E003-recursive-routing/records/PROGRESS.md)核对 36,663 项历史分数，最大绝对差为零。[开发证据](experiments/E003-recursive-routing/results/DEVELOPMENT.md)支持继续验证单门双动作和保留分散侧的单轨三动作。交换同产品内的选格坐标后，两库微小召回下降 12.06 与 15.00 个百分点。2026-12-27 [修订目标](experiments/E003-recursive-routing/PLAN.md)，从[全局复盘](experiments/E003-recursive-routing/results/GLOBAL.md)选择研究问题。P61 与固定预算保留作基线，允许放弃贪心、正常库甚至选点范式。

[正常库缩减](experiments/E003-recursive-routing/results/bank/README.md)在保留原有支持图、每格只留一个典型中层行并重新拟合时，两种 LF/UB 版本守住原 P61 六项质量点差。使用 J 的历史对照还改变了门，不能将差异单独归因于高侧动作。范围仅限本批开发点估计。另有[两格补查](experiments/E003-recursive-routing/results/U20/routes.csv)在 12,221 张图逐项复现对应完整检索。[典型行实际复核](experiments/E003-recursive-routing/results/R39/routes.csv)的中层参考行对减少 75%，总库上传字节减少 60.81%。[真实删层](experiments/E003-recursive-routing/results/R52/routes.csv)核验通过。[组合删除](experiments/E003-recursive-routing/results/D63/summary.csv)表明单删及双删均无改派仍可能遇到高阶反例。[典型行与单截断](experiments/E003-recursive-routing/results/R69/routes.csv)组合在线核对通过。[再次补查](experiments/E003-recursive-routing/results/U31/routes.csv)使完整回退从 1,238 次减到 40 次，上传不变。原 c18 低侧开发图上，事后每图分别选最优八张整图最多保住 [36.60% 的原十邻居](experiments/E003-recursive-routing/results/D75/low.csv)。优先补齐缺少邻居的格子可减少 [1,574 个零命中](experiments/E003-recursive-routing/results/D77/groups.csv)，两库总体方向误差却增加。整图八张的四种换法未同时守住误报，[全图覆盖增益](experiments/E003-recursive-routing/results/S67/quality.csv)和[相对平移分流](experiments/E003-recursive-routing/results/S78/quality.csv)也未守住 P61。[同容量按行筛选](experiments/E003-recursive-routing/results/R74x/actual.csv)使原十邻居重合从约四分之一增到近一半，计票多检出的 6 张微小缺陷全部来自未改动作的高侧。四种方案均未守住 P61。

[八位方向](experiments/E003-recursive-routing/results/S79/quality.csv)仅原通道在低侧使用时六项点差过线，删一产品不稳。[前两行](experiments/E003-recursive-routing/results/D89/bands.csv)支持方向误差更大未对应更高换格率。[整库共享](experiments/E003-recursive-routing/records/R80.md)与[首次分歧](experiments/E003-recursive-routing/records/R83.md)保留为备选，暂停扩展。[第 16 层只补查两格](experiments/E003-recursive-routing/results/S84/quality.csv)守住 P61 点差，与逐格典型行同时使用时[组合失守](experiments/E003-recursive-routing/results/S87/quality.csv)。[数值敏感性](experiments/E003-recursive-routing/results/D86/paired.csv)发现九个单端点判断受微小分差影响，保留原评分。

连续负载和固定间歇的[16 次原拒收](experiments/E003-recursive-routing/results/timing_rejections/attempts.csv)保留。研究者 2026-12-27 明确调整[端到端测速验收](experiments/E003-recursive-routing/records/TA00.md)，恢复全部空闲卡资格，完整交错请求为主，按告警成对排除为辅。[A 同卡测量](experiments/E003-recursive-routing/results/LATENCY.md)完整验收 8,000 个请求，首组 20 条路径中无同时满足 P61 质量点差和 Full 速度线者。[跨范式复盘](experiments/E003-recursive-routing/results/GLOBAL.md)后转向[选择上界与分层判分](experiments/E003-recursive-routing/results/ADAPTIVE.md)、[视觉塔前的细节分配](experiments/E003-recursive-routing/results/MOSAIC.md)。[非对称停止](experiments/E003-recursive-routing/results/ADAPTIVE.md)在已知标签的严格 AND 上界有解，26 个正常联合秩规则均没守住两库质量线。R97 中亮度残差比错位多覆盖微小缺陷，换为真细节的额外微小检出交互却为 +0.99 与 −3.33 点，两区间均跨零。[簇均值和均匀抽样](experiments/E003-recursive-routing/results/PARTITION.md)的优势在固定旧阈时反转。第二轮同卡 [TA03](experiments/E003-recursive-routing/results/STA03/ratios.csv) 中，R69 对 Full 的混合 P50 低 7.47%，仍差 10.86 ms，未触发 B。当时计划验证[单请求时序](experiments/E003-recursive-routing/records/TA04.md)、[动态预算](experiments/E003-recursive-routing/records/R109.md)及[模型是否真正用到标注格](experiments/E003-recursive-routing/records/R111.md)，按[固定截止](experiments/E003-recursive-routing/records/DEADLINE.md)收束。B 封存。
