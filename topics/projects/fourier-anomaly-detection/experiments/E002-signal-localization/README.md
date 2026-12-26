---
experiment_id: E002
topic_id: fourier-anomaly-detection
title: 哪些频域方法能定位工业微小缺陷？
stage: gpu41 P0–P3、gpu39 迁移与跨产品复核完成
finding: M 档固定双窗在旧 P3 仅白化胜梯度，在新 C 仅倍频胜空间残差。未证实优于全部低成本方法或能改善模型报警。
next_step: 停止本批机制搜索。保留简单对照，后续优先评估模型在同预算下缺少的证据
---

# 哪些频域方法能定位工业微小缺陷？

**[全局判断](VALUE.md)** · **[跨产品复核](TRANSFER.md)** · **[离线交互表](results/value-review.html)** · [全部结果](results/README.md) · [新机制前的审查](value/README.md)

**建议停止在这批图上调参。** 两次冻结复核各有一项固定双窗比较通过，尚无充分证据支持跨产品的默认方案。强度、色度、白化和空间关系都保留为对照。若目标改成帮助模型，应先证明同样两窗内，信号能减少下游错误并值得额外耗时。

## 新产品上改变了哪些判断

Real-IAD 另 27 个产品先按 12、6、9 类分为开发、筛查和复核。末组与 VisA 12 类各占一半权重。C 主比较含 1,094 张微小图，另有 MVTec AD、KSDD2 压力检查。四档独立运行，M 档固定双窗正式比较两项，保留四项校正。

| 问题 | 结果及边界 |
|---|---|
| 哪项通过 | 倍频 Harmonic 对非局部空间残差 Q19 的覆盖差 +6.22 [+1.09, +11.49] 个百分点。对曲率、错位相位的普通区间仍含零。相对曲率的单图 P50 多约 8–10 ms。 |
| 旧结论能否推广 | 白化 Q11 对梯度 Q01 为 +4.04 [−0.03, +8.51] 点。Real-IAD 为 +15.94，VisA 为 −7.85，未通过。旧 P3 的结论仅适用于原样本和对照。 |
| 是否继续修白化 | 在 A0 开发组，把白化高响应但未覆盖的 36 个域全部无损找回，乐观估计为 29.66%，仍低于现有色度的 31.00%。不再沿此子集调规则。 |
| 互补能否转成净收益 | 旧开发 32 项实算双窗融合中只有 7 项按原权重超过较强单法。与 E001 对账可见两法各自覆盖对方遗漏的域。替换模型第二窗能否减少错误仍未验证。 |

[筛重](transfer/OVERLAP.md) · [跨产品分组和停止](transfer/DESIGN.md) · [正式比较](results/transfer/primary.csv) · [全部迁移表](results/transfer/README.md) · [模型遗漏与方法比较](results/value/README.md) · [复核命令](value/RUNBOOK.md)

## 旧 P3 的确认边界

算子读取指定分辨率的整张图。两个不重叠的方窗合计最多覆盖原图的 10%，用于[评价定位](PLAN.md#window)。在两库七类的互斥组复核中，M 档幅谱白化 Q11 相对梯度 Q01 的微小区域覆盖从 18.70% 提到 25.78%，差值的 95% 同时区间为 [+0.08, +14.51] 个百分点。增益主要来自 MVTec AD 2 新类。强制开窗的等权完全漏窗率仍为 67.99%（原始计数 265/383 张）。

按需开窗时，M 档 Q11 相对 Q01 的覆盖差点估计为 −1.30 个百分点，[普通 95% 区间](results/P3/tables/paired_metrics.csv.gz)为 [−3.34, +0.64]。去掉仅有四个微小组的 [Walnuts](results/P3/weak_class_sensitivity.csv) 后变为 +0.32 个百分点。差值方向不稳定。

## gpu39 的首批开发研究

[2080 Ti 复现与核验](GPU39.md) · [首批离线交互表](results/gpu39.html) · [复算命令](redistribution/RUNBOOK.md)

原精度、四档分别取样、16 张正常参考与整类像素评分在 2080 Ti 上通过核验。复用 P2b 的 926 张查询，微小缺陷涉及 388 张图、212 组、784 个区域。保留原 P3 结论，未用确认图筛选或复测方法。

| 问题 | 开发观察 |
|---|---|
| [局部低频、条件正常谱与同图背景](REDISTRIBUTION.md) | 三个主方法四档均未通过全部对照。平均背景胜率提高时，响应最高处的缺陷召回和双窗覆盖仍可能下降。 |
| [倍频相位和正常变化](HARMONICS.md) | 三个主方法在四档对同权限最强对照的覆盖差区间上界都低于零。单图倍频在两库方向相反。 |
| [固定热点改选窗](AGGREGATION.md) | 幅谱白化上的局部择峰、行列扣除共八项均未通过。原尺寸梯度择峰的优势集中在一个场景。 |
| [同分和双窗几何](TIES.md) | 将同分选择按均匀次序取期望，六个主方法四档仍为 0/24 通过。M 档幅谱白化联合选窗的主要缺口来自响应与选窗目标。 |
| [同一场景换光照](ILLUMINATION.md) | 在 MVTec AD 2 上，40 个方法与档位组合中有 30 个在非标准光下同时出现正常误开增加、微小图开窗增加、固定覆盖下降。 |

## gpu41 的主实验与扩展

[综合分析](EXPLORATION.md) · [原 P0–P3 报告](REPORT.md) · [主实验交互表](results/explore.html) · [八项开发研究交互表](results/frequency-study.html) · [交接原文](HANDOFF.md) · [迁移前评估](MIGRATION.md)

原报告保留首轮封存时的结尾。后续扩展与 E001 最终对照见下表。

| 阅读问题 | 记录 |
|---|---|
| 四档图怎样构造，如何锁定样本和方法 | [原计划](PLAN.md) · [接入与数值验收](P0-P1.md) · [实际尺寸](results/geometry.csv) |
| 单图、参考与机制对照如何实现 | [频谱与空间滤波](SPECTRAL.md) · [邻域、周期与参考算子](RELATIONAL.md) · [机制与敏感性](results/DIAGNOSTICS.md) |
| 对手如何选择，哪些比较通过 | [开发排名](results/P2b/rankings.csv) · [确认锁](results/P3/lock-summary.json) · [统计规则](STATISTICS.md) · [逐项判定](results/P3/comparisons.csv) |
| 开发、复核与 E001 的证据范围 | [四档开发曲线](results/DEVELOPMENT.md) · [冻结复核](results/P3/DETAILS.md) · [对接规则](CROSS.md) · [早期交叉表](results/CROSS-RESULTS.md) · [E001 最终对照](LATE-CROSS.md) |
| 复杂分解与自适应选带是否值得 | [原定扩展](EXTENSION.md) · [多位置和选带](FREQUENCY.md) · [筛分与余组复核](SIFTING.md) |
| 正常频谱与空间对应怎样分开 | [方向与协方差](MECHANISM.md) · [轮换、搜索和相位交叉项](BINDING.md) · [对应关系图](results/binding-decomposition.svg) |
| 位置、整图读数与模型分数格各有什么影响 | [分散度](DISPERSION.md) · [模型后处理](POSTMAP.md) · [同格频率重排](REGRID.md) |
| 如何在 gpu41 验证这次运行 | [复算说明](RUNBOOK.md) · [证据指纹](results/evidence.json) · [Run 记录](results/runs/20261225T171514Z-gpu41-910d0a9139ff494993a56ba1e2add09c.json) |

[补充 Run、命令、证据与纠错](ADDITIONAL-RUNS.md) · [登记索引](results/runs) · [实验索引](../README.md)

2026-12-27 · 两机执行时资源 ready · 执行 bounded-repro-verified · 最近运行 passed。gpu41 验证 P0–P3，gpu39 验证迁移、五项开发研究及独立的跨产品流程。跨产品批次按原门槛停止，后续 CPU 分析不增加确认项。历史暴露见各报告。
