---
topic_id: fourier-anomaly-detection
title: Fourier Anomaly Detection
category: project
status: active
execution_milestone: bounded-repro-verified
started: '2026-12-25'
updated: '2026-12-27'
next_step: 停止本批机制搜索。保留中档模型与简单对照。若有独立产品和下游任务，先验证相同预算下能否净减少模型错误。
---

# 状态

2026-12-27 · **E002 跨产品复核和全局审查完成，停止本批选优。** 两批正式结果各支持一项限定的固定双窗比较。没有足够证据把其中任何一种信号设为跨产品默认方法、独立报警器或模型路由规则。[全局判断](experiments/E002-signal-localization/VALUE.md) · [交互表](experiments/E002-signal-localization/results/value-review.html) · [结论和分母](FINDINGS.md)

## 当前保留的判断

- **E001 保留中档 M。** 固定 M 档正常参考和第 16 块，确认集两库等权的微小图召回率为 26.29%，正常误报率为 8.02%。升至 H 在 MVTec AD 2 新类别与 Real-IAD 同类新工件上效果相反。H 相对同网格放大对照 U 的像素 AP 高 1.17 个百分点，微小图召回未可靠提高。暂不统一升档，也不能承诺低档不劣。[报告](experiments/E001-resolution-sensitivity/REPORT.md) · [证据](experiments/E001-resolution-sensitivity/results/README.md)
- **E002 旧 P3 保留 M 档白化对梯度的结果。** 固定双窗名义总面积 10%，每个微小区域至少一半入窗计覆盖。八项中仅 Q11 对 Q01 通过，覆盖高 7.08 个百分点，95% 同时区间为 [+0.08, +14.51]。Real-IAD 完全漏窗反而高 1.13 点。按需开窗 0/8 通过。固定窗覆盖不能代替 E001 的图级报警。[八项复核](experiments/E002-signal-localization/results/P3/DETAILS.md) · [开发全表](experiments/E002-signal-localization/results/DEVELOPMENT.md)
- **E002 新 C 只确认 M 档倍频对空间残差的优势。** 新的 Real-IAD 9 个产品和 VisA 12 类各库等权，1,094 张微小图。预留四项，实际比较两项，仍按四项校正。倍频对 Q19 高 6.22 点 [+1.09, +11.49]，对更便宜的曲率只高 1.72 点，普通区间含零。Q11 对 Q01 高 4.04 点 [−0.03, +8.51]，两库反向，未通过。固定产品上的确认不能保证迁移到新产品。[跨产品报告](experiments/E002-signal-localization/TRANSFER.md) · [判定表](experiments/E002-signal-localization/results/transfer/primary.csv)

## 研究取舍

- **优先保留**固定位置、梯度、曲率、色度、白化、空间残差和同权限的正常参考对照。若以后有明确的复看任务，优先检验同一工件、同两窗和计算约束下，新增正确判断能否超过损失。现有[模型与信号的交叉表](experiments/E002-signal-localization/VALUE.md#model)只证明存在各自漏掉的区域。未实测信号与模型联用、节省模型调用或下游净收益。
- **降级为条件性证据**的有低分辨率倍频、四参考中心分带和无标签可靠性线索。它们受产品构成、参考权限或计算成本限制。正常参考的匹配关系值得保留，真实分带相对总能量和乱带的独立贡献仍缺稳定证据。[历次对照](experiments/E002-signal-localization/VALUE.md#history) · [无标签线索](experiments/E002-signal-localization/VALUE.md#reliability)
- **停止**在现有样本上继续修白化高响应漏域、调整同分次序、滤波、门控或融合。完整保留负结果和有利反例。下一次提出任何新机制前先做[全局价值审查](experiments/E002-signal-localization/value/README.md)，同时比较沿用、简化、换信号、换问题与停止。新主张需要未参与选择的产品或独立采集批次。本专题尚未启动 E003。

本次 Tier 3 有界验证限于本机锁定的对照。部分图像曾用于其他实验，不能视为全项目外部盲测。gpu41 和 gpu39 执行时资源均为 `ready`，最近运行 `passed`。2080 Ti 保留原精度与四档。首批五项研究只使用 P2b 开发组。后续按新划分一次完成 C，停止后仅按已发布的表格引用 C。额外逐图复算只用 A0 开发组 M 档。[迁移核对](experiments/E002-signal-localization/GPU39.md) · [首批开发](experiments/E002-signal-localization/results/gpu39.html) · [归档与复核](experiments/E002-signal-localization/value/RUNBOOK.md)

## 决策历史

- 2026-12-25 完成[频域调研](literature/LITERATURE.md)和[分辨率核查](literature/RESOLUTION-REVIEW.md)，当时处于静态准备阶段，先审阅 [E001](experiments/E001-resolution-sensitivity/PLAN.md) 的样本与档位设计，暂缓方法筛选。
- 2026-12-25 E001 在 P0 后按指示暂停，获准继续后完成流程检查和[三类首轮](experiments/E001-resolution-sensitivity/P2a.md)。
- 2026-12-26 E001 在[七类开发](experiments/E001-resolution-sensitivity/P2b.md)锁定 M，随后完成留出确认，按协议停止。P2b 短答计时及以后只在 0 号卡运行，CPU 读出并发经等值核验。[执行记录](experiments/E001-resolution-sensitivity/DIAGNOSTICS.md)
- 2026-12-26 按 [E002 定稿](experiments/E002-signal-localization/PLAN.md) 在 gpu41 完成四档独立开发和冻结复核。未在确认数据上重新挑选参数或对手。
- 2026-12-26 在完成[补充研究](experiments/E002-signal-localization/ADDITIONAL-RUNS.md)后结束 gpu41 批次，剩余问题交接到 2080 Ti。
- 2026-12-26 按[接手记录](experiments/README.md#gpu39)从已合并的 main 分出独立工作树。完成[局部频谱](experiments/E002-signal-localization/REDISTRIBUTION.md)、[相位与正常变化](experiments/E002-signal-localization/HARMONICS.md)、[选窗聚合](experiments/E002-signal-localization/AGGREGATION.md)、[同分与几何](experiments/E002-signal-localization/TIES.md)、[同场景光照](experiments/E002-signal-localization/ILLUMINATION.md)五项研究，保留反例和未通过结果。
- 2026-12-26 按[预设分组](experiments/E002-signal-localization/transfer/DESIGN.md)完成跨产品主判定。开发 A2 的 RingPhase 未晋级。B 后未新增候选。C 两项正式比较通过一项，MVTec AD 和 KSDD2 只作压力检查。没有改变对手、统计或停止规则。
- 2026-12-27 完成[跨产品计时与核验](experiments/E002-signal-localization/transfer/RUNBOOK.md)，单独执行[全局综合分析](experiments/E002-signal-localization/VALUE.md)。旧 P3、P2b、A、B、C 均不再作为新方案的独立验证集。
