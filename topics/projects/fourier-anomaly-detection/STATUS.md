---
topic_id: fourier-anomaly-detection
title: Fourier Anomaly Detection
category: project
status: active
execution_milestone: bounded-repro-verified
started: '2026-12-25'
updated: '2026-12-26'
next_step: 保留 M 档幅谱白化用于固定双窗，暂不采用门控。在 gpu39 核验 FP32 后研究局部谱与正常谱。
---

# 状态

[E002 四档信号定位](experiments/E002-signal-localization/EXPLORATION.md)在 gpu41 完成 P0–P3、原定扩展、开发探索和 E001 最终对照。在每张图都选两个方窗、合计面积不超过 10% 时，只有 M 档幅谱白化相对梯度的覆盖提升通过八项同时校正。等权差为 +7.08 个百分点，95% 同时区间为 [+0.08, +14.51]。MVTec AD 2 新类别改善较多，Real-IAD 同类新工件的完全漏窗率却增加 1.13 个百分点。

**当前决定**是只保留该固定窗定位候选。八组按需门控均不推荐。尚无证据将其用于独立报警，或据此声称模型有加速。追加研究中，正常参考与位置的正确对应有贡献，真实分带对总能量和乱带的独有优势仍缺证据。跨材质可靠性和漏窗风险仍是边界。

**后续转到 gpu39。** [兼容性评估](experiments/E002-signal-localization/MIGRATION.md)支持保留原精度并分开查询与评分，尚未在目标机实跑。优先研究局部响应的频带与强度、匹配正常块后的谱差，以及同图背景排序。只用开发组，四档独立，暂不做路由。[接手资料](experiments/E002-signal-localization/HANDOFF.md)

[八项复核](experiments/E002-signal-localization/results/P3/DETAILS.md) · [开发全表](experiments/E002-signal-localization/results/DEVELOPMENT.md) · [复算与验收](experiments/E002-signal-localization/RUNBOOK.md) · [实验索引](experiments/README.md)

里程碑指 E002 固定协议运行和复算通过，限于其查询组留出。E001 已在独立工作树完成。本分支的 E001 实验卡沿用分支基线，未合入其代码和结果。只读关联项以 [E001 的最终对账](experiments/E002-signal-localization/LATE-CROSS.md)为准。

## 决策历史

- 2026-12-25 完成[频域调研](literature/LITERATURE.md)和[分辨率核查](literature/RESOLUTION-REVIEW.md)，当时处于静态准备阶段，先审阅 [E001](experiments/E001-resolution-sensitivity/PLAN.md) 的样本与档位设计，暂缓方法筛选。
- 2026-12-26 按 [E002 定稿](experiments/E002-signal-localization/PLAN.md) 在 gpu41 完成四档独立开发和冻结复核。未在确认数据上重新挑选参数或对手。
- 2026-12-26 在完成[补充研究](experiments/E002-signal-localization/ADDITIONAL-RUNS.md)后结束 gpu41 批次，剩余问题交接到 2080 Ti。
