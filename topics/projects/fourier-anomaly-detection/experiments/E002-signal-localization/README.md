---
experiment_id: E002
topic_id: fourier-anomaly-detection
title: 哪些频域方法能定位工业微小缺陷？
stage: gpu41 已收尾，P0–P3 与扩展已验收
finding: 固定双窗仅 M 档幅谱白化对梯度通过确认，覆盖提高 7.08 个百分点。按需开窗 0/8 通过。
next_step: 在 gpu39 核验 FP32 与显存，再用开发组检查局部谱和条件正常谱
---

# 哪些频域方法能定位工业微小缺陷？

**[综合结论](EXPLORATION.md)** · [原 P0–P3 报告](REPORT.md) · [主实验交互表](results/explore.html) · [八项开发研究交互表](results/frequency-study.html) · [全部结果入口](results/README.md)

**转到 gpu39 时先读 [HANDOFF.md](HANDOFF.md) 和 [2080 Ti 评估](MIGRATION.md)。** 当前分支包括 gpu41 封存的主实验、八项开发研究和 E001 最终对照。原报告保留首轮封存时的结尾，提到的未执行独立扩展与父实验缺项，已在下面的分项记录中继续处理。

固定双窗合计最多看原图的 10%。在两库七类的互斥组复核中，M 档幅谱白化 Q11 相对梯度 Q01 的微小区域覆盖从 18.70% 提到 25.78%，差值的 95% 同时区间为 [+0.08, +14.51] 个百分点。增益主要来自 MVTec AD 2 新类。强制开窗的等权完全漏窗率仍为 67.99%（原始计数 265/383 张）。按需开窗时，Q11 的覆盖低于 Q01。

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

2026-12-26 · gpu41 资源 ready · 执行 bounded-repro-verified · 最近运行 passed。验证范围为本计划的固定数据、算子实现、定位协议及重算。八项追加研究限于开发组。历史暴露见原报告，未作外部盲测。gpu39 尚未执行。
