---
experiment_id: E006
topic_id: industrial-visual-routing
title: 固定预算下的多样性、异常度与抑制强度
stage: 64 项主实验与 100 项追加研究已验收，效率补测 18/20 配对合格
finding: 固定压缩 0/415 三库同胜 AP192。P61-160510 在已见样本同胜 24+6 对照，相对完整输入判分中位数增加 11.8%
next_step: 保留两项效率缺测。独立批次质量复验与正常库检索优化待另行评估。
---

# 固定预算下的多样性、异常度与抑制强度

**[在线视觉路由效率报告](efficiency/REPORT.md)**　固定 672² 和 7B，沿用 E004 多卡并行、同卡配对。P61-160510 的判分中位数从 423.2 增至 473.1 ms，三层正常库检索已用完语言侧节省。20 个配对中 18 个合格。参见[结果与缺测](efficiency/results/README.md)、[归档与校验](efficiency/README.md)和[冻结计划](efficiency/PLAN.md)。

**追加研究已收尾，先看[成果与路线图](extension/README.md)。** 北京时间 2026-12-18 21:27 提前停止启动新实验。已启动的 P25、P62、P63 全部完成。三库同一规则 P61 160510 在 VisA、MVTec AD 分别检出 337、87 张微小图，误报 33、7 张。KSDD2 全异常 AP 53.85%，与最强固定压缩近乎持平。限已见测试数据。

[100 项索引](extension/INDEX.md) · [五项公式与交互](extension/REPORT.md) · [基线差与区间](extension/COMPARISON.md) · [复验](extension/RUNBOOK.md) · [资源与释放](extension/RESOURCES.md)

## 原计划 64 项

**[实验报告](REPORT.md) · [64 项并排表](results/MATRIX.md) · [含区间的 CSV](results/comparison.csv) · [结果字典](results/README.md) · [复验入口](RUNBOOK.md)**

冻结 Qwen2.5-VL-7B，保留 192 个原视觉行。比较多样性、异常排序和邻域抑制的 46 个参数配置，加上 13 个同宿主对照和 5 个外部系统。主评 VisA 微小缺陷，MVTec AD 与 KSDD2 评估迁移。历史测试参与过选题，结果用于回顾性探索。

- [参数曲线](results/curves.csv) · [筛查](results/screening.csv) · [每项对新对照](results/anchor_controls.csv) · [配对区间](results/paired_intervals.csv)
- [目标格覆盖](results/figures/coverage.svg) · [实际扣分](results/figures/timing.svg) · [迁移曲线](results/figures/transfer.svg)
- [实现与复用核查](IMPLEMENTATION.md) · [专家适配](EXPERTS.md) · [复核与更正](REVIEW.md) · [代码与执行清单](results/execution.json) · [运行记录](results/run_index.csv) · [资源账](results/gpu_summary.csv)
- [预设计划](PLAN.md) · [单宿主清单](matrix.csv) · [外部清单](industrial.csv) · [研究动机与公式](../../IDEAS.md) · [E005](../E005-divprune-anomaly-routing/REPORT.md) · [工业调研第 05 册](../../../../surveys/industrial-anomaly-and-visual-compression/literature/05-工业视觉Token压缩竞争算法与复现可行性.md#recommend)

原始逐图证据保留在 gpu41 的 `~/VTC-Research-routing-E006/.tmp/e006/`，历史原件按只读路径核验。PLAN 和 IMPLEMENTATION 保留实验前状态。项目当前判断见 [STATUS](../../STATUS.md)。
