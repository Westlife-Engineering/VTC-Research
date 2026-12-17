---
experiment_id: E006
topic_id: industrial-visual-routing
title: 固定预算下的多样性、异常度与抑制强度
stage: Tier 3 三库 64 项验收完成
finding: VisA 代表值 0/11 双过，完整网格 5/46 双过，只有 D1 近邻 5、10 相邻通过，两档微小检出都低于 AP192
next_step: 在独立批次复验 D1 两档及 AN16、AP192，另核对热图利用与报警校准
---

# 固定预算下的多样性、异常度与抑制强度

**[实验报告](REPORT.md) · [64 项并排表](results/MATRIX.md) · [含区间的 CSV](results/comparison.csv) · [结果字典](results/README.md) · [复验入口](RUNBOOK.md)**

冻结 Qwen2.5-VL-7B，保留 192 个原视觉行。比较多样性、异常排序和邻域抑制的 46 个参数配置，加上 13 个同宿主对照和 5 个外部系统。主评 VisA 微小缺陷，MVTec AD 与 KSDD2 评估迁移。历史测试参与过选题，结果用于回顾性探索。

- [参数曲线](results/curves.csv) · [筛查](results/screening.csv) · [每项对新对照](results/anchor_controls.csv) · [配对区间](results/paired_intervals.csv)
- [目标格覆盖](results/figures/coverage.svg) · [实际扣分](results/figures/timing.svg) · [迁移曲线](results/figures/transfer.svg)
- [实现与复用核查](IMPLEMENTATION.md) · [专家适配](EXPERTS.md) · [复核与更正](REVIEW.md) · [代码与执行清单](results/execution.json) · [运行记录](results/run_index.csv) · [资源账](results/gpu_summary.csv)
- [预设计划](PLAN.md) · [单宿主清单](matrix.csv) · [外部清单](industrial.csv) · [研究动机与公式](../../IDEAS.md) · [E005](../E005-divprune-anomaly-routing/REPORT.md) · [工业调研第 05 册](../../../../surveys/industrial-anomaly-and-visual-compression/literature/05-工业视觉Token压缩竞争算法与复现可行性.md#recommend)

原始逐图证据保留在 gpu41 的 `~/VTC-Research-routing-E006/.tmp/e006/`，历史原件按只读路径核验。PLAN 和 IMPLEMENTATION 保留实验前状态。项目当前判断见 [STATUS](../../STATUS.md)。
