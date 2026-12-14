---
topic_id: industrial-visual-routing
title: 工业视觉 Routing 的证据保留与代价
category: project
status: active
execution_milestone: bounded-repro-verified
started: '2026-12-14'
updated: '2026-12-14'
next_step: 在新批次同误报、同成本条件下比较保形输入和局部重读。
---

# 当前状态

**P0–P2 和追加后端诊断已完成。** 2026-12-14 研究者批准独立立项及 Tier 3 执行。工作树从 `origin/main@0e1d653` 建立。本轮全部实验结束，服务器原件和独立工作树中的报告可复验。全程使用冻结权重。轻量成果归档于 `f789557`，原始证据留在 gpu41。下一轮研究建议尚未执行。

## 验收结果

- [主计划 773 项](results/cells.csv)涵盖 P0 326、P1 342、P2 105 项。[追加 325 项](results/cells-sdpa.csv)包含工业预测 140 项、测速 180 项与 OCRBench 5 项。每项可追到分析表、原始运行和样本数。[运行清单](results/runs.csv)另保留失败和恢复记录。
- [R1](experiments/E001-qwen-public-replay/REPORT.md) 复核了 14,658 条历史问答。原定 eager 的 [R2](experiments/E002-qwen-ocrbench/REPORT.md) 与论文仍有分差。SDPA 将完整输入与论文的差距从 108 缩至 23 分，CDPruner 移植仍少 170 或 223 分。该项在同一工作点完成了对照，论文成绩未精确复现。
- [工业主表](experiments/E003-industrial-quality/REPORT.md)覆盖 443,976 次正常图校准、1,068 个阈值和 280,866 次留出预测。补测按相同样本及工作点另算 366,700 次。两种后端分别审核了 64,800 次正式计时，含分段。见 [eager 同卡报告](experiments/E004-deployment-cost/REPORT.md)和[后端、单进程与内核检查](experiments/E004-deployment-cost/BACKEND.md)。
- 全部材料的路径、范围和可见性见[资产说明](ASSETS.md)、[资源账本](results/resources.json)、[原件核验](results/archive.json)和[复验入口](REPRODUCE.md)。执行里程碑为限定范围复现，结论只适用于固定宿主和任务。

## 研究决策

在 VisA 的 722 张微小缺陷图中，249 张被原有两种宿主合计 18 项配置共同漏检。即使其中 91 张能被某条路径选全目标格，保留下来的特征也未带来报警。优先比较保形输入、局部重读和只改区域配额。以相同正常件误报约束和实际成本复核各产品的新增与挽回漏检。读数任务先锁定后端和输出格式，分开验收数值与整串。

[实验导引](reports/阅读导引.md) · [Markdown 与数据链接](REPORT.md) · [研究结论](FINDINGS.md) · [复核记录](REVIEW.md) · [项目入口](README.md)
