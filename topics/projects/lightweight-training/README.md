# Lightweight Training · 工业视觉路由与轻量适配

**同一张工件图里，哪些细节必须留下，哪些信息经过轻量训练就能读出来，哪些内容还会干扰判断？** 以单轮工业问答为入口，研究视觉压缩后的类型、位置、归属与正常误报。训练阶段的安排服务于这个问题。

## 从哪里看结果

先看 [E001 结果速览](experiments/E001-routing-adaptation/results/README.md)。一页比较小网络训练前后、wide 与 DIV 的取舍，以及为什么验证损失降了仍可能少答对题。列出的四份训练汇总随仓库保存，离开实验服务器也能查看。

部署开销看[从读图到完整回答的测速](experiments/E001-routing-adaptation/results/timing/README.md)。比较 P61、R69 和两种轻量网络，单独分析预取正常图、语言预填充和生成回答需要的时间。

- [当前决定](STATUS.md) · [实测报告与反例](experiments/E001-routing-adaptation/REPORT.md) · [探索树](experiments/E001-routing-adaptation/TREE.md)
- [实验设计与复查口径](experiments/E001-routing-adaptation/README.md) · [实验索引](experiments/README.md)
- [方法依据](literature/training-and-routing.md) · [训练优化与数据规模](literature/training-recipes.md) · [同图预算交换](literature/budget-crossover.md) · [邻域与取景](literature/context-geometry.md)

独立于 industrial-ad-evidence 的 E002。问题来自[工业 Routing 复盘](../industrial-routing-review.md)和 [GPU39 已完成的 E001](../industrial-ad-evidence/FINDINGS.md)。复用[工业质检的训练数据与评估方式](../efficient-industrial-vtc/experiments/MLLM-EVALUATION.md)，单独登记样本、代码、模型与运行记录。
