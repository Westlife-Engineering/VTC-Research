# 工业异常检测的视觉证据与计算分配

**同样的计算花在不同工件上，谁能多发现一处缺陷，谁会多一次误报？** 如果图里已经有一个疑点，模型应该现在就判、看第二个疑点，还是查对应的正常部件？

## 从哪里开始

- [当前状态](STATUS.md) · [实验索引](experiments/README.md)
- [四个核心想法与组合实验](IDEAS.md) · [文献与对照设计](literature/visual-evidence.md)
- [E001 · gpu39 海量探索计划](experiments/E001-budgeted-evidence/PLAN.md) · [探索树与回溯记录](experiments/E001-budgeted-evidence/TREE.md) · [共用设置与代码](experiments/E001-budgeted-evidence/README.md)
- [历史设定审查与修订依据](designs/assumptions.md)

## 研究范围

1. **压缩易损性。** 用正常底图预测不同压缩对未来微小缺陷的损伤，分开测异常风险和换路收益。
2. **最小充分证据。** 检验何时可以停止，何时值得再查一个疑点或正常部件。
3. **布局与读出。** 让相同的正常向量承载不同图的选点坐标，分离内容、位置、长度、采样密度和注意力的作用。
4. **缺陷可辨别性。** 通过同底图的缺陷和正常扰动，学习调整名额分配以及增减计算的价值。

四条线可独立发展，也可以交叉组合或另起方向。最终用真实工件上的微小缺陷召回、正常误报和计算成本判断用途。

本项目独立管理实验编号和结论。首轮借用 [Real-IAD 的工件划分](../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/P0.md)、[3B 单图推理实现](../fourier-backbone-landscape/experiments/E009-industrial-ad/routing.py)和[工业异常判分协议](../industrial-visual-routing/experiments/E005-divprune-anomaly-routing/PLAN.md)。各项对照在目标硬件重新建立。
