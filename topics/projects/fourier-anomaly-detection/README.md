# Fourier Anomaly Detection

探索**“纯信号/频域预处理 + 下游视觉/语言模型智能”**在异常检测中的可行方案：先宽域看清 ViT 视觉体系里哪些频域/信号预处理真实有效、起了什么作用，再回溯纯信号处理算子库寻找更适合异常检测的预处理方法，为后续实验选出值得马上动手测的候选方向。

## 核心入口

- [E002 哪些频域方法能定位工业微小缺陷？](experiments/E002-signal-localization/EXPLORATION.md) · [原实验](experiments/E002-signal-localization/REPORT.md) · [开发与确认全表](experiments/E002-signal-localization/results/README.md) · [gpu39 交接](experiments/E002-signal-localization/HANDOFF.md)
- [E001 工业微小缺陷需要多少分辨率？](experiments/E001-resolution-sensitivity/PLAN.md) · [实验索引](experiments/README.md) · [当前状态](STATUS.md)
- [分辨率与代码核查](literature/RESOLUTION-REVIEW.md) · [频域与信号处理综述](literature/LITERATURE.md)
- [文献调研计划（交 GPT 执行）](literature/GPT-LITERATURE-REVIEW-PLAN.md)
- 前序实验锚点：[E009 MMAD 频域残差诊断](../fourier-backbone-landscape/experiments/E009-industrial-ad/MMAD7-REPORT.md) · [E010 六库五频带定位](../fourier-backbone-landscape/experiments/E010-defect-frequency-localization/REPORT.md)
