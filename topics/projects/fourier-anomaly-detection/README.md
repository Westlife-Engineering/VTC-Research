# Fourier Anomaly Detection

探索**“纯信号/频域预处理 + 下游视觉/语言模型智能”**在异常检测中的可行方案：先宽域看清 ViT 视觉体系里哪些频域/信号预处理真实有效、起了什么作用，再回溯纯信号处理算子库寻找更适合异常检测的预处理方法，为后续实验选出值得马上动手测的候选方向。

## 核心入口

[当前状态](STATUS.md) · [实验索引](experiments/README.md) · [gpu39 接手记录](experiments/README.md#gpu39)

- [E002 跨产品复核](experiments/E002-signal-localization/TRANSFER.md) · [全局研究判断](experiments/E002-signal-localization/VALUE.md) · [离线比较表](experiments/E002-signal-localization/results/value-review.html) · [开展下一项机制探索前的审查](experiments/E002-signal-localization/value/README.md)
- [E001 工业微小缺陷需要多少分辨率？](experiments/E001-resolution-sensitivity/README.md) · [已核验发现](FINDINGS.md) · [实验报告](experiments/E001-resolution-sensitivity/REPORT.md) · [确认集交互表](experiments/E001-resolution-sensitivity/results/explorer.html) · [表格与证据](experiments/E001-resolution-sensitivity/results/README.md)
- [E002 哪些频域方法能定位工业微小缺陷？](experiments/E002-signal-localization/README.md) · [gpu41 探索分析](experiments/E002-signal-localization/EXPLORATION.md) · [原实验报告](experiments/E002-signal-localization/REPORT.md) · [结果与证据](experiments/E002-signal-localization/results/README.md) · [与 E001 对账](experiments/E002-signal-localization/LATE-CROSS.md)
- [E002 在 2080 Ti 上的迁移与核验](experiments/E002-signal-localization/GPU39.md) · [局部频谱与正常参考](experiments/E002-signal-localization/REDISTRIBUTION.md) · [相位与正常变化](experiments/E002-signal-localization/HARMONICS.md) · [开发比较表](experiments/E002-signal-localization/results/gpu39.html)
- [分辨率与代码核查](literature/RESOLUTION-REVIEW.md) · [频域与信号处理综述](literature/LITERATURE.md)
- [文献调研计划（交 GPT 执行）](literature/GPT-LITERATURE-REVIEW-PLAN.md)
- 前序实验可查[E009 MMAD 频域残差诊断](../fourier-backbone-landscape/experiments/E009-industrial-ad/MMAD7-REPORT.md) · [E010 六库五频带定位](../fourier-backbone-landscape/experiments/E010-defect-frequency-localization/REPORT.md)
