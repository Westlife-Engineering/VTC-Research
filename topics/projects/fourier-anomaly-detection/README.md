# Fourier Anomaly Detection

研究工业异常检测中，哪些视觉信息值得保留，怎样减少模型处理它们的代价。E001 比较分辨率，E002 研究信号定位和开窗，E003 从图像级任务的实际得失出发，检验参考库、弹性计算分配与模型读出。三项实验的任务、样本与分母各异，结论按各自协议使用。

## 核心入口

[当前状态](STATUS.md) · [已核验发现](FINDINGS.md) · [实验索引](experiments/README.md) · [E002 到 E003 的迁移边界](experiments/E003-recursive-routing/records/E002-transfer.md)

- [E001 工业微小缺陷需要多少分辨率？](experiments/E001-resolution-sensitivity/README.md) · [已核验发现](FINDINGS.md) · [实验报告](experiments/E001-resolution-sensitivity/REPORT.md) · [确认集交互表](experiments/E001-resolution-sensitivity/results/explorer.html) · [表格与证据](experiments/E001-resolution-sensitivity/results/README.md)
- [E002 哪些频域方法能定位工业微小缺陷？](experiments/E002-signal-localization/README.md) · [gpu39 跨产品复核](experiments/E002-signal-localization/TRANSFER.md) · [全局判断](experiments/E002-signal-localization/VALUE.md) · [离线比较](experiments/E002-signal-localization/results/value-review.html) · [2080 Ti 核验](experiments/E002-signal-localization/GPU39.md) · [gpu41 原报告](experiments/E002-signal-localization/REPORT.md) · [结果与证据](experiments/E002-signal-localization/results/README.md) · [与 E001 对账](experiments/E002-signal-localization/LATE-CROSS.md)
- [E003 工业异常检测的弹性视觉压缩与计算分配](experiments/E003-recursive-routing/README.md) · [研究报告](experiments/E003-recursive-routing/REPORT.md) · [交互对照表](experiments/E003-recursive-routing/results/explorer.html) · [实验证据](experiments/E003-recursive-routing/results/README.md) · [研究协议](experiments/E003-recursive-routing/PLAN.md) · [阶段速查](experiments/E003-recursive-routing/results/registry.csv) · [gpu41 已收束](experiments/E003-recursive-routing/records/DEADLINE.md) · [全局复盘](experiments/E003-recursive-routing/results/GLOBAL.md) · [实测时延](experiments/E003-recursive-routing/results/LATENCY.md) · [选择上界与误报](experiments/E003-recursive-routing/results/ADAPTIVE.md) · [发散参考](experiments/E003-recursive-routing/BRAINSTORM.md) · [迭代记录约定](experiments/E003-recursive-routing/ROUND.md)
- [分辨率与代码核查](literature/RESOLUTION-REVIEW.md) · [频域与信号处理综述](literature/LITERATURE.md)
- [文献调研计划（交 GPT 执行）](literature/GPT-LITERATURE-REVIEW-PLAN.md)
- 前序实验可查[E009 MMAD 频域残差诊断](../fourier-backbone-landscape/experiments/E009-industrial-ad/MMAD7-REPORT.md) · [E010 六库五频带定位](../fourier-backbone-landscape/experiments/E010-defect-frequency-localization/REPORT.md)
