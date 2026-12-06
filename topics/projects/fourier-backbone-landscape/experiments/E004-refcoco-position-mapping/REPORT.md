# E004 · RefCOCO 位置映射结果与验收

固定子集上，CDPruner 改用原索引、VisionZip 改用原索引或 RPME 后准确率上升。让位置编号覆盖原范围而弱化 token 与其坐标的对应关系，恢复较小。A1 对照的差值区间包含零。CDPruner 与 VisionZip 之间余量的来源，及全量和其他 split 的可重复性，留待后续验证。

综合报告 §3 有各控制臂、配对区间、归因和异常清单。结构化记录保留样本与坐标口径、一次性和复验的区别。

[共同诊断报告](../E003-llava-baseline-comparison/DIAGNOSTICS-REPORT-GPU39.md) · [结构化指标](../E003-llava-baseline-comparison/diagnostics/records/diagnostics-analysis.json) · [验收与尝试记录](../E003-llava-baseline-comparison/diagnostics/records/report-facts.json)

[逐次运行记录](results/runs/) · [指标表](results/metrics.csv) · [验收](results/acceptance.json) · [证据位置与回读](results/README.md)
