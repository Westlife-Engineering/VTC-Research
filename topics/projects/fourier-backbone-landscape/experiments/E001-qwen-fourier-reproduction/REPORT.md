# E001 结果与验收

- Stage 1 记录 MME 与 TextVQA 的论文校准、逐题配对和已核实的视觉计数。[报告](RUN-REPORT.md) · [分数数据](stage1-summary.json)
- Stage 2A 汇总 OCRBench、DocVQA 的最终配对结果与错例分桶。中断时的 DocVQA 子集单独保留。[全量报告](STAGE-2A-REPORT.md) · [结构化汇总](s2a-diagnostics/summary.json) · [历史子集](s2a-docvqa-partial/summary.json)
- 单页延迟报告区分模型 prefill 与 16-token 端到端，结论只用于原实验的分辨率、生成长度和 RTX 4090 协议。[延迟报告](s2a-profile/SINGLE-PAGE-LATENCY.md) · [指标表](s2a-profile/summary.csv)

[逐次运行记录](results/runs/) · [指标表](results/metrics.csv) · [验收](results/acceptance.json) · [证据位置与回读](results/README.md)
