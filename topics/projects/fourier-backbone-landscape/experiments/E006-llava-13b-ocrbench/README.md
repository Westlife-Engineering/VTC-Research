---
experiment_id: E006
topic_id: fourier-backbone-landscape
title: LLaVA-1.5-13B GQA 复现与 OCRBench 规模对照
stage: GQA 与 OCRBench 1,000 题已验收
finding: 13B OCRBench 全量从 337 降至 310，六类纯文字识别合计持平。
next_step: 本轮已完成，详见结果与逐题证据。
---

# LLaVA-1.5-13B GQA 复现与 OCRBench 规模对照

- [结果、验收、代表例与证据](REPORT.md)
- [对照与验收计划](PLAN.md)
- [续跑与验收入口](benchmark.py) · [gpu41 调度与心跳](dispatch.py)
- [固定权重](weights.lock.json) · [下载及校验](fetch_weights.py)
- [7B 对照与历史证据](../E002-llava-fourier-budget-sweep/REPORT.md)
