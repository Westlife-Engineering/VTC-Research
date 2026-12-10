---
experiment_id: E007
topic_id: fourier-backbone-landscape
title: Vanilla LLaVA-1.5-13B 独立微调 Fourier-64 与 Fourier-256
stage: Tier 2 静态方案，训练未运行
finding: ''
next_step: 仅用 gpu39，先确认 OCRBench 三个免训练基线和两个缩放探针的预算。
---

# E007 · 从同一 Vanilla 13B 独立微调两档 Fourier

[主计划与执行命令](PLAN.md) · [训练入口](train.py) · [评测入口](bench.py) · [训练参数](recipe.json) · [权重与数据锁](assets.lock.json)

- [数据来源、子集与评测重叠排除](DATA.md)
- [环境、源码审计、显存与 ZeRO-3 备选](TRAINING.md)
- [五臂 benchmark 与逐题恢复分析](BENCHMARK.md)
