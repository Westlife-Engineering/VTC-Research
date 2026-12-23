---
experiment_id: E003
topic_id: efficient-industrial-vtc
title: 只看待检图的轻量打分器能否迁移到未见品类
stage: S0 · 主训练、异卡重训及三种子复验完成
finding: 种子 42 主训练三头各 140 轮。三种子验证 BCE 最低点均在第 3–5 轮。异卡复训第 20 轮停，两个新种子固定 20 轮后也满足停训条件。跨类迁移未测。
next_step: 保留逐格第 4 轮和原召回选模对照。E002 复核未支持扩大训练，整类留出保持封存。
---

# E003 · 只看待检图的轻量打分器能否迁移到未见品类

[训练与验证曲线](REPORT.md#训练多久) · [分轮指标与复算](CURVES.md) · [交互图表，下载 HTML 后离线打开](results/curves/view.html)

[随机种子复验](REPORT.md#换种子后还会早停吗) · [三种子逐轮训练和验证损失](results/seed-figures/loss.png) · [逐格指标](results/seed-metrics/grid.png) · [图级指标](results/seed-metrics/image-max.png)

[单图打分成本](SCORE-COST.md) · [数据核验](results/DATA.md) · [三头方案](S0-LOCK.md) · [验证损失](VALGATE.md) · [初期波动](VAL-SENSITIVITY.md) · [验证和统计](ANALYSIS.md) · [作业登记](S0-REGISTRY.md)

[结果与边界](REPORT.md) · [异卡重训](ADAPTIVE.md#独立重训结果) · [直接检测与视觉读出](READOUTS.md) · [先导计划](PLAN.md) · [共用问答评测](../MLLM-EVALUATION.md) · [实验索引](../README.md) · [当前决定](../../STATUS.md)
