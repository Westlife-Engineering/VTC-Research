---
experiment_id: E003
topic_id: efficient-industrial-vtc
title: 只看待检图的轻量打分器能否迁移到未见品类
stage: S0 · 完成 140 轮主记录和异卡 20 轮重训
finding: 三头实际各 140 轮，早期验证损失低谷在 3–5 轮附近。可见缺陷图后期损失上升，跨类迁移未测试。
next_step: 在 E002 复验预指定的逐格头第 4 轮权重，保留原召回率选模对照。
---

# E003 · 只看待检图的轻量打分器能否迁移到未见品类

[训练与验证曲线](REPORT.md#训练多久) · [分轮指标与复算](CURVES.md) · [交互图表，下载 HTML 后离线打开](results/curves/view.html)

[数据核验](results/DATA.md) · [三头方案](S0-LOCK.md) · [验证损失](VALGATE.md) · [初期波动](VAL-SENSITIVITY.md) · [验证和统计](ANALYSIS.md) · [作业登记](S0-REGISTRY.md)

[结果与边界](REPORT.md) · [异卡重训](ADAPTIVE.md#独立重训结果) · [直接检测与视觉读出](READOUTS.md) · [先导计划](PLAN.md) · [共用问答评测](../MLLM-EVALUATION.md) · [实验索引](../README.md) · [当前决定](../../STATUS.md)
