---
experiment_id: E001
topic_id: efficient-industrial-vtc
title: 轻量路由能否在答对工业问题的同时省时
stage: P0 · 自动题与计时完成
finding: Real-IAD 短答 14/16 档通过时延条件，其中 3 档也与冻结缩图等时，答题差值区间均含零。MMAD 双图 DIV 留 72 行降时 10.62%，全量定位降 8.74 点。
next_step: 保留等时缩图。关系、结构和同图联合正确率需人工真值，现阶段不推荐扩大检索库或做原图入围复验。
---

# E001 · 轻量路由能否在答对工业问题的同时省时

[实验报告](REPORT.md) · [结果与复算](results/README.md) · [MMAD 全表](results/TABLES.md) · [历史工程对照](HISTORICAL.md)

[MMAD 冻结评测结果](PUBLIC.md) · [Real-IAD 执行](REAL-RUN.md) · [自动题评分](REALSCORE.md) · [质量复核](REAL-QUALITY-AUDIT.md) · [正常库](REALBANK.md)

[双投影配对计时](REALTIME.md) · [作业记录](TIMEWAVE.md) · [时延定容](LATENCY-POWER.md) · [时延结果导出](TIME-EXPORT.md) · [Run 登记](REAL-REGISTRY.md)

[开发图检查与单图校准](CHECKS.md)记录已验证的生成路径、SDPA 差异、跨实验接口与历史缩图尺度。

[复验入口](RUNBOOK.md) · [评分口径](SCORING.md) · [执行锁](FALLBACK.md) · [敏感性补测](SENSITIVITY.md) · [MMAD 评测](mmad/README.md) · [有库对照](bank/README.md) · [VisionSelector](visionselector/README.md)

[原始先导计划](PLAN.md) · [共用问答评测](../MLLM-EVALUATION.md) · [实验索引](../README.md) · [当前决定](../../STATUS.md)
