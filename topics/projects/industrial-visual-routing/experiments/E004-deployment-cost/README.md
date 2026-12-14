---
experiment_id: E004
topic_id: industrial-visual-routing
title: 同卡时延与等时缩图
stage: 原定与追加后端单卡测量均通过
finding: C 的读数首词在 7B 上节省约 13%，在 3B 上仅约 1%–3%，3B Q 反而更慢
next_step: 在目标部署环境按固定输出与报警约束复验小幅收益
---

# 同卡时延与等时缩图

## 科研问题与运行入口

- [完整测速结果与分解](REPORT.md)和[离线交互图表](results/compare.html)
- [对照与验收计划](PLAN.md)和[独立后端复测](SDPA.md)
- [后端、利用率与质量](BACKEND.md)和[显式掩码与视觉塔对照](DRIFT.md)
- [SDPA 离线对照](results/sdpa/compare.html)与[卡 4 单进程检查](CONCURRENCY.md)
- [计时口径、成本与前沿解释](MEASUREMENT.md)与[分段作用域修正](SEGMENTS.md)
