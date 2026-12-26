---
experiment_id: E003
topic_id: fourier-anomaly-detection
title: 自适应贪心路由的最小骨架与自动迭代
stage: 已完成计划，等待 gpu41 启动
finding: 未运行
next_step: 从 main 新建独立分支和工作树，按计划自主迭代
---

# E003 · 自适应贪心路由的最小骨架与自动迭代

接续 [E001 分辨率](../E001-resolution-sensitivity/README.md) 和 [E002 信号定位](../E002-signal-localization/README.md)。沿用[历史路由课题](../../../industrial-visual-routing/README.md)的实现与实测对照。频域只是备选工具，允许根据反例发展其他方法。

- 先读[实验计划与 gpu41 调度规则](PLAN.md)，再读[每轮决策与恢复](ROUND.md)。[发散参考](BRAINSTORM.md)仅供启发。
- 入口为 gpu41 上的本目录。收到研究者启动指令后，从已同步的 main 建独立分支和工作树，先完成准备，再切换占位。E002 在 gpu39 的后续工作保持独立。

登记时为 Tier 2，执行里程碑 `not-run`，最近运行 `n/a`，资源 `unchecked`。计划定义自动迭代规则，执行端负责实现与验证调度。
