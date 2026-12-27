---
topic_id: lightweight-training
title: Lightweight Training · 工业视觉路由与轻量适配
category: project
status: active
execution_milestone: not-run
started: '2026-12-28'
updated: '2026-12-28'
next_step: 审阅 E001 的预热对照、证据分配与专项训练方案。
---

# 当前决定

2026-12-28 · Tier 2 · [E001 初步计划](experiments/E001-routing-adaptation/PLAN.md)待审阅。独立立项，沿用已核验的历史证据和拆分规则。首次比较预热是否改变路由选择，随后按真实错误决定专项训练。选哪些预热分布、是否训练路由头、哪些损失值得组合均待实测。

文献 partial，代码入口 docs-browsed，资源 requirements-listed，执行 not-run，最近运行 n/a。当前只做本地设计。按[仓库约定](../../../AGENTS.md)在共享基线确认编号、核对目标端状态并获执行授权后方可启动。

## 计划复核

2026-12-28 · verified（静态）。[Routing](experiments/E001-routing-adaptation/ROUTING.md) 已将报警变化与具体属性辨认拆开，用按题型固定策略检验逐图分派，并纠正旧双图入口保留整张参考的问题。[数据方案](experiments/E001-routing-adaptation/DATA.md) 改从完整开发目录另建同件对，旧设计子集缺不可见视角。[训练计划](experiments/E001-routing-adaptation/PLAN.md) 按整个更新批次归一，空配对不进梯度统计。实际可配件数、两槽行数、整批与分次梯度一致性仍待运行核验。
