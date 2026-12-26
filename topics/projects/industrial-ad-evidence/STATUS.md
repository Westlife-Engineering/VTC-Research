---
topic_id: industrial-ad-evidence
title: 工业异常检测的视觉证据与计算分配
category: project
status: active
execution_milestone: not-run
started: '2026-12-27'
updated: '2026-12-27'
next_step: gpu39 并行探索每图该花多少计算、花在哪里和何时停止，分别检验分配与读出的贡献。
---

# 当前状态

2026-12-27 · 独立立项。[E001](experiments/E001-budgeted-evidence/PLAN.md) 从 Real-IAD C1 开发组起步，围绕[四个问题](IDEAS.md)开展大量并行尝试，保留弱信号和跨方向组合。单个原子实验不超过 30 分钟，一次研究尝试可包含任意多个原子实验，累计时间不限。

当前为 Tier 2 静态准备。文献 `partial`，代码入口 `docs-browsed`，资源 `requirements-listed`，执行 `not-run`，最近运行 `n/a`。

按[历史设定审查](designs/assumptions.md)修订。192 行保留为局部对照，主问题开放逐图选预算、变分辨率、提前停止及追加验证。用真实成本与同误报质量评估弹性收益。首批开发清单先排除跨项目封存冲突。

计划经 GitHub 同步并获得启动指令后，先核对 gpu39 的开发清单、3B FP16 数值和显存，再按首批实测结果确定并行规模。已有项目的封存样本继续隔离。
