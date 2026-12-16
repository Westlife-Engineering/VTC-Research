---
experiment_id: E006
topic_id: industrial-visual-routing
title: 固定预算下的多样性、异常度与抑制强度
stage: Tier 2 协议已登记
finding: 尚未运行
next_step: 实现 64 项配置，核验旧对照并小试
---

# 固定预算下的多样性、异常度与抑制强度

固定每图 192 个视觉 token，单独改变多样性、异常度或局部抑制强度，哪一项能让模型在相近误报下多检出微小缺陷？

- [研究动机与公式](../../IDEAS.md) · [对照与验收计划](PLAN.md)
- [实现与复用核查](IMPLEMENTATION.md) · [单宿主配置](matrix.csv) · [外部工业对照](industrial.csv)
- [E005 结果](../E005-divprune-anomaly-routing/REPORT.md) · [历史发现](../../FINDINGS.md) · [工业竞争方法与评测协议](../../../../surveys/industrial-anomaly-and-visual-compression/literature/04-竞争方法与实验对比协议.md)

2026-12-17 · [工业调研 §7](../../../../surveys/industrial-anomaly-and-visual-compression/literature/05-工业视觉Token压缩竞争算法与复现可行性.md#recommend)的五类对照已纳入，共 59 项单宿主和 5 项外部配置。执行授权以本轮委托为准。
