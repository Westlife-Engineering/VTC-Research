---
experiment_id: E005
topic_id: industrial-visual-routing
title: DivPrune 的局部异常覆盖与微小缺陷召回
stage: 本地静态准备，未运行模型
finding: 待检验动态覆盖能否优于静态加权和无正常库的空间抑制
next_step: 共享基线登记后，在授权范围内复验 SDPA 并冻结 KSDD2 开发参数
---

# DivPrune 的局部异常覆盖与微小缺陷召回

反光或划伤连续占据多格时，降低邻近重复格的优先级，能否让微小缺陷更早入选、让模型少漏检？先在 KSDD2 开发集定权重，再以 VisA 微小缺陷检出为主，MVTec AD 和 KSDD2 检查迁移。每张图的视觉编码保留原分辨率，送入语言模型的视觉序列从 576 行缩至 192 行。

- [实验计划与公式](PLAN.md) · [服务器交接与授权模板](RUNBOOK.md) · [环境与 SDPA 接入](INTEGRATION.md)
- [选点器](selector.py) · [划分与调参规则](protocol.py) · [单卡分片](worker.py) · [校准与核算](evaluate.py) · [本地验收](REVIEW.md)
- [上轮工业质量](../E003-industrial-quality/REPORT.md) · [后端差异](../E004-deployment-cost/BACKEND.md) · [项目状态](../../STATUS.md)

2026-12-15 · Tier 2 · 本地草案，尚未合入共享基线。E005 的执行里程碑为 `not-run`，最近运行 `n/a`。服务器命令均为 `unverified`。
