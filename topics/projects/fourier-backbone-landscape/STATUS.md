---
topic_id: "fourier-backbone-landscape"
category: "project"
status: "pending"
execution_milestone: "bounded-repro-verified"
started: "2026-11-30"
updated: "2026-12-10"
title: "Fourier 压缩主干全景"
next_step: "待决定论文提示校准，以及何时恢复暂缓的诊断。"
---

# Fourier 压缩主干全景 · 当前状态

**当前处置** 待拍板。研究者于 2026-12-06 结束本轮诊断。正式报告的主表采用原版方法，RefCOCO 依标准 UNC val 及原图坐标评分。位置映射、A1 和 ScienceQA 裁剪变体单独记录。

**执行与资源** E002 已达到 `bounded-repro-verified`。E003–E005 已完成本轮有界评测及验收。gpu39 的历史记录标为 `ready`，最近收尾的 CPU 重评分通过。E001 已完成 Qwen Stage 1、Stage 2A 及单页测速。各实验的独立状态和证据见[实验索引](experiments/README.md)。

**下一步** 待研究者决定论文提示校准，以及何时恢复 VisionZip 选点比较、RefCOCO 全量诊断、CDPruner 剩余差距归因和 ScienceQA 历史环境复跑。

**2026-12-10 · 微调计划** [E007](experiments/E007-llava-13b-finetune/PLAN.md) 登记 gpu39 的 Fourier 13B 低预算适配，先做 64，再决定 36。当前为 Tier 2 草案，待锁训练子集与试跑预算。

[经验证的主要发现](FINDINGS.md) · [跨实验综合](reports/research-synthesis.md)

[迁移前的权威状态与审查记录](history/decisions.md)
