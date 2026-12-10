---
experiment_id: E007
topic_id: fourier-backbone-landscape
title: Vicuna-13B 两阶段训练 Fourier-256 与 Fourier-64
stage: Tier 2 静态方案，训练未运行
finding: ''
next_step: 确认 gpu41 资源和首档预算，授权后准备全量资产并短步测速。
---

# E007 · Fourier-LLaVA-1.5-13B

从 Vicuna-13B 和 CLIP-336 出发，为 256 和 64 个视觉 token 分别完成特征对齐、指令微调和完整权重导出。

[主计划与交付命令](PLAN.md) · [论文与权重核查](SOURCES.md) · [全量数据](DATA.md) · [训练环境与源码审计](TRAINING.md) · [资产版本](assets.lock.json) · [启动脚本](run.sh)
