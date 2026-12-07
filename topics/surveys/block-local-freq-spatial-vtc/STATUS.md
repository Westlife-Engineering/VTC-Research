---
topic_id: "block-local-freq-spatial-vtc"
category: "survey"
status: "completed"
execution_milestone: "not-run"
started: "2026-12-02"
updated: "2026-12-08"
title: "并行方向 2 · 分块局部频空混合压缩"
next_step: "按 gpu41 官方协议复现 Bifocal（质量多卡并行）与 S²Prune（质量双卡防 OOM + 本机 dense，单卡延迟遇 OOM 跳过）。"
---

# 并行方向 2 · 分块局部频空混合压缩 · 当前状态

**当前处置** **已完成**（宽调研及核心消融深读通过终审）

**执行与资源** `not-run` · 资源 `requirements-listed`

2026-12-08 按研究者决定将首轮改为 gpu41 上的[官方基线复现](experiments/PLAN.md)（Bifocal 质量评测多卡数据并行；S²Prune 质量评测双卡模型并行防 OOM 并补本机 dense 对照；单卡延迟测量遇 OOM 直接跳过；放宽非核心流程限制由执行 agent 现场统筹）。此前固定选区的工业四臂方案留在研究设计。已登录 gpu41 查明卡况、磁盘和缓存，校验已有权重与 OCRBench，核实新文件的镜像入口；本次为只读核查。[资产清单](experiments/ASSETS.md) · [参考命令](experiments/RUNBOOK.md)

59 篇广度矩阵，25 个编号共 28 篇逐篇核读消融和附录。锁定同选区、同槽数和等训练的空间对照，工业质量与 TTFT 待实测。首轮 MLLM 本路入库 12 篇、复用 2 篇、S068 缺原件；本轮补读只列 7 页增强建议。[消融深读与横表](literature/01B-DEEP-ABLATION-DOSSIER.md) · [中文导读](literature/READABLE-GUIDE.md) · [四项实验设计](designs/04-RESEARCH-OPPORTUNITIES.md)

[迁移前的权威状态与审查记录](history/versions/STATUS.md)
