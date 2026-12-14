---
topic_id: "block-local-freq-spatial-vtc"
category: "survey"
status: "completed"
execution_milestone: "bounded-repro-verified"
started: "2026-12-02"
updated: "2026-12-09"
title: "并行方向 2 · 分块局部频空混合压缩"
next_step: "首轮发布路径全量验收完成。Bifocal OCRBench 128 档与论文的 38 分差距待原评测记录对账。"
---

# 并行方向 2 · 分块局部频空混合压缩 · 当前状态

**当前处置** **已完成**（宽调研及核心消融深读通过终审）

**首轮官方复现的执行与资源** `bounded-repro-verified` · 资源 `ready`

2026-12-14　[工业 Routing 实验导读](../../projects/industrial-visual-routing/reports/阅读导引.md)收录独立项目 `industrial-visual-routing` 的四库结果。gpu41 已完成[原计划](designs/06-GPU41-INDUSTRIAL-ROUTING/PLAN.md) 773 项和 SDPA 补测 325 项。下一轮建议在相同误报和时间预算下比较保形输入、区域配额与局部重读。[实验登记与汇总](../../projects/industrial-visual-routing/README.md)已归档，原始记录保留在 gpu41。

2026-12-09 单卡延迟补测验收 81 项。Bifocal 128 档在 TextVQA 的 prefill/TTFT 为 2.52×/1.79×，S²Prune 64 档在 POPE 的对应结果为 3.31×/1.32×。各自在 gpu41 同卡配对 576 dense，论文计时边界、GPU 和样本差异见报告。[单卡延迟报告](experiments/REPORT-GPU41-LATENCY.md)

2026-12-08 获得 Tier 3 授权后，两套官方发布入口在 gpu41 完成首轮全量评测。Bifocal 在 OCRBench 得到 314 / 224，在 RefCOCO testA 得到 64.416% / 65.706%（576 / 128）。S²Prune 在 MMBench EN dev 得到 84.546% / 87.387%（64 / 本机 dense）。每档逐题样本、预算与聚合分数均通过回读核对。OCRBench 128 档比论文表值低 38 分，配对诊断发现该档对短答提示敏感，论文实际提示仍待原记录确认。[gpu41 对账及证据](experiments/REPORT-GPU41.md)

同日早先的只读核查已锁定[资产](experiments/ASSETS.md)和[首轮协议](experiments/PLAN.md)，以两种发布基线替代工业四臂作为首批运行。原始工业方案保存在研究设计。

59 篇广度矩阵，25 个编号共 28 篇逐篇核读消融和附录。锁定同选区、同槽数和等训练的空间对照，工业质量与 TTFT 待实测。首轮 MLLM 本路入库 12 篇、复用 2 篇、S068 缺原件；本轮补读只列 7 页增强建议。[消融深读与横表](literature/01B-DEEP-ABLATION-DOSSIER.md) · [中文导读](literature/READABLE-GUIDE.md) · [四项实验设计](designs/04-RESEARCH-OPPORTUNITIES.md)

[迁移前的权威状态与审查记录](history/versions/STATUS.md)
