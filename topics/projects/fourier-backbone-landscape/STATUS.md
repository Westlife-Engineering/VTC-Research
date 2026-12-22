---
topic_id: "fourier-backbone-landscape"
category: "project"
status: "active"
execution_milestone: "bounded-repro-verified"
started: "2026-11-30"
updated: "2026-12-23"
title: "Fourier 压缩主干全景"
next_step: "E010 六库主实验已完成，审阅频带定位与 AP 分歧。面积分组和 E008 长训暂缓。"
---

# Fourier 压缩主干全景 · 当前状态

**2026-12-23 · 当前处置** [E010 六库主实验已完成](experiments/E010-defect-frequency-localization/REPORT.md)。两套冻结编码器各评价 56,500 张有效异常图。低频在 12 个模型与数据集组合的平均 AUROC 均高于随机排序。DINOv2 中低频在 LOCO 上相对低频提高 AUROC、降低 AP。先审阅差异与反例，面积分组和 E008 长训继续暂缓。

**前轮 · 2026-12-23** [E010 五频带定位计划](experiments/E010-defect-frequency-localization/PLAN.md) 已确认。gpu41 权重与数据已核验，实验未运行。缺陷面积分组留待后续。

**2026-12-22 · E009** [E009 MMAD 七任务完成](experiments/E009-industrial-ad/MMAD7-REPORT.md)。11 组各 39,670 题，原三项预测全部复用。Fourier 双图各 256 行得 68.35%，比完整参考高 0.65 个百分点。相对无参考描述提高 3.45、定位下降 1.46 个百分点。缺陷选格覆盖与作答存在任务差异，频域诊断尚不能解释参考压缩的收益。

**前轮 · 2026-12-22** [E009 MMAD 补测和官方重评分已完成](experiments/E009-industrial-ad/MMAD-REPORT.md)。11 组各 17,863 题，官方与 E001 主解析逐题一致。Fourier 压缩参考图后三任务均分提高 1.27 个百分点，双图 512 行与单图 Vanilla 576 行的均分差区间跨零。待审阅判别收益与定位损失。

**前轮 · 2026-12-22** [E009 两库单图已完成](experiments/E009-industrial-ad/REPORT.md)。同为 256 行，VisA 上 P61 相对 Fourier 微小检出净增 81 张、误报多 7 张。MVTec AD 净增 10 张、误报多 2 张，微小召回差区间跨零。待决定是否另取独立批次复核。E008 长训继续暂缓。

**历史诊断** 研究者于 2026-12-06 结束本轮诊断。正式报告的主表采用原版方法，RefCOCO 依标准 UNC val 及原图坐标评分。位置映射、A1 和 ScienceQA 裁剪变体单独记录。

**执行与资源** E002 已达到 `bounded-repro-verified`。E003–E005 已完成本轮有界评测及验收。gpu39 的历史记录标为 `ready`，最近收尾的 CPU 重评分通过。E001 已完成 Qwen Stage 1、Stage 2A 及单页测速。各实验的独立状态和证据见[实验索引](experiments/README.md)。

gpu41 单卡 RTX 3090 延迟重测已验收，效率主表采用同卡 Vanilla 锚点。受前置 CUDA profiler 影响的 16/64-token 组合已重测。[E002](experiments/E002-llava-fourier-budget-sweep/REPORT.md) · [E003](experiments/E003-llava-baseline-comparison/REPORT.md)

2026-12-10，E006 的 gpu41 LLaVA-1.5-13B 双臂 GQA 与 OCRBench 250 题配对通过验收。场景问答两规模均降低 8.0 pp，异形文字的 7B 增益在 13B 收至持平。[规模对照](experiments/E002-llava-fourier-budget-sweep/REPORT.md#7b--13b-质量对照) · [E006 执行和证据](experiments/E006-llava-13b-ocrbench/REPORT.md)

2026-12-10，E006 的 OCRBench 全量补测已验收。合并原 250 题和新增 750 题，13B 全量为 337→310 / 1,000（−2.7 pp）。[全量对照与证据](experiments/E006-llava-13b-ocrbench/REPORT.md#ocrbench-v1-全量汇总)

**下一步** 待研究者决定论文提示校准，以及何时恢复 VisionZip 选点比较、RefCOCO 全量诊断、CDPruner 剩余差距归因和 ScienceQA 历史环境复跑。

**2026-12-10 · E007 微调准备就绪** 在 gpu41 从 Vicuna-13B 为 256、64 token 各自执行全量 558K 对齐和 665K 两轮指令微调。Vicuna-13B（9 文件校验通过）、全量 558K + 665K 数据（全图 PIL 解码 0 缺失/0 损坏，共 97 GiB）与 `~/vtc-envs/e007-train` 环境均已验收就绪；已进入 Tier 3 4×3090 短跑与 256 档 Stage 1 执行，尚未验收。[E007 计划](experiments/E007-llava-13b-finetune/PLAN.md)

**2026-12-12 · E008 完成双机摸底并暂缓长训** gpu39（FP16+CPUAdam）与 gpu41（8×3090 BF16，ZeRO-3 65.5 s/步、ZeRO-2 52.9 s/步）均完成有界短跑；gpu41 已验收全量 738,590 条单图 `LLaVA-NeXT-Data`（52.76 GiB）与完整 3B ZeRO-3 断点/导出闭环，并修复 `transformers 4.51.3` 视觉 SDPA $O(L^2)$ 稠密掩码（CPU 三档 parity 通过，GPU 提速未复测）。因无 NVLink（NCCL 2.30 GB/s）下全量训练仍需数天连续占卡，暂缓正式开训，保留本分支待大显存 NVLink 节点复用。[E008 计划](experiments/E008-qwen25vl-3b-fourier-finetune/PLAN.md) · [实测记录](experiments/E008-qwen25vl-3b-fourier-finetune/FEASIBILITY-SMOKE.md)

[经验证的主要发现](FINDINGS.md) · [跨实验综合](reports/research-synthesis.md)

[迁移前的权威状态与审查记录](history/decisions.md)
