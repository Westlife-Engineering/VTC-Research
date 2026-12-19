---
topic_id: efficient-industrial-vtc
title: 工业多任务质检的高效视觉压缩
category: project
status: active
execution_milestone: not-run
started: '2026-12-19'
updated: '2026-12-20'
next_step: E001 双档与 E003 S0 并行准备，E002 在均匀与学习式选格上复验。S1–S3 依结果再定。E004 待做，E005 暂缓。
---

# 当前决定

**2026-12-20 · Tier 2 计划修订。** 本次只更新计划，不执行实验。后续按[数据获取约定](experiments/README.md#数据获取)复用已有数据，能直接获取的按需下载，拿不到就跳过相关部分，继续其余工作。优先尝试 Real-IAD 1024²。先做自动题，32 件精标并行准备，正式样本量另行确定。以[下游问答](experiments/MLLM-EVALUATION.md)与完整回答时间共同验收。

[E001](experiments/E001-lightweight-routing/PLAN.md)在 672² 测 1/3 和 1/8，原分辨率仅补入围方法。与 [E003](experiments/E003-real-iad-scorer/PLAN.md) 的掩码监督 S0 三个小头并行准备，7B 冻结。[E002](experiments/E002-defect-context/PLAN.md)在 Uniform、VisionSelector 和 S0 上复验，再决定后续训练目标。E004 待做，E005 与中层剪枝暂缓。

目标 gpu41 RTX 3090。按[排程](experiments/README.md)记录实际用量，GPU 小时、墙钟与磁盘不设固定上限。本项目资源 requirements-listed，执行 not-run，最近运行 n/a。运行前仍需落实数据权限、协议、运行授权与共享基线。

## 历史

**2026-12-20 · 初版实验安排。** 原先打算按 E001、E002、E003 顺序进行，1/8 为备选。此次将 S0 提前，以便 E002 在学习式选格上检验机制。两档压缩强度均正式比较，原分辨率固定 192 行仍不安排。

**2026-12-19 · Tier 1 Method 选题待审。** 本次授权截至段 E。[综述](literature/LITERATURE.md)覆盖经典工作与近半年快检，通用蒸馏、逐问选格和缓存已有强近邻。[候选审计](IDEAS.md)优先建议检查缩图遗漏差异，其次是槽位属性读回，多灯待核可见性。待审阅选定后再决定是否进入先导设计，原三份草案与执行边界保留。

**立项时的草案安排**（2026-12-19）。新立独立项目，研究单位为一件产品及其检查任务。候选机制是利用廉价视觉信号和预先知道的检查项，一次选出多问共用的视觉行。先验证固定压缩的失败场景与时间余量。旧项目 P61 在这里仅作冻结参照，保留原项目的历史决定和文件。
