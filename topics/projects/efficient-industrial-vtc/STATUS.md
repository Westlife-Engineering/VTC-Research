---
topic_id: efficient-industrial-vtc
title: 工业多任务质检的高效视觉压缩
category: project
status: active
execution_milestone: smoke-passed
started: '2026-12-19'
updated: '2026-12-20'
next_step: 完成 E001 独立下游评测和同卡计时。Real-IAD 搁置，E002 与 E003 做接口和单元核验。
---

# 当前决定

**2026-12-20 · Tier 3，gpu41。** 按[数据约定](experiments/README.md#数据获取)与本轮授权运行。[Real-IAD](assets/REAL-IAD.md)未取得可验证的原件，已搁置。跳过相应自动题、精标、正式干预和训练。MMAD 与母库限原有评测，不能借作开发、建库或训练。历史工程回看沿用旧库与旧清单。

[E001 执行锁](experiments/E001-lightweight-routing/FALLBACK.md)记录两图预算、分母、选格和时间边界。[补充对照](experiments/E001-lightweight-routing/SENSITIVITY.md)处理独立审查发现的成本差异。[VisionSelector](experiments/E001-lightweight-routing/visionselector/README.md)与[历史有库动作](experiments/E001-lightweight-routing/bank/README.md)已核对。可用评测资源 ready，开发输入冒烟 passed。公开评测和配对计时正在执行，首批计时包含待重跑的设备告警。尚未汇总正式成绩。

[E002](experiments/E002-defect-context/PLAN.md) 与 [E003](experiments/E003-real-iad-scorer/PLAN.md) 的真实数据资源 blocked，真实实验 not-run，最近真实运行 n/a。算法与拆分检查单列，不能推断机制或迁移。S1–S3 未满足前置条件。E004 待做，E005 与中层剪枝暂缓。

## 历史

**2026-12-20 · Tier 2 计划修订。** 两档优先，先查 Real-IAD，再按可用数据分工。现已获得 Tier 3 执行授权。

**2026-12-20 · 初版实验安排。** 原先打算按 E001、E002、E003 顺序进行，1/8 为备选。此次将 S0 提前，以便 E002 在学习式选格上检验机制。两档压缩强度均正式比较，原分辨率固定 192 行仍不安排。

**2026-12-19 · Tier 1 Method 选题待审。** 本次授权截至段 E。[综述](literature/LITERATURE.md)覆盖经典工作与近半年快检，通用蒸馏、逐问选格和缓存已有强近邻。[候选审计](IDEAS.md)优先建议检查缩图遗漏差异，其次是槽位属性读回，多灯待核可见性。待审阅选定后再决定是否进入先导设计，原三份草案与执行边界保留。

**立项时的草案安排**（2026-12-19）。新立独立项目，研究单位为一件产品及其检查任务。候选机制是利用廉价视觉信号和预先知道的检查项，一次选出多问共用的视觉行。先验证固定压缩的失败场景与时间余量。旧项目 P61 在这里仅作冻结参照，保留原项目的历史决定和文件。
