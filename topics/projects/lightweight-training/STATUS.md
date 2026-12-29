---
topic_id: lightweight-training
title: Lightweight Training · 工业视觉路由与轻量适配
category: project
status: active
execution_milestone: small-scale-eval-done
started: '2026-12-28'
updated: '2026-12-29'
next_step: E002 发现池深入与补查完成，由本地决定 Routing 提炼和复查组范围。
---

# 当前决定

2026-12-29 · Tier 3 · E002 发现池深入与自主补查完成，最近运行 passed。180 对主表、两批机制对照与三个补实验方向均已留证。AD 坐标迁移尚未稳定胜过 Global，真实参考的配对分差优势在区内置换后仍在。两类复查组保持封存，本地决定后续 Routing 提炼。[深入报告](experiments/E002-model-guided-routing/REPORT-DEEP.md) · [集中讨论](experiments/E002-model-guided-routing/BRAINSTORM.md)

2026-12-28 · Tier 2 · [E001 计划](experiments/E001-routing-adaptation/PLAN.md)待审阅。首轮主力从 0.92M 调为 **3.67M 残差 MLP**，三档 MLP 和近等参数的单层 Transformer 同题比较，观察路由排名后再定后续结构。Real-IAD 以 1-shot 起步，2-shot 单列。先做大量路由探索和代表方案成对短调，有潜力再进[最终评测](experiments/E001-routing-adaptation/EVALUATION.md)。工业教师暂不启动。

E002 文献 partial，资源 ready（本次运行时），冻结推理与离线评分可复核，见[代码、环境和运行记录](experiments/E002-model-guided-routing/RUNBOOK.md)。E001 状态由其独立工作树另行核实。

## 历次决定与计划复核

2026-12-29 · Tier 3 · [E002 试跑计时](experiments/E002-model-guided-routing/REPORT.md)已验收，执行 small-scale-eval-done，最近运行 passed。gpu41 两卡从首个任务到最后一组共 20 分 21 秒。 当时停在冻结首轮，后续授权见 E002 深入报告。

2026-12-28 · E002 · verified（静态）。[旧划分](../efficient-industrial-vtc/experiments/E003-real-iad-scorer/realiad/freeze.py#L320)的 train 清单只有抽样视角，[旧冲突扫描](../efficient-industrial-vtc/experiments/E002-defect-context/diagnostics/cohort.py#L366)只看 design。已改为在锁定目录内筛 train、全组查冲突。[原二元评分](../efficient-industrial-vtc/experiments/E002-defect-context/diagnostics/analysis.py#L189)依赖校准线，首轮只取生成答案。两份历史品类表重算与配置一致，18 种读法各计一次。实际配对数、回放和干预耗时已在首轮核验。

2026-12-28 · [最终对照](experiments/E001-routing-adaptation/PLAN.md#各阶段和谁比)（静态复核）。[旧角色划分](../efficient-industrial-vtc/experiments/E003-real-iad-scorer/realiad/freeze.py#L156)中整类留出没有正常库，[支持规则](experiments/E001-routing-adaptation/DATA.md#正常参考怎样锁定)已区分同类复核与新品支持。单字段干扰项可能从选项频率暴露答案，改用完整组合题。两项均待实际清单检查。

2026-12-28 · verified（静态）。[Routing](experiments/E001-routing-adaptation/ROUTING.md) 已将报警变化与具体属性辨认拆开，用按题型固定策略检验逐图分派，并纠正旧双图入口保留整张参考的问题。[数据方案](experiments/E001-routing-adaptation/DATA.md) 改从完整开发目录另建同件对，旧设计子集缺不可见视角。[训练计划](experiments/E001-routing-adaptation/PLAN.md) 按整个更新批次归一，空配对不进梯度统计。实际可配件数、两槽行数、整批与分次梯度一致性仍待运行核验。
