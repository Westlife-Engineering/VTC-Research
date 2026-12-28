---
topic_id: lightweight-training
title: Lightweight Training · 工业视觉路由与轻量适配
category: project
status: active
execution_milestone: not-run
started: '2026-12-28'
updated: '2026-12-28'
next_step: 审阅 E001 的预热对照、证据分配与专项训练方案。
---

# 当前决定

2026-12-28 · Tier 2 · [E002 首轮计划](experiments/E002-model-guided-routing/PLAN.md)已细化到[抽样、题面与评分](experiments/E002-model-guided-routing/README.md)和[小试配置](experiments/E002-model-guided-routing/pilot.json)。下一步由执行端准备代码和数据，冻结两模型，跑一轮后停。以八个方向的有效样本、同题得失、稳定性与分项耗时决定后续基础实验。Routing 规律在本地提炼。E001 的独立探索安排保留。

2026-12-28 · Tier 2 · [E001 计划](experiments/E001-routing-adaptation/PLAN.md)待审阅。首轮主力从 0.92M 调为 **3.67M 残差 MLP**，三档 MLP 和近等参数的单层 Transformer 同题比较，观察路由排名后再定后续结构。Real-IAD 以 1-shot 起步，2-shot 单列。先做大量路由探索和代表方案成对短调，有潜力再进[最终评测](experiments/E001-routing-adaptation/EVALUATION.md)。工业教师暂不启动。

文献 partial，代码入口 docs-browsed，资源 requirements-listed，执行 not-run，最近运行 n/a。当前只做本地设计。按[仓库约定](../../../AGENTS.md)在共享基线确认编号、核对目标端状态并获执行授权后方可启动。

## 计划复核

2026-12-28 · E002 · verified（静态）。[旧划分](../efficient-industrial-vtc/experiments/E003-real-iad-scorer/realiad/freeze.py#L320)的 train 清单只有抽样视角，[旧冲突扫描](../efficient-industrial-vtc/experiments/E002-defect-context/diagnostics/cohort.py#L366)只看 design。已改为在锁定目录内筛 train、全组查冲突。[原二元评分](../efficient-industrial-vtc/experiments/E002-defect-context/diagnostics/analysis.py#L189)依赖校准线，首轮只取生成答案。两份历史品类表重算与配置一致，18 种读法各计一次。实际可配对数、比较行回放与干预耗时待小试核验。

2026-12-28 · [最终对照](experiments/E001-routing-adaptation/PLAN.md#各阶段和谁比)（静态复核）。[旧角色划分](../efficient-industrial-vtc/experiments/E003-real-iad-scorer/realiad/freeze.py#L156)中整类留出没有正常库，[支持规则](experiments/E001-routing-adaptation/DATA.md#正常参考怎样锁定)已区分同类复核与新品支持。单字段干扰项可能从选项频率暴露答案，改用完整组合题。两项均待实际清单检查。

2026-12-28 · verified（静态）。[Routing](experiments/E001-routing-adaptation/ROUTING.md) 已将报警变化与具体属性辨认拆开，用按题型固定策略检验逐图分派，并纠正旧双图入口保留整张参考的问题。[数据方案](experiments/E001-routing-adaptation/DATA.md) 改从完整开发目录另建同件对，旧设计子集缺不可见视角。[训练计划](experiments/E001-routing-adaptation/PLAN.md) 按整个更新批次归一，空配对不进梯度统计。实际可配件数、两槽行数、整批与分次梯度一致性仍待运行核验。
