---
topic_id: fourier-anomaly-detection
title: Fourier Anomaly Detection
category: project
status: active
execution_milestone: bounded-repro-verified
started: '2026-12-25'
updated: '2026-12-26'
next_step: gpu39 接续 E002 的 FP32 开发验证。gpu41 待启动 E003 自适应贪心路由的骨架消融和自主迭代。
---

# 状态

**[E003 自适应贪心路由](experiments/E003-recursive-routing/README.md)** 已登记，等待研究者在 gpu41 发出启动指令。执行里程碑 `not-run`，资源 `unchecked`，最近运行 `n/a`。按图弹性和贪心是研究核心，频域算子按证据取舍。以下 E002 的范围只约束其自身后续研究。

2026-12-26 · **E001 和 E002 均已在 gpu41 完成 P0–P3。** E001 的微小图召回率按图判断是否报警。E002 的固定窗覆盖率按区域判断是否至少一半入窗。两者分母不同，不能直接比较百分比。

- **E001 保留中档 M。** 固定 M 档正常参考和第 16 块，确认集两库等权的微小图召回率为 26.29%，正常误报率为 8.02%。升至 H 在 MVTec AD 2 新类别与 Real-IAD 同类新工件上效果相反。H 相对同网格放大对照 U 的像素 AP 高 1.17 个百分点，微小图召回未可靠提高。暂不统一升档，也不能承诺低档不劣。[结论与边界](FINDINGS.md) · [报告](experiments/E001-resolution-sensitivity/REPORT.md) · [证据](experiments/E001-resolution-sensitivity/results/README.md)
- **E002 只保留 M 档幅谱白化作为固定双窗定位候选。** 每图必选两窗、名义总面积 10% 时，它对梯度的微小区域半覆盖率提高 7.08 个百分点，95% 同时区间为 [+0.08, +14.51]。这是八项中唯一通过确认的比较。Real-IAD 的完全漏窗率反而上升 1.13 个百分点。按需开窗八项均未通过，不推荐用于独立报警。[八项复核](experiments/E002-signal-localization/results/P3/DETAILS.md) · [开发全表](experiments/E002-signal-localization/results/DEVELOPMENT.md)
- **开发探索。** 对正常参考图，保留匹配位置与参考图的对应关系有助于定位。真实分带相对总能量和乱带的独有贡献仍缺证据。两项实验的共同遗漏和独有覆盖已按同一批区域核对。没有验证联用或模型加速。[综合分析](experiments/E002-signal-localization/EXPLORATION.md) · [E001 最终对账](experiments/E002-signal-localization/LATE-CROSS.md)

**下一步在 gpu39 接手 E002。** 先用原精度核对开发输入与显存，再检验局部频带与强度、匹配正常块后的谱差，以及同图背景排序。仅在开发组探索，四档分辨率独立，确认集保持冻结，暂不研究路由。[从 main 开始](experiments/README.md#gpu39) · [2080 Ti 评估](experiments/E002-signal-localization/MIGRATION.md)

本次 Tier 3 的有界验证仅涵盖锁定的本地对照。两库均有历史暴露限制，不能视为外部盲测。gpu41 执行时资源为 `ready`，最近运行 `passed`，两项实验进程均已结束。gpu39 资源与运行尚待核验。

## 决策历史

- 2026-12-25 完成[频域调研](literature/LITERATURE.md)和[分辨率核查](literature/RESOLUTION-REVIEW.md)，当时处于静态准备阶段，先审阅 [E001](experiments/E001-resolution-sensitivity/PLAN.md) 的样本与档位设计，暂缓方法筛选。
- 2026-12-25 E001 在 P0 后按指示暂停，获准继续后完成流程检查和[三类首轮](experiments/E001-resolution-sensitivity/P2a.md)。
- 2026-12-26 E001 在[七类开发](experiments/E001-resolution-sensitivity/P2b.md)锁定 M，随后完成留出确认，按协议停止。P2b 短答计时及以后只在 0 号卡运行，CPU 读出并发经等值核验。[执行记录](experiments/E001-resolution-sensitivity/DIAGNOSTICS.md)
- 2026-12-26 按 [E002 定稿](experiments/E002-signal-localization/PLAN.md) 在 gpu41 完成四档独立开发和冻结复核。未在确认数据上重新挑选参数或对手。
- 2026-12-26 在完成[补充研究](experiments/E002-signal-localization/ADDITIONAL-RUNS.md)后结束 gpu41 批次，剩余问题交接到 2080 Ti。
