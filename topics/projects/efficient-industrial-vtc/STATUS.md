---
topic_id: efficient-industrial-vtc
title: 工业多任务质检的高效视觉压缩
category: project
status: active
execution_milestone: small-scale-eval-done
started: '2026-12-19'
updated: '2026-12-21'
next_step: 保留等时缩图与逐格 S0 对照。先核对 32 件实物的结构与关系真值，再估算正式评测需要的样本量。
---

# 当前决定

**2026-12-21 · Tier 3，gpu41。** E001、E002 和 E003 本轮 S0 可执行项目已完成。[跨实验结论](FINDINGS.md)与[实验登记](experiments/README.md)列出实测和适用范围。下表数字为 `local-measurement`，决定为 `workspace-inference`。维持 `small-scale-eval-done`。自动题和短答时延均已实测，正式多任务质量仍未判定。

| 工作 | 证据与限制 | 决定 |
|---|---|---|
| [E001 路由](experiments/E001-lightweight-routing/REPORT.md) | 单图短答 16 档中 14 档达到时延条件，兼与冻结缩图等时的 3 档答题差区间均含零。MMAD 双图 DIV 留 72 行，节时伴随定位退化 | 保留缩图。没有满足全部条件的原分辨率复验候选，停止扩库与门限搜索 |
| [E002 干预](experiments/E002-defect-context/REPORT.md) | 两批各 96 对。两个学习式起点各两档在各自可编辑样本上均见删除缺陷格的定位损失。补入遗漏缺陷格未稳定改善逐格 S0。该头 72 行复核误报率相对 Full 增加 17.71 个百分点 | 预定逐格头保留作诊断。[三头设计组补查](experiments/E002-defect-context/RESIDUAL-DESIGN.md)不改变独立复核的权重 |
| [E003 训练](experiments/E003-real-iad-scorer/REPORT.md) | 三种子验证损失低谷在第 3–5 轮。种子 42 异卡重训按修订规则实际在第 20 轮停止。原 140 轮和召回选模结果保留 | 采用种子 42 逐格头第 4 轮。按[本轮范围](experiments/E003-real-iad-scorer/PLAN.md#4小规模-s0-训练与停止条件)不扩展训练或启用整类留出 |

下一步优先[双人盲核](experiments/E002-defect-context/MANUAL.md)。32 件独立实物的 64 条草稿和两份离线表单已复核，尚无人工回执。结构、关系、人工确认的参照与保护区、同图缺陷与结构联合正确率均缺测。先核实题目可答性、视觉依赖和标注一致性，之后为独立实物评测估算样本量。S1–S3 缺少进入条件。E004 待做，E005 与中层剪枝暂缓。

## 历史

**2026-12-21 执行中的记录，已由上文取代。**

**2026-12-21 · Tier 3，gpu41。** 研究者补齐 1024² 数据后，[核验通过](experiments/E003-real-iad-scorer/results/DATA.md)。24 类内，复核组与训练、验证、校准及设计实物[逐项确认无交叉](experiments/E002-defect-context/REVIEW.md#复核名册与实物隔离)。设计组与 S0 验证组有一件正常实物的不同视角，另报去掉整对的结果。6 类整类留出保持封存。MMAD 已有公开结果只做独立描述，不用于选型。下列数字为 `local-measurement`。

| 工作 | 已验证的范围 | 后续条件 |
|---|---|---|
| [E001](experiments/E001-lightweight-routing/REPORT.md) | [MMAD 下游](experiments/E001-lightweight-routing/results/qa/)与历史工程回看单列。Real-IAD 设计组 566 道自动题、[24 类正常库](experiments/E001-lightweight-routing/REALBANK.md)和缩图校准完成。末位投影自然生成已有 14/16 个配置[通过短答时延门槛](experiments/E001-lightweight-routing/MONITOR-SENSITIVITY.md) | 补齐双投影、分段和同题质量，检验等时缩图。时延通过不等于多任务通过 |
| [E002](experiments/E002-defect-context/REPORT.md) | 设计组 96 对上，三起点各两档均出现移除缺陷格相对普通格的定位损失。较严匹配后每组只有 0–2 件可比。已[冻结判据和取样](experiments/E002-defect-context/REVIEW.md) | 按相同方法在独立的 96 对实物上复核。另查不同训练轮次。自动题不足以确认背景干扰或结构保持 |
| [E003](experiments/E003-real-iad-scorer/VALGATE.md) | 4,096 训练视角和 512 验证视角。三个头各 140 轮均已完成。验证 BCE 在 3–5 轮附近达到早期低谷，后期在可见缺陷图上升 | 按研究者修订，以验证损失窗口判定停止，最低单点选权重。只交付已核验的逐格头第 4 轮给 E002，原召回率选模另列 |

当前缺少双人独立精标，关系、结构、同图联合正确率和需人工确认的区域缺测。遵循 [S0 范围](experiments/E003-real-iad-scorer/PLAN.md#4小规模-s0-训练与停止条件)，本轮不启动 S1–S3、下游训练验收、中层特征或整类留出评测。E004、E005 保持原安排。

**2026-12-20 · Tier 3，gpu41。** 按[数据约定](experiments/README.md#数据获取)与本轮授权运行。[Real-IAD](assets/REAL-IAD.md)未取得可验证的原件，已搁置。跳过相应自动题、精标、正式干预和训练。MMAD 与母库限原有评测，不能借作开发、建库或训练。历史工程回看沿用旧库与旧清单。

[E001 执行锁](experiments/E001-lightweight-routing/FALLBACK.md)记录两图预算、分母、选格和时间边界。[补充对照](experiments/E001-lightweight-routing/SENSITIVITY.md)处理独立审查发现的成本差异。[VisionSelector](experiments/E001-lightweight-routing/visionselector/README.md)与[历史有库动作](experiments/E001-lightweight-routing/bank/README.md)已核对。可用评测资源 ready，开发输入冒烟 passed。公开评测和配对计时正在执行，首批计时包含待重跑的设备告警。尚未汇总正式成绩。

[E002](experiments/E002-defect-context/PLAN.md) 与 [E003](experiments/E003-real-iad-scorer/PLAN.md) 的真实数据资源 blocked，真实实验 not-run，最近真实运行 n/a。算法与拆分检查单列，不能推断机制或迁移。S1–S3 未满足前置条件。E004 待做，E005 与中层剪枝暂缓。

**2026-12-20 · Tier 2 计划修订。** 两档优先，先查 Real-IAD，再按可用数据分工。现已获得 Tier 3 执行授权。

**2026-12-20 · 初版实验安排。** 原先打算按 E001、E002、E003 顺序进行，1/8 为备选。此次将 S0 提前，以便 E002 在学习式选格上检验机制。两档压缩强度均正式比较，原分辨率固定 192 行仍不安排。

**2026-12-19 · Tier 1 Method 选题待审。** 本次授权截至段 E。[综述](literature/LITERATURE.md)覆盖经典工作与近半年快检，通用蒸馏、逐问选格和缓存已有强近邻。[候选审计](IDEAS.md)优先建议检查缩图遗漏差异，其次是槽位属性读回，多灯待核可见性。待审阅选定后再决定是否进入先导设计，原三份草案与执行边界保留。

**立项时的草案安排**（2026-12-19）。新立独立项目，研究单位为一件产品及其检查任务。候选机制是利用廉价视觉信号和预先知道的检查项，一次选出多问共用的视觉行。先验证固定压缩的失败场景与时间余量。旧项目 P61 在这里仅作冻结参照，保留原项目的历史决定和文件。
