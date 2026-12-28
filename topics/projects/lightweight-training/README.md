# Lightweight Training · 工业视觉路由与轻量适配

**同一张工件图里，哪些细节必须留下，哪些信息经过轻量训练就能读出来，哪些内容还会干扰判断？** 以单轮工业问答为入口，研究视觉压缩后的类型、位置、归属与正常误报。训练阶段的安排服务于这个问题。

- [2026-12-28 执行与交接](experiments/E001-routing-adaptation/records/EXECUTION-WINDOW.md) · [训练端点表](experiments/E001-routing-adaptation/records/SCALE-ENDPOINTS.md) · [逐件保留与损失](experiments/E001-routing-adaptation/records/BUDGET-CARRY.md) · [专项时长与误报](experiments/E001-routing-adaptation/records/SPECIALIST-DURATION.md)
- [E001 开发结果与反例](experiments/E001-routing-adaptation/REPORT.md) · [运行与证据索引](experiments/E001-routing-adaptation/results/runs.jsonl)
- [E001 主计划](experiments/E001-routing-adaptation/PLAN.md)　3.67M MLP 起步，比较 Adapter 容量和结构对 Routing 排名的影响。
- [如何判断训练是否充分](experiments/E001-routing-adaptation/records/TRAINING-DIAGNOSIS.md) · [训练与损失](experiments/E001-routing-adaptation/TRAINING.md) · [最终对照与评测](experiments/E001-routing-adaptation/EVALUATION.md)
- [Routing 怎么实施](experiments/E001-routing-adaptation/ROUTING.md)　1-shot 主实验与 2-shot 扩展，R69 迁移对照，选点、合并、弹性、表达、动作与自主机制。
- [训练优化与数据规模](experiments/E001-routing-adaptation/records/TRAINING-DIRECTION.md)　[文献依据](literature/training-recipes.md) · [拟合曲线](experiments/E001-routing-adaptation/records/FIT-CURVES.md) · [训练覆盖](experiments/E001-routing-adaptation/records/SCALE-INVENTORY.md) · [实际监督量](experiments/E001-routing-adaptation/results/supervision_ledger.csv)
- [探索树](experiments/E001-routing-adaptation/TREE.md)　从哪里分叉，何时交叉、暂存、回溯。
- [训练数据](experiments/E001-routing-adaptation/DATA.md)　用 Real-IAD 生成单图题、同题配对和路由监督，附工业论文的数据来源。
- [数据、资源与复验](experiments/E001-routing-adaptation/README.md) · [方法依据](literature/training-and-routing.md) · [同图预算交换](literature/budget-crossover.md) · [邻域与取景](literature/context-geometry.md) · [状态](STATUS.md) · [实验索引](experiments/README.md)

独立于 industrial-ad-evidence 的 E002。问题来自[工业 Routing 复盘](../industrial-routing-review.md)和 [GPU39 已完成的 E001](../industrial-ad-evidence/FINDINGS.md)。复用[工业质检的训练数据与评估方式](../efficient-industrial-vtc/experiments/MLLM-EVALUATION.md)，单独登记样本、代码、模型与运行记录。
