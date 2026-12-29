# Lightweight Training · 工业视觉路由与轻量适配

**同一张工件图里，哪些细节必须留下，哪些信息经过轻量训练就能读出来，哪些内容还会干扰判断？** 以单轮工业问答为入口，研究视觉压缩后的类型、位置、归属与正常误报。训练阶段的安排服务于这个问题。

- E002 已完成 180 对发现池主表、两批机制干预及自主补查。[深入试验报告](experiments/E002-model-guided-routing/REPORT-DEEP.md) · [讨论与迭代](experiments/E002-model-guided-routing/BRAINSTORM.md) · [首轮计时](experiments/E002-model-guided-routing/REPORT.md)
- [E001 主计划](experiments/E001-routing-adaptation/PLAN.md)　3.67M MLP 起步，比较 Adapter 容量和结构对 Routing 排名的影响。
- [训练与损失](experiments/E001-routing-adaptation/TRAINING.md) · [最终对照与评测](experiments/E001-routing-adaptation/EVALUATION.md)
- [Routing 怎么实施](experiments/E001-routing-adaptation/ROUTING.md)　1-shot 主实验与 2-shot 扩展，R69 迁移对照，选点、合并、弹性、表达、动作与自主机制。
- [探索树](experiments/E001-routing-adaptation/TREE.md)　从哪里分叉，何时交叉、暂存、回溯。
- [训练数据](experiments/E001-routing-adaptation/DATA.md)　用 Real-IAD 生成单图题、同题配对和路由监督，附工业论文的数据来源。
- [数据、资源与复验](experiments/E001-routing-adaptation/README.md) · [方法依据](literature/training-and-routing.md) · [状态](STATUS.md) · [实验索引](experiments/README.md)

独立于 industrial-ad-evidence 的 E002。问题来自[工业 Routing 复盘](../industrial-routing-review.md)和 [GPU39 已完成的 E001](../industrial-ad-evidence/FINDINGS.md)。复用[工业质检的训练数据与评估方式](../efficient-industrial-vtc/experiments/MLLM-EVALUATION.md)，单独登记样本、代码、模型与运行记录。
