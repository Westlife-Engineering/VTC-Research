# 为什么先比较预热，再决定路由和专项损失

2026-12-28 · [回到 E001](../experiments/E001-routing-adaptation/PLAN.md) · [历史训练综述](../../efficient-industrial-vtc/literature/LEARNED-SCORERS.md) · [工业 Routing 复盘](../../industrial-routing-review.md)

## 可借用的训练方法

下表按链接所示 arXiv 版本与章节核读（partial，primary-paper）。最后一列是本项目假设（workspace-inference）。不将三阶段顺序作为创新主张。

| 来源 | 实际做法 | E001 借什么，改什么 |
|---|---|---|
| [VisionZip: Longer is Better but Not Necessary in Vision Language Models，v2，PDF p.13 Parameters](https://arxiv.org/pdf/2412.04467v2#page=13) | 压缩后仅微调多模态投影层 | 单一强路由适配是有意义的起点。我们先加恒等初始化残差，保留原投影 |
| [Reading More from the Kept Tokens，CAIT v1，PDF pp.4–5 §§4.1–4.3](https://arxiv.org/pdf/2612.38367v1#page=4) | 在网格、随机、分散选点和原图间采样，用 Full 分布蒸馏语言模型 Q/V LoRA | 将输入采样与训练目标拆开。先统一 Task 比采样，再以相同采样比 KD。仅借采样的 MLP 臂不记作 CAIT 复现 |
| [VisionWeave: Weaving Elastic Visual Representations as a Native Capability of MLLMs，v1 §2.3 表1](https://arxiv.org/html/2610.07987v1#S2.SS3) | 全粗训练 Pooler → 软混合训练 Router → 按硬路由训练 Pooler 与 LLM | 借冻结顺序，最后先只微调后置模块。[附录 E.1](https://arxiv.org/html/2610.07987v1#A5.SS1) 未隔离训练顺序与额外训练量 |
| [ViCO: A Training Strategy towards Semantic Aware Dynamic High-Resolution，v2，PDF pp.3–4 §3](https://arxiv.org/pdf/2510.12793v2#page=3) | 多压缩率一致性训练后冻结主干，用压缩损失比指导分块决策 | 用目标模型适配前后的回答比较预算价值，分辨率只在影响判断时复核 |
| [Beyond One-Size-Fits-All，VIP-Router v1，PDF pp.5–6 §§3.4–4.1](https://arxiv.org/pdf/2609.10346v1#page=5) | 从各算法离线正确性和成本学习动作效用，在剪枝敏感题上评估 | 试等额交换与增减预算，另看正常误报及未按 Full 成败筛过的样本 |
| [AnoPrune v1 附录 B.7 表 I](https://arxiv.org/html/2612.05432v1#A2.SS7) · [AnomalyPruning v1 §§4.2–5](https://arxiv.org/html/2612.40326v1#S4.SS2) | 前者固定查询时均匀压参考已很强。后者在 MMAD 的 VisA 子集蒸馏注意力做图像级分类 | 让参照与查询细节争同一份预算。检查分类、定位和类型联合正确，避免沿用对方数据暴露方式 |
| [VisionSelector，v2，PDF pp.4–5 §§3.3–4.1](https://arxiv.org/pdf/2510.16598v2#page=4) | 下游 CE 加软硬选择约束，推理用硬 Top-K | 学习式选点的强对照。训练可微路由时单列软硬差异 |

## 哪些旧结果能改变本次设计

以下 local-measurement 可追溯至[本地基线](https://github.com/Westlife-Engineering/VTC-Research/tree/5faaa28baf1aea475a66cddb21a42f0230909c5c)。来自各自开发协议，不能跨表排名。它们决定优先验证什么，保留其他方向。

- **检验选点与展开能否互补。** GPU39 [NH02](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/reallocateqa/AUTOMATIC.md) 的 7B 在 392² 待检图上从 196 行留 49 行，正常图只参与选区。旧 MMAD 开发题上，[Global、Detail 和 Full 分别答对 448、446、445 题，共 712 题](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NH02a7-read.csv)。Detail 相对 Global [救回 35 题、丢掉 37 题](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NH02a7-moves.csv)。在统一参考接口上重查适配能否减少其中一种损失，旧设置不约束新预算。
- **先看答题得失。** [GPU41 等行数对照](../../efficient-industrial-vtc/experiments/E002-defect-context/EQUAL-K.md)和[原表](../../efficient-industrial-vtc/experiments/E002-defect-context/results/design-equal-k/contrasts.csv)中，同一 7B 的 672² 完整塔后留 72/576 行，无正常库。S0 相对 VisionSelector 的缺陷格召回从 29.27% 到 87.58%，两者在 374 道类型与象限题上同为 210。正常件损失抵消了可见缺陷收益。
- **检验主动去干扰。** [MD03](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/sharedpair/BOUND.md) 的 3B 双图中，删无关属性后双答都对从 305 到 364/384，保持长度、同位换回底图仍有 351。[原表](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/sharedpair/bound-quality.csv)只有 24 件合成底图，亮度和显著性仍可解释部分变化。反例来自[真实图先知对照](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NH02a7-shared.csv)，7B 在五种旧布局里按真值逐图择优为 288/480，逐问另选为 300/480。先找值得干预的内容，暂不预设每问重路由。
- **分差需落到实答。** [PF](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/attributelearn/REPORT.md) 用 3B 训练四行合一的 170 参数模块，直接迁移到 7B 后[定位分离增大，答对数从 121 降至 117/144](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/PF02m7-summary.csv)。[NU](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/learnmerge/REPORT.md) 拟合全图隐藏状态后，[逐图误差下降而图差误差反升](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NU01-ms-transfer.csv)。两者都能看到合并前内容，后置模块只看压后输入，需要单独验证。
- **单问和联合题分开测。** [OF 的 72 件异常实物](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/amend/REPORT.md)各问两序。7B Detail 与 Full 的[两问均对](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/OF01a7-decisions.csv)分别为 98、96 次，[联合报告](../../industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/OF01a7-answers.csv)为 91、95 次。问法和选项难度也改变了，须用难度匹配的联合题检查属性归属。
