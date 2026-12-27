# 工业异常检测的视觉证据与计算分配

**工业多模态模型压缩视觉 token 后，还能否说清缺陷、指出具体部位，并让另一位检验员按报告找到它？** E001 发现，模型可以继续认对工件，同时丢掉复查位置。保留事实与依照事实做决定也可能需要不同的读图方式。

## 读 E001 的三条路径

- **看结论**　[一页研究拓扑](TOPOLOGY.md) · [六项观察、四个初始设想与五个未决问题](FINDINGS.md) · [当前状态](STATUS.md)
- **查实验**　[全部分支回顾](experiments/E001-budgeted-evidence/results/review/README.md) · [编号和证据](experiments/E001-budgeted-evidence/results/review/COVERAGE.md) · [详细报告](experiments/E001-budgeted-evidence/REPORT.md) · [探索树与决策记录](experiments/E001-budgeted-evidence/TREE.md)
- **核实现与记录**　[实验索引](experiments/README.md) · [研究计划](experiments/E001-budgeted-evidence/PLAN.md) · [实现与比较口径](experiments/E001-budgeted-evidence/README.md) · [逐次登记复核](experiments/E001-budgeted-evidence/results/integrity/README.md)

### 按研究问题阅读

| 问题 | 代表证据 |
|---|---|
| 压缩改变了什么能力 | [同题换图](experiments/E001-budgeted-evidence/results/identical/REPORT.md) · [同图多问](experiments/E001-budgeted-evidence/results/multitask/README.md) · [跨语言](experiments/E001-budgeted-evidence/results/languageshift/REPORT.md) |
| 描述能不能指回缺陷 | [写框时再看](experiments/E001-budgeted-evidence/results/reportbank/REPORT.md) · [替换自报位置](experiments/E001-budgeted-evidence/results/phrasebox/REPORT.md) · [交给另一模型](experiments/E001-budgeted-evidence/results/referral/REPORT.md) |
| 什么时候要比较、更新或重拍 | [逐件与整批](experiments/E001-budgeted-evidence/results/batchisolate/REPORT.md) · [改签动作](experiments/E001-budgeted-evidence/results/juicerule/REPORT.md) · [过期信息](experiments/E001-budgeted-evidence/results/retakeupdate/REPORT.md) · [夹具方向](experiments/E001-budgeted-evidence/results/fixtureframe/REPORT.md) |
| 在哪一层、哪一步读图 | [两类架构](experiments/E001-budgeted-evidence/results/layerbudget/REPORT.md) · [文字取证与传递](experiments/E001-budgeted-evidence/results/latejoin/RELAY.md) · [两行键值](experiments/E001-budgeted-evidence/results/localresponse/REPORT.md) |
| 哪部分代价真的省了 | [视觉侧细节分配](experiments/E001-budgeted-evidence/results/reexpand/LAYER.md) · [语言层删行](experiments/E001-budgeted-evidence/results/layerexit/REPORT.md) · [整份工单计时](experiments/E001-budgeted-evidence/results/latecost/REPORT.md) |

## 研究起点与对照

[四个核心想法](IDEAS.md) · [历史设定审查](designs/assumptions.md) · [视觉证据](literature/visual-evidence.md) · [局部上下文与早停](literature/budgeted-context.md) · [查询与极值](literature/exact-search.md) · [缩图证据](literature/resize-evidence.md) · [临时合并](literature/transient-grouping.md) · [决策成本](literature/decision-cost.md) · [采样与重叠](literature/phase-and-overlap.md)

## 研究范围

1. **压缩易损性。** 用正常底图预测不同压缩对未来微小缺陷的损伤，分开测异常风险和换路收益。
2. **最小充分证据。** 检验何时可以停止，何时值得再查一个疑点或正常部件。
3. **布局与读出。** 让相同的正常向量承载不同图的选点坐标，分离内容、位置、长度、采样密度和注意力的作用。
4. **缺陷可辨别性。** 通过同底图的缺陷和正常扰动，学习调整名额分配以及增减计算的价值。

四条线可独立发展、组合或另起方向。当前用真实工件、局部标注和可控编辑研究压缩怎样影响按题回答。保留独立视觉发现，将微小召回、误报和计算代价作为辅助读数。

本项目独立管理实验编号和结论。首轮借用 [Real-IAD 的工件划分](../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/P0.md)、[3B 单图推理实现](../fourier-backbone-landscape/experiments/E009-industrial-ad/routing.py)和[工业异常判分协议](../industrial-visual-routing/experiments/E005-divprune-anomaly-routing/PLAN.md)。各项对照在目标硬件重新建立。
