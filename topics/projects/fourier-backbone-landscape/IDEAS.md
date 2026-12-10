# 待验证的问题

2026-12-09 · 研究假设（`workspace-inference`）。实验是否启动见[当前决策](STATUS.md)。

- **文档问答值得从 F64 再压到 F36 吗？** 单页长回答几乎同速，F36 的全量文档得分更低。下一步若要选预算，可在多页上逐题比较两档：固定输出长度看速度，让模型自然答完再看耗时、答案长度和得分。[单页依据](reports/gpu41-single-gpu-latency.md)
- **恢复原位置后，选点还能改善多少定位？** VisionZip 去掉锚点上的特征聚合，准确率变化很小。A2 可固定模型、位置规则和 144 个名额，只换最后 24 个 patch 的选法。若有提升，再看收益能否延续到冻结子集以外的图。CDPruner 与适配模型的余差，还需另行区分选点与训练的影响。[A2 设计](experiments/E003-llava-baseline-comparison/DIAGNOSTICS-PLAN-GPU39.md#备选研究visionzip-同预算选点对照a2原算法核查阶段暂缓)

历史复现另有两项待定：取得原 7B 环境或预测后再追 ScienceQA 余差；需要逐行对齐论文时，再校准各方法的提示与预算。[协议审计](experiments/E003-llava-baseline-comparison/BENCHMARK-AUDIT-GPU39.md)
