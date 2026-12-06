# 待验证的研究方向

下列设想来自本轮收尾，沿用 [STATUS.md](STATUS.md) 的暂停及授权边界。

- 设计 VisionZip A2 同预算选点对照。先澄清选点与对应特征内容共同变化的归因边界。[原 A2 设计](experiments/E003-llava-baseline-comparison/DIAGNOSTICS-PLAN-GPU39.md#备选研究visionzip-同预算选点对照a2原算法核查阶段暂缓)
- 将位置映射诊断扩到完整 RefCOCO UNC val 与 testA、testB，单独记录实际 split 和配对分母。[原位置对照](experiments/E004-refcoco-position-mapping/PLAN.md)
- 分离 CDPruner 换回原位置后与 LLaVA 适配臂的差距，先明确可固定的训练和表示条件。[现有界限](FINDINGS.md)
- 评估能否复现 2023 年软件栈对 ScienceQA-IMG 的评分，并判断论文各方法提示及预算是否值得校准。[现有审计](experiments/E003-llava-baseline-comparison/BENCHMARK-AUDIT-GPU39.md)
