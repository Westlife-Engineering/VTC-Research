# gpu41 官方基线复现

在 **gpu41 的一张空闲 RTX 3090（24 GiB）** 上，分别按作者发布的模型、预算、数据接口和评分器复现 Bifocal 与 S²Prune。两者均为免训练推理。首轮产出是同协议的逐题预测、准确率和与论文对应行的差值。

| 次序 | 发布实现 | 第一批可核对的结果 |
| --- | --- | --- |
| 1 | Bifocal · LLaVA-1.5-7B · 作者插件 + lmms-eval v0.3.4 | 官方 RefCOCO testA 八题 smoke；随后跑完整 OCRBench 和 RefCOCO testA，分别核对原模型与层平均 128 档。 |
| 2 | S²Prune · Qwen2.5-VL-7B-Instruct · 作者原生评测脚本 | 作者单图四预算 smoke；随后跑完整 MMBench EN dev 的 64 档，核对表 1。 |

[实验配置、论文目标与验收](PLAN.md) · [权重、数据和下载清单](ASSETS.md) · [分步命令](RUNBOOK.md)

当前为 Tier 2，两个方法均 `not-run`。专题原有的局部 DCT、空间池化和工业读数设计保存在[研究机会](../designs/04-RESEARCH-OPPORTUNITIES.md)，留待后续研究决策。

## 正式登记

以下为项目工具维护的正式实验记录。当前两套复现协议是专题下的计划草案。

<!-- BEGIN GENERATED INDEX -->

暂无实验。

<!-- END GENERATED INDEX -->
