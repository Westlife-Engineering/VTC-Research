# gpu41 官方基线复现

在 **gpu41（RTX 3090，24 GiB/卡）** 上，按作者发布的模型、预算、数据接口和评分器复现 Bifocal 与 S²Prune（均为免训练推理）。质量评测按空卡情况灵活并行：**Bifocal 用多卡数据并行提速，S²Prune 用双卡模型并行防 OOM 并补本机 dense 对照**；延迟测量保留单卡独占，若单卡触发 OOM 直接跳过。

**从准备工作开始。** gpu41 已同步仓库；两套方法的环境、模型与数据可在 CPU 阶段并行准备，执行顺序与脚本适配由执行 agent 结合现场卡况自主安排。先读[准备清单与边界](PLAN.md#执行边界与-agent-自主空间)，参考[运行手册](RUNBOOK.md)推进。

| 方法 | 发布实现 | 第一批可核对的结果 |
| --- | --- | --- |
| Bifocal | LLaVA-1.5-7B · 作者插件 + lmms-eval v0.3.4 | 官方 RefCOCO testA 八题 smoke；随后多卡跑完整 OCRBench 和 RefCOCO testA（原模型 576 与层平均 128 档）。 |
| S²Prune | Qwen2.5-VL-7B-Instruct · 作者评测脚本（双卡防 OOM 适配） | 单图四预算 smoke + `max_new_tokens=1024` 显存摸底；随后双卡跑完整 MMBench EN dev 的 `B=64` 与本机 dense 对照。 |

[实验配置、论文目标与验收](PLAN.md) · [权重、数据和下载清单](ASSETS.md) · [分步命令](RUNBOOK.md)

当前为 Tier 2，两个方法均 `not-run`。专题原有的局部 DCT、空间池化和工业读数设计保存在[研究机会](../designs/04-RESEARCH-OPPORTUNITIES.md)，留待后续研究决策。

## 正式登记

以下为项目工具维护的正式实验记录。当前两套复现协议是专题下的计划草案。

<!-- BEGIN GENERATED INDEX -->

暂无实验。

<!-- END GENERATED INDEX -->
