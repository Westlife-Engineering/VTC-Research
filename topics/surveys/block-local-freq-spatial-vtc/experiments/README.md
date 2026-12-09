# gpu41 官方基线复现

在 **gpu41（RTX 3090，24 GiB/卡）** 上，按作者发布的模型、预算、数据接口和评分器复现 Bifocal 与 S²Prune（均为免训练推理）。质量评测按空卡情况灵活并行：**Bifocal 用多卡数据并行提速，S²Prune 用双卡模型并行防 OOM 并补本机 dense 对照**；延迟测量保留单卡独占，若单卡触发 OOM 直接跳过。

**首轮全量评测已完成。** [gpu41 对账报告](REPORT-GPU41.md)记录论文表值、实测结果、分差核查与原始证据位置。[准备清单与边界](PLAN.md#执行边界与-agent-自主空间)和[运行手册](RUNBOOK.md)保留执行前的协议。

| 方法 | 发布实现 | 第一批可核对的结果 |
| --- | --- | --- |
| Bifocal | LLaVA-1.5-7B · 作者插件 + lmms-eval v0.3.4 | 官方 RefCOCO testA 八题 smoke；随后多卡跑完整 OCRBench 和 RefCOCO testA（原模型 576 与层平均 128 档）。 |
| S²Prune | Qwen2.5-VL-7B-Instruct · 作者评测脚本（双卡防 OOM 适配） | 单图四预算 smoke + `max_new_tokens=1024` 显存摸底；随后双卡跑完整 MMBench EN dev 的 `B=64` 与本机 dense 对照。 |

[实验配置、论文目标与验收](PLAN.md) · [权重、数据和下载清单](ASSETS.md) · [分步命令](RUNBOOK.md)

2026-12-09 单卡延迟补测已验收，覆盖 Bifocal 四档和 S²Prune 五档。[延迟、显存与论文对账](REPORT-GPU41-LATENCY.md) · [汇总及证据哈希](RESULTS-GPU41-LATENCY.json)

首轮以 Tier 3 授权运行，已核对全部正式质量臂。专题原有的局部 DCT、空间池化和工业读数设计保存在[研究机会](../designs/04-RESEARCH-OPPORTUNITIES.md)，留待后续研究决策。

## 正式登记

以下为项目工具维护的正式实验索引。gpu41 发布版本复现的运行证据见本页对账报告。

<!-- BEGIN GENERATED INDEX -->

暂无实验。

<!-- END GENERATED INDEX -->
