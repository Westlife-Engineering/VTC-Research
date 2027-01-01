---
experiment_id: E003
topic_id: lightweight-training
title: 多张正常图引导的待检图压缩与位置编码
stage: Tier 3 · 开发实验与冻结复查完成
finding: K16 Wide 加入第二张正常图后，dev1 和 dev2 三问全对的工件分别少了 2 件和 1 件。100 对部署比较均未通过全部复查。
next_step: 保留单参考 Wide，在新样本上检验去均值方向提示并独立校准误报。
---

# E003 · 多张正常图能否改善压缩后的缺陷判断？

**[实验报告](REPORT.md)** · [质量对照页](results/compare.html) · [GPU 时间线](results/timeline.html) · [成本与显存](results/cost/README.md)

保留 K16 单参考 Wide 作为研究基线。全图适配后，它在两套开发集上分别有 **26/96、22/96** 件可见缺陷的三问全对。加入第二张正常图后降为 **24/96、21/96**。去均值方向提示改善了定位，仍需在独立样本上核验误报与漏检。

## 从哪里读结果

| 问题 | 证据 |
|---|---|
| 哪些结论在两套开发集都成立 | [100 对部署比较](results/confirmation/README.md) · [选格](results/confirmation/ROUTING.md) · [位置](results/confirmation/POSITION.md) · [训练](results/confirmation/TRAINING.md) · [重复与交叉](results/confirmation/REPEATS.md) |
| 如何选定复查对象 | [探索与反例](records/DECISIONS.md) · [筛查](results/dev1-selection/README.md) · [冻结记录](records/LOCK.md) |
| 怎样复算 | [数据与历史曝光](records/DATA.md) · [48 件小试](results/pilot/README.md) · [执行手册](RUNBOOK.md) · [证据核验](records/REVIEW.md) |

两张 HTML 页面下载后可离线打开。要核对方法与约束，见[计划](PLAN.md)、[公式](METHODS.md)、[协议](PROTOCOL.md)和[课题状态](../../STATUS.md)。

<details>
<summary>开发集探索和分项计时</summary>

- dev1 的[选格与覆盖](results/dev1-routing/README.md)、[固定选格改位置](results/dev1-position/README.md)、[训练交叉](results/dev1-training/README.md)及[稳定性](results/dev1-robustness/README.md)。
- 单卡[首词主测](results/timing-main/README.md)、[参考库](results/timing-bank/README.md)、[位置](results/timing-position/README.md)、[完整提示](results/timing-peak/README.md)、[去均值](results/timing-centered/README.md)、[压缩适配](results/timing-adaptation/README.md)及[按题选权重](results/timing-fields/README.md)。

</details>

## 父实验和可复用材料

复用 E001 的 [Wide][wide]、[模型入口][host]和[适配配置][a2]。[训练对照][train]、[父实验报告][report]及[来源表][tables]给出基线依据。E002 的[逐格参照][ad]与[增量结果][resume]提供假设。AD-Copilot 未参与 E003 训练、选格或推理。

## 在 GPU41 复用 E001

在实验目录执行 `bash with-e001.sh --check`，只读核验 `~/VTC-Research-lt-e001`。可用 `E001_TREE` 指向相同提交的独立工作树。旧缓存缺失时按[制题][data]与[分层][ext]重建，再核对题单摘要。本轮缺少旧 A2-full 文件，小试用 8 步临时权重。正式训练另从头开始，初始化 42 的 Adapter 参数摘要与历史一致。

[wide]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/routes_map.py
[train]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/records/ADAPTATION-FACTOR.md
[report]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/REPORT.md
[tables]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/results/README.md
[host]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/host.py
[a2]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/configs/a2-controls.json
[ad]: https://github.com/Westlife-Engineering/VTC-Research/blob/e067169cfceca102b2476c29748781f6882bb2de/topics/projects/lightweight-training/experiments/E002-model-guided-routing/ROUTING.md
[resume]: https://github.com/Westlife-Engineering/VTC-Research/blob/e067169cfceca102b2476c29748781f6882bb2de/topics/projects/lightweight-training/experiments/E002-model-guided-routing/REPORT-RESUME.md
[data]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/records/DATA.md
[ext]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/records/TRAIN-EXTENSION.md
