# 工业多任务质检的高效视觉压缩

**同一工件要验数量、验槽位，还要指出违规处。能否只压缩一次，让整张工单更快完成，同时保住最容易丢失的那项判断？**

[研究结论](FINDINGS.md) · [当前决定](STATUS.md) · [实验索引](experiments/README.md) · [调研问题](literature/README.md)

## 先导结果

**Real-IAD 单图短答中，多数选格方案缩短了回答时间。逐格 S0 保住更多缺陷格，也让正常图的误答增多。** 2026-12-21，gpu41 的 Real-IAD 自动题、独立实物复核、S0 等轮训练和 E001 配对计时已完成。下列为 `local-measurement`。完整质量验收仍缺双人核验的关系与结构真值。

**压缩后还能答对哪些问题？** 同一张图分别问缺陷与正常部件，要求冻结的 MLLM 独立作答。用[统一题单和读出](experiments/MLLM-EVALUATION.md)核查两题能否同时答对、回答耗时和相对全量的得失。在线无库为主，有库结果与直接检测单列。[共同预算与进度](experiments/README.md)按每幅图的保留比例组织。

| 实验 | 阅读入口 | 主要观察 |
|---|---|---|
| E001 | [轻量路由和缩图](experiments/E001-lightweight-routing/REPORT.md) | 16 档中 14 档达到 Real-IAD 单图短答时延条件。兼与预定缩图等时的 3 档未显示明确答题优势 |
| E001 | [MMAD 公开双图问答](experiments/E001-lightweight-routing/REPORT.md#mmad-全量答题) | DIV 留 72 行，计时子集节省 10.62%，全量定位下降 8.74 个百分点 |
| E002 | [替换视觉行与实际答题](experiments/E002-defect-context/REPORT.md) | 复核组留 72 行，逐格 S0 较 VisionSelector 在可见缺陷图多答对 22 题，在正常图少答对 23 题 |
| E003 | [轻量 MLP 与训练曲线](experiments/E003-real-iad-scorer/REPORT.md) | 三头各训练 140 轮。三种子验证损失最低点均在第 3–5 轮，修订规则重训在第 20 轮同步停止 |

[交互训练曲线，下载 HTML 后离线打开](experiments/E003-real-iad-scorer/results/curves/view.html) · [同预算对照](experiments/E002-defect-context/EQUAL-K.md) · [三头干预](experiments/E002-defect-context/RESIDUAL-DESIGN.md) · [人工核验材料](experiments/E002-defect-context/MANUAL.md)

[E004 共享前缀](experiments/E004-shared-prefix/PLAN.md)列为待做。[E005 换验收条款](experiments/E005-inspection-criteria/PLAN.md)和 ViT 中层剪枝暂缓。Tier 3 执行范围及缺项见 [E001 执行锁](experiments/E001-lightweight-routing/FALLBACK.md)和[数据访问记录](assets/REAL-IAD.md)。

**数据约定**　新实验默认从 `~/vtc-assets/datasets/` 只读访问评测原件，允许显式配置根目录。工业与通用基准分别使用 `industrial/` 和 `general/` 子目录。运行目录只保存清单、衍生缓存与结果。历史路径仅用于复验。新任务先核对现有文件与版本，避免重复下载。

## 为什么从这里开始

前序 [工业视觉 Routing](../industrial-visual-routing/README.md) 的 [E006 实测](../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/REPORT.md) 给出了一个反例。gpu41 的 RTX 3090、Qwen2.5-VL-7B、单图 672²、B1、BF16 SDPA 下，P61-160510 从 576 行减到 192 行，判分中位数却由 423.2 增至 473.1 ms。独立分段均值中，语言侧省 68.0 ms，路由花 128.6 ms，搬库与检索占 87.9%（local-measurement）。最值得先改的是获得路由信号的成本。

新项目复用 [前序项目 E004 计时协议](../industrial-visual-routing/experiments/E004-deployment-cost/MEASUREMENT.md) 与 [E006 在线实现](../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/online.py)，来源为 [d0a698f](https://github.com/Westlife-Engineering/VTC-Research/commit/d0a698f44fdf508881d122c79b4e2b2508af3b07)。旧任务的校准、正常库、测试反馈和实测速度均限原条件。前序本地讨论稿位于旧项目 `reports/` 下的 `e006-postmortem.md`、`mllm-task-and-gaps.md`、`direction-exploration.md`。三稿尚未纳入上述提交，草案可独立阅读。

## 后续多问任务的研究问题（待做）

- **先算整件成本。** Full 和压缩均允许复用相同前缀。报首答、末答、总 GPU 时间、P95、缓存和峰值显存。只省 KV 时据实称为缓存收益。
- **再看是否需要动态分配。** 在同一图上，把局部缺陷、正常部件和关系题配起来。若固定混合保住全部收益，直接用它。若任务冲突清楚，再试用检查清单一次性分配视觉行。
- **最后决定训练目标。** 只有廉价信号与高质量策略之间存在可复现差距，才比较小型可学习路由和蒸馏。优先学习在给定时间内能挽回哪些错误。外域开发，冻结后评测。训练开销与推理开销分列。

正式计划按[公平评测](../../../protocols/benchmark-evaluation.md)、[延迟测量](../../../protocols/latency-measurement.md)和[复现规范](../../../protocols/reproducibility.md)补齐。
