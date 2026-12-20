# 工业多任务质检的高效视觉压缩

**同一工件要验数量、验槽位，还要指出违规处。能否只压缩一次，让整张工单更快完成，同时保住最容易丢失的那项判断？**

[当前决定](STATUS.md) · [实验索引](experiments/README.md) · [调研问题](literature/README.md)

## 近期安排

[数据核验](experiments/E003-real-iad-scorer/results/DATA.md)后，Real-IAD 自动题、[配对计时](experiments/E001-lightweight-routing/REALTIME.md)、[等 K 干预](experiments/E002-defect-context/PILOT.md)和 [S0 等轮训练](experiments/E003-real-iad-scorer/S0-LOCK.md)已进入执行。旧公开评测与 Real-IAD 分开解释。精标与完整质量门槛的缺项见[当前决定](STATUS.md)。

**压缩后还能答对哪些问题？** 同一张图分别问缺陷与正常部件，要求冻结的 MLLM 独立作答。用[统一题单和读出](experiments/MLLM-EVALUATION.md)核查两题能否同时答对、回答耗时和相对全量的得失。在线无库为主，有库结果与直接检测单列。[共同预算与进度](experiments/README.md)按每幅图的保留比例组织。

| 优先级 | 工作 | 决定下一步的证据 |
|---|---|---|
| P0 | [E001 轻量路由](experiments/E001-lightweight-routing/PLAN.md) | 1/3、1/8 双档比较 Full 与等时缩图，质量达标后检验 E2E 中位数能否降至少 10% |
| P0 | [E001 VisionSelector 工业迁移](experiments/E001-lightweight-routing/PLAN.md#visionselector) | 冻结公共打分头，检验细小缺陷和部件关系能否同时答对 |
| P0 | [E002 缺陷与上下文替换](experiments/E002-defect-context/PLAN.md) | 移除或补入缺陷格、正常参照和疑似干扰，检查哪类题变好、哪类题受损 |
| S0 并行 | [E003 Real-IAD 轻量打分器](experiments/E003-real-iad-scorer/PLAN.md) | 三种掩码头与 E001 并行准备，S1–S3 看 E002，先分析条件贡献再决定是否做 S3 |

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
