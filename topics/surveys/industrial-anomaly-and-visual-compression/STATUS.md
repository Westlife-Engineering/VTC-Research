---
topic_id: industrial-anomaly-and-visual-compression
title: 工业异常检测中的 MLLM 视觉 Token 压缩
category: survey
status: completed
execution_milestone: not-run
started: '2026-12-15'
updated: '2026-12-17'
next_step: 根据 E006 配对结果复核工业选点与评分公式，另议高清重读与独立确认样本。
---

# 当前裁决

**2026-12-17 · Tier 1＋Tier 2 专项补查完成。** [05 竞争算法与复现可行性](literature/05-工业视觉Token压缩竞争算法与复现可行性.md) 补齐 AnoPrune 单图与热图对照、ADoRe 匿名原稿、KeepAD 选点差异及源码和权重核查。若主张工业选点优势，优先补 PatchCore 热图选点。若主张公式创新，先拆清 ST 与 MMR 的等价条件。五类对照已纳入 [E006 计划](../../projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/PLAN.md)，尚未运行。

**2026-12-15 · 初次调研。** 原[四份分册](README.md)与[方法设计建议](designs/01-工业视觉压缩论文实验设计建议.md)提出同位置原图重读、双图匹配和局部对齐。高清重读仍需另行立项。

| 轴 | 已核验范围 | 未核项 |
|---|---|---|
| Literature | 核心文献 `partial`，分册注明方法、表、附录和版本。仅摘要或项目入口者按 `screened` | 未做穷尽式引文计量。VMAD 刊版勘误和部分近期作者稿发表状态待查 |
| Code | [协议册](literature/04-竞争方法与实验对比协议.md)与[评测册](literature/03-Benchmark与评价指标.md)列出已核核心路径、入口及 SHA | AnoPrune 同名库身份及实现、KeepAD 发布物、VMAD 适配路径、ADOPD 评测缺项。其他未列固定路径者 `unchecked` |
| Resources | `requirements-listed`，缺直接实现者 `blocked`。旧 Qwen 及图像锁只作历史索引 | 未验收任何新环境、模型或数据。许可、实际修订、逐件跨库重叠、MMR-AD 多框匹配及 VisA 发布尺寸分布待核 |
| Execution | `not-run`，latest_run `n/a` | 专题无新预测、训练、吞吐或延迟。[原项目](../../projects/industrial-visual-routing/STATUS.md)的 E005 已完成，E006 尚在静态准备 |

## 自查与纠错

2026-12-17 对 05 册的论文和公式进行了独立抽查。已回查 AnoPrune 常数图预算、KeepAD 早退计时、ADoRe 大缺陷容量下界和 MMR 归一化。ADoRe 最新修订与决定、VMAD 勘误正文仍待核。以下为 2026-12-15 初次调研的作者自查记录，未重新校验服务器私有原始样本。

| 初始疑问 | 复核位置与修订 | 状态 |
|---|---|---|
| 能否直接引用 1.8% 当微小漏检率 | AnoPrune §4.1、表 3、附 A.3 指 ≤1% 查询格且零命中。原项目按原图面积 <0.25% 和阈值报警。分列证据丢失和决策失误 | verified |
| 是否只要一张输入参照就能同榜 | MMAD 固定提交 LEADERBOARD 主规则 1–5 和 AnoPrune 附 A.1。外置正常库、五任务均值转扩展轨，避免把母库适配带进主榜 | verified |
| 是否可将 1.64× 写成完整生成加速 | AnoPrune §4.1、附 A.4 终点是答案 logits，历史 E004 的固定生成另列。修订计时命名 | verified |
| 82 张是否由同一个选择器全保 | [all 行](../../projects/industrial-visual-routing/experiments/E004-deployment-cost/results/sdpa/micro/by_product.csv)和[选择器拆解](../../projects/industrial-visual-routing/experiments/E004-deployment-cost/results/sdpa/micro/arms.csv)支持逐图存在，保留 249→221 与 91→82 两组对应分母 | verified |
| 源码能否支撑相同实验 | JUDO 评测随机模板与备选解析、AnomalyR1 参数命名与实际单图、ADOPD 文档路径 404 已记录。论文生成结果对应的运行版本仍待作者记录 | pending-check |

结构核查覆盖专题七文件、YAML、相对链接、Markdown 表格、项目交叉引用与生成索引。首次全量检查受旧 Fourier 目录影响，先用四类 17 个课题的元数据生成总览。2026-12-15 已将[旧目录原始证据补档](../../projects/fourier-backbone-landscape/experiments/E001-qwen-fourier-reproduction/results/README.md)并移除旧目录，修正另外两组历史文档的 9 条迁移链接。随后按仓库原生工具复核。

后续决策需明确允许的参考来源、首要任务、前沿比较对象和新确认批次。若继续，先另行评审方案与资源边界。
