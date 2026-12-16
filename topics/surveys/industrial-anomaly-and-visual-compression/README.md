# 工业异常检测中的 MLLM 视觉 Token 压缩

**评审 E006 先读 [05 竞争算法与复现可行性](literature/05-工业视觉Token压缩竞争算法与复现可行性.md)。** 单图报警先对齐 AnoPrune 附表 C，再看附表 D 的 PatchCore 热图选点。评分公式重点对照 IDPruner 的 MMR 与 KeepAD 的分层选点。[公式与创新风险](literature/05-工业视觉Token压缩竞争算法与复现可行性.md#score) · [ADoRe 原稿及工业竞品](literature/05-工业视觉Token压缩竞争算法与复现可行性.md#industry) · [代码核查](literature/05-工业视觉Token压缩竞争算法与复现可行性.md#code) · [基线分级](literature/05-工业视觉Token压缩竞争算法与复现可行性.md#recommend)

**首选问题是哪些缺陷值得在报警前回到原图重读。** 正常库选点、参考图抽样、按题裁图和工业工具式放大都已有直接近邻。更有辨识度的贡献，是在相同误报与实际响应时间下，把有限像素和语言入口预算用在能改变判决的地方，并证明它对定位和诊断问答有用。固定工位只要判废，先比较专用模型和小模型筛查后转交的级联。

[论文实验设计建议](designs/01-工业视觉压缩论文实验设计建议.md) · [静态协议](literature/04-竞争方法与实验对比协议.md) · [当前核验边界](STATUS.md)

## 问题地图

| 要决定什么 | 查哪一册 | 最值得核的证据 |
|---|---|---|
| 何时值得付出语言模型成本 | [01 工业异常检测算法与演进](literature/01-工业异常检测算法与演进.md) | 正常邻域、重建/蒸馏、视觉语言适配及部件关系。固定逻辑异常也有强专用对手 |
| 哪些想法已有先例 | [02 工业多模态大模型与视觉压缩](literature/02-工业多模态大模型与视觉压缩.md) | AnoPrune 的五任务、提示消融和共同错答。KeepAD 与 VMAD 的插点。工业宿主、高清重读与多图压缩 |
| 不同任务的分母和参考权限如何分开 | [03 Benchmark 与评价指标](literature/03-Benchmark与评价指标.md) | 图级报警、像素、同件多视角、MMAD 七任务与 BBox，正常图库和母图泄漏 |
| 哪些代码可以对齐 | [04 竞争方法与实验对比协议](literature/04-竞争方法与实验对比协议.md) | 固定 SHA、原实现和移植差异。读图、选点、提示、评分与时延边界 |
| E006 应该和谁比 | [05 工业视觉 Token 压缩竞争算法与复现可行性](literature/05-工业视觉Token压缩竞争算法与复现可行性.md) | AnoPrune 表 3 和附表 C、D、I，KeepAD、ADoRe、Fast-ZSAD、VMAD，视频算法移植，原作权重和评分器 |
| 何时停止优化选点 | [设计建议 §1–5](designs/01-工业视觉压缩论文实验设计建议.md) | 先证伪尺度、邻域、表征与输出契约，再在重读、配对参考和局部对齐中选一条 |

## 四个本地事实，四项外部约束

左列为 `local-measurement`，来自[工业视觉 Routing](../../projects/industrial-visual-routing/README.md) 既有 E001–E004，产物提交 `f789557a895dcb890323e91ca114c6b486b152f0`，[资产](../../projects/industrial-visual-routing/ASSETS.md)与[复验入口](../../projects/industrial-visual-routing/REPRODUCE.md)保留原处。右列为结合正文的 `workspace-inference`。

| 原项目看到的现象 | 新方案必须回答 |
|---|---|
| [VisA 汇总 all](../../projects/industrial-visual-routing/experiments/E004-deployment-cost/results/sdpa/micro/by_product.csv) 的 722 张微小异常，原 18 项共同漏检 249，追加 13 项后仍漏 221。其中 82 张曾被原有至少一种选择器完整保留所有相交格 | [AnoPrune 附 C.3](https://arxiv.org/html/2612.05432v1)也报告了保留部分证据仍答错。几何命中、特征可分与报警成功各自统计，不能把 82 张都预记为可挽回 |
| [7B KSDD2 完整输入](../../projects/industrial-visual-routing/experiments/E004-deployment-cost/BACKEND.md)换后端，AUROC 增 5.83 pp。原 eager、SDPA 沿旧阈值、SDPA 重校准分别检出 36、13、55 / 110，误报 33、1、45 / 894 | 冻结策略后重新校准，报告原精度阈值与同分数、实际 FP/N 和可比召回。测试 ROC 插值只解释排序 |
| [计时分解](../../projects/industrial-visual-routing/FINDINGS.md)显示 SDPA 下 3B 读数 C 仅净省约 4 ms，Q 成本超过节省。7B C 首词省 13.1%，固定 64 ID 全程省 2.7% | 语言和视觉实际内核分开查。等时保形缩图、裁块、预处理后判分和自然生成分开验收 |
| [读数与缺陷](../../projects/industrial-visual-routing/FINDINGS.md)中 7B 完整输入换 SDPA，里程表整串 8.12%→3.37%，数值 24.69%→44.27% | 读数受小数点与格式影响。报警读首位置候选。工业问答要逐类看答案、定位与证据，读数只作迁移压力测试 |

[E005 已完成](../../projects/industrial-visual-routing/experiments/E005-divprune-anomaly-routing/REPORT.md)。在 672² 固定输入、576→192 行下，VisA 微小缺陷的动态抑制比同权静态加权少检出 25 张，少误报 5 张。[E006 计划](../../projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/PLAN.md) 将多样性、异常度和抑制强度分开检验，尚未运行。05 册提出的五类补充比较已纳入计划。

## 检索与复用

先查[课题总览](../../README.md)、[跨课题索引](../../../knowledge/research-reuse.md)、[分块路由](../block-local-freq-spatial-vtc/designs/05-ROUTING-GPU41.md)、[金字塔与工业数据](../freq-vs-feature-pyramid-vtc/literature/03-QWEN-DEEPSTACK-AND-INDUSTRIAL-DATA.md)和[已归档粗到细展开](../../archive/coarse-to-fine-feature-expansion/STATUS.md)。只读使用 MLLM 的 Visual-Token-Compression、Compression-Information-and-Utilization 导读与正式论文 PDF。已有通用分解沿用[设计空间](../../../knowledge/framework.md)，本专题补入正常信息权限、校准误报、原图重读和任务读出。

2026-12-15 定向检索 arXiv 正文、CVF/ECVA、ICLR/NeurIPS 论文集、AAAI、期刊全文、数据发布页和 GitHub。检索词从 industrial anomaly / defect / MMAD 分别交叉 token pruning、locality resampler、reference distillation、normal memory、image comparison、zoom、crop routing、tiny miss、post-training recovery，并反查工具调用、位置编码、低误报和多视角。按论文身份合并版本，优先方法正文、结果表、消融和失败附录。早期经典与 2024–2026 新作并查。采用定向证据综述，不用搜索条数代表引文影响力。

双向追踪例子见 [VMAD](https://arxiv.org/html/2409.20146v2) §II–III 与后续 [AnoPrune](https://arxiv.org/html/2612.05432v1) §2、文献 [15]。沿后者 [1]、[35] 回查 DivPrune、PatchCore，再看表 3 的实际移植。沿 [JUDO](https://arxiv.org/html/2605.20284v1) §4 及 [ADOPD](https://arxiv.org/html/2608.09789v1) §4.1 回查 AnomalyR1 的推理输入。对新近 KeepAD、AnoPrune 还用准确题名和机制词查后继工作，引用收录及时性未验证。新颖性仍受未公开实现和新稿影响。

`primary-paper` 为正文，`secondary-relay` 为转述，`estimate` 是公式或代码推算。官方源码与数据卡随记录列版本。实验状态、未确认项和最终选题决定统一见 [STATUS](STATUS.md)。
