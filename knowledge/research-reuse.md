# 跨课题调研索引

## 同一篇论文在哪些课题读过

按当前要回答的问题选择入口。原文版本、页码和源码定位保存在所链分册。后续调研读到同一篇论文时，可在原行补充新的分析角度。

| 论文 | 可复用的阅读记录 |
| --- | --- |
| Fourier Compressor | [Fourier 主干的任务与预算对照](../topics/projects/fourier-backbone-landscape/literature/tasks-and-baselines.md) · [分块调研对整图 DCT、空间重建和文字退化的分析](../topics/surveys/block-local-freq-spatial-vtc/literature/01-BLOCK-HYBRID-LANDSCAPE.md) |
| Braco | [频空混合课题的论文与源码核查](../topics/archive/freq-spatial-hybrid-vtc/literature/LITERATURE.md) · [Fourier 调研对空间评分和稀疏聚合的溯源](../topics/projects/fourier-backbone-landscape/literature/method-genealogy.md) |
| VisionZip | [分块综述中 WaveZip 论文采用的对照](../topics/surveys/block-local-freq-spatial-vtc/literature/01B-DEEP-ABLATION-DOSSIER.md) · [本仓库固定样本上的位置映射诊断](../topics/projects/fourier-backbone-landscape/experiments/E004-refcoco-position-mapping/REPORT.md) |

## 已裁决的方案与复议条件

查新时按具体机制检索。裁决的适用范围、日期和详细依据以所链课题记录为准。

| 方案与适用范围 | 当时的裁决依据 | 可复议或复用的条件 |
| --- | --- | --- |
| [粗压缩后按需展开的两条方法候选](../topics/archive/coarse-to-fine-feature-expansion/STATUS.md) | 均与近邻方法重合，剩余问题属于机制归因。 | 研究目标转向分析时，可从 Idea 4 重启。 |
| [频域与空间混合的独立方案 I1](../topics/archive/freq-spatial-hybrid-vtc/STATUS.md) | 粗格构造与选点规则的交互太窄，独立课题收口。 | 两因素对照可作为其他项目的消融。 |
| [混合线性骨干 V2 的四带写入与读回](../topics/archive/fourier-hybrid-linear-backbone/STATUS.md) | 读回可分解为本页四带与旧态投影，Full 层保留残差也未节省字节。 | 后续长上下文方案可复用显式表成本与公平干预对照。 |
| [分层视觉 KV 的双坐标尾部精读](../topics/archive/prefix-compatible-tiered-visual-kv/STATUS.md) | 近邻已覆盖核心设计，相同缩图与裁块下缺少减少实际读取的依据。 | 简单对照仍无法修正自然错绑复读时复议。 |
| [物理块稀疏的固定后继块交换训练](../topics/archive/hardware-sparse-forcing-vtc/STATUS.md) | 静态预写副本也能通过三项测试，现有对照无法识别预算驱动的写入。 | 新写入规则能区分预写副本和普通合并时复议。 |
