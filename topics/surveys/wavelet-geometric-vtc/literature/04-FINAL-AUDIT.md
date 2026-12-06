# A4 终审：文献、代码与交付边界

2026-12-02 · Tier 1–2。核查对象是任务书列出的全景、消融档案、机理专题、实现与数据、机会地图、候选单、中文导读与状态台账。

## 研究与交付

- [全景](01A-WAVELET-PANORAMA-AND-COMMUNITY.md)含六大家族、近期与工业作品、公开投稿评语及工程记录。[初筛索引](01A-SCREENING-INDEX.md)逐条限定为题名初筛。[A1](01A-AUDIT.md)的样本是 43 项核心候选中的 22 项；后续 4 篇投稿、15 份评语由 [A2](02-AUDIT.md)核对镜像及原论坛 note ID。出版、撤稿与评语身份在主文分列。
- [消融档案](01B-WAVELET-DEEP-ABLATIONS.md)按 D01–D30 收录 30 张卡；逐张检查 1–6 字段存在，并核对同协议比较、缺项和入库建议。A2 的覆盖为 19/19 重点、11/11 其他关键原页。某些投稿的编辑决定或元审仍未知，比较表逐项保留作者稿、正式版与工作区推论的界限。
- [中文导读](READABLE-GUIDE.md)所列 WTConv 的 Haar/db2/db3 Top-1 81.75/81.68/81.56，可复查 arXiv v1 PDF p.14 表 8；976.65→652.76 图/秒来自 v1 PDF p.20 附录 C 表 9，单 RTX 3090、batch 64、预热 50 批、计时 300 批。CrackLIFT 出版 PDF p.14 表 10 中 Haar/db2/db4/学习式提升的 mIoU 依次 80.60/80.75/80.82/81.10。差值 0.28 是同表同任务的比较。上述源页分别由本次独立核查直接读表。[WTConv v1 表 8](https://arxiv.org/pdf/2407.05848v1#page=14) · [表 9](https://arxiv.org/pdf/2407.05848v1#page=20) · [CrackLIFT 表 10](https://link.springer.com/content/pdf/10.1007/s44443-026-01379-x.pdf#page=14)
- [机理专题](02-WAVELET-FOR-MLLM-AND-INDUSTRIAL.md)、[实现](03-WAVELET-LIBRARIES-QWEN-AND-DATA.md)、[机会地图](../designs/04-RESEARCH-OPPORTUNITIES.md)都将预算放在送入语言模型的视觉行上。独立复算 576 槽的 20/40/60% 向上取整为 116/231/346；仅允许每个细节父位置占一槽，上限 36+144+36=216。21×28 实例的 40% 为 236；periodization 的 LL 是 11×14=154，L=10 的对称延拓 LL 是 15×18=270。原图和实际处理器网格仍须在实跑时绑定。实验卡明确按实体/源图留组，量化裂纹误报与表针定位，分开等 K、等真实时延与固定输出长的比较，给出空间对照追平后的停止条件。
- [候选单](05-MLLM-CLASSIC-INGEST-CANDIDATES.md)独立复算全部 12 个候选的缓存 PDF SHA-256，均与单中登记相符；十二项纳入三组各四项且互斥。C06 的 Selesnick 等在 PDF p.1 自称 tutorial，并在 p.2 界定两类目标读者。已独立复核该项采用 survey，归入 MLLM 的 raw/surveys 与 wiki/surveys。其他 11 项按各自论文身份登记，实际入库前还需读取最新来源登记。[C06 原文 pp.1–2](https://www.math.ucdavis.edu/~saito/data/summer08/selesnick-baraniuk-kinsbury-cwt.pdf)
- 已逐文件检查课题 Markdown 的相对文件链接存在性。文献方的质量、算子、成本数据与课题的 `not-run` 状态可同时成立；WaveZip 官方源码、模型权重/数据可用性和实际 GPU 延迟保留各自已核范围。Phase 5 的入库质量由 MLLM 正式 ingest、学术与结构验收另计。

## 放行条件

[A3 静态审查](03-AUDIT.md)已复核 Qwen 与算子路径、候选身份和版本。A4 提出的 C06 教程分类、WTConv v1 附 C 表 9 物理页码、固定裁剪区域与基底有效支撑的区别均已修订并回读验证。Phase 0–4 的研究报告、静态协议与独立审核达到任务书交付条件，A4 通过。可按课题已获授权的 Phase 5 重新排重，并在 MLLM 自身工作流下完成三组正式 ingest。此结论不计作入库已完成。
