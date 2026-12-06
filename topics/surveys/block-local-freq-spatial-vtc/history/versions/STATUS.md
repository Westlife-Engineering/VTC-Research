# 课题权威状态：分块与局部区域级频域–空域混合视觉压缩

## 本轮深度补读（2026-12-02）

**当前处置：已完成。** D1 分组深读和 D2 独立原页终审通过。当前证据支持在同选区、同槽数和等量训练下做判别实验；本轮未产生工业实测结果。[深读任务书](../plans/GPT-DEEP-READ-PLAN.md)

**交付。** [28 篇逐篇深读、横向消融表与 MLLM 增强建议](../../literature/01B-DEEP-ABLATION-DOSSIER.md) · [修订后的机理与成本](../../literature/02-BLOCK-MECHANISM-AND-ROUTING.md) · [四项实验设计](../../designs/04-RESEARCH-OPPORTUNITIES.md) · [中文导读](../../literature/READABLE-GUIDE.md)。25 个必读编号中的 9、24、25 各含两篇，每篇各有六项分析。工作层级 Tier 1–2，资源 `requirements-listed`，执行 `not-run`，最近运行 `n/a`。本轮在档案末尾列出 7 个现有 MLLM 来源页可补的证据。

| 首轮理解或待核命题 | 本轮原表与附录 | 修订判断及落点 |
| --- | --- | --- |
| DCFormer 给出等算量频域优势，块径与训练期重建分别贡献多少待拆。 | [表 4a/c/f](../../literature/01B-DEEP-ABLATION-DOSSIER.md#p2)。256² 的块边长 8→16 只改 78.88→78.93，同一 16 像素块改到 512² 后为 82.03。逐项加入训练期重建头带来末步 +0.16 点。 | 02 和导读分开源图、块径、前端与训练，等址空间对手有相同读出适配机会。 |
| WaveZip 的高频门是否造成 OCR 退化。 | [v2 附图 8、10](../../literature/01B-DEEP-ABLATION-DOSSIER.md#p4)。10% 档是同打分器双因素实验；20% 档 OCR −2.16 是完整系统与稠密比较。 | 02 只从双因素表归因于时间或空间组件，单图 OCR 回到同选区开关实验。 |
| VisionWeave 整体表现和 Foveated 的 oracle 都容易被当作部署路由收益。 | [VisionWeave 附 E.1](../../literature/01B-DEEP-ABLATION-DOSSIER.md#p10)，第三阶段同时更新池化器与语言模型，八项均分 +3.58，剔除 GUI 后 +0.54；[Foveated 表 A5–A6](../../literature/01B-DEEP-ABLATION-DOSSIER.md#p11)，学习选择器逊于近等槽缩图 1.378 点，去除问句的配对区间跨零。 | 02 区分“会不会答错”和“该保哪一块”；04 在等训练之外增设无问句内容对照；导读保留缩图。 |
| 近等槽、等吞吐与单图等首词时间能否通用。 | [Glance-ETD 表 S15](../../literature/01B-DEEP-ABLATION-DOSSIER.md#p13)，关闭概览的小图仍可能变慢；[APT 主表 3](../../literature/01B-DEEP-ABLATION-DOSSIER.md#p17)，7B 在 4.51 图/s 是 TextVQA 56.5/56.9，正式稿附录止于 C。 | 04 在 B1 实测 TTFT 上重新选缩图点，按视觉 patch 数分桶校准推理路径。 |
| 工业异常定位是否普遍偏好高频。 | [WE-PaDiM v1 表 1–2、正式版表 3/5](../../literature/01B-DEEP-ABLATION-DOSSIER.md#p23)。首轮 01 将 v1 的 B6 混合子带一行写成图/像素 86.69/98.59；统一列序后为 **98.59/86.69**。正式版两库固定像素点均取 Haar/L1/LL。[FAIR 图 5–6、表 7/10](../../literature/01B-DEEP-ABLATION-DOSSIER.md#p21) 区分二阶 Butterworth、硬截止和定向 Sobel。 | 02、04、导读保留低通和空间高通对照，按独立开发目标选择子带。旧 01 保留历史字节，其误列以这里和 01B 为准。 |
| 空间高通的优势和重查的增益能否分别归给滤波器或额外前向。 | [FreqPrompt-AD 表 3](../../literature/01B-DEEP-ABLATION-DOSSIER.md#p24a) 同门控下 Gaussian/FFT 的四库平均像素 AUROC 差 0.2 点；[HiFRA-AD 表 7、14、17](../../literature/01B-DEEP-ABLATION-DOSSIER.md#p24b) 单开 ROI 增加 1.7 个像素 AP 点，完整系统增加 4.1 点。 | 04 区分候选覆盖、固定选区的滤波、校准和多次取源，增加小且弱实例的提议覆盖统计。 |

**D2 验收。** 25 个计划编号、28 个独立小节全部通过结构审查，每篇六项均有内容。导致 02/04 回修的 9/9 个编号（2、4、10、11、13、17、21、23、24）已独立回读，编号 24 的两篇分别验。其余 16 个编号按升序用 `random.Random(20261202).sample(remaining, 10)` 抽取，实核 1、5、6、7、8、14、15、18、19、22，即 62.5%。另查第 9 项两篇、QLIP 正式补充 §E，并点查 Bifocal、FE-CLIP 和 DRÆM。额外核对不计入随机分子。独立复核还补入了 S²Prune 固定预算的网格消融（附 D 表 S3）、HiFRA-AD 的五种子区间和单开 ROI 效果（表 14），并校正 APT 的 TextVQA 指标与 WAVECLIP 的多级累计行数。上述修订均已回验。原页、数据行与版本位于 [01B 对应论文小节](../../literature/01B-DEEP-ABLATION-DOSSIER.md)。

**版本覆盖。** FAIR 以计划指定的 arXiv v1 核读消融；已核实后续期刊的题名、卷期与新增分析说明，期刊完整排印本尚未取得。独立发表的补件、并入正文的附录和只提供正式 HTML 的表格均按论文分别定位。首轮 01 的 SHA‑256 复核为 `b5cac43a5be68bad714742ef5891362f737c23749f6277c09d5404885741fddd`。

## 首轮宽调研与入库检查点（2026-12-02）

**处置：已完成。** 本日完成 Phase 0–4 的 Tier 1 宽域调研、Tier 2 静态核查及本路已授权的 MLLM 入库验收。59 篇进入全文矩阵，形成四个可独立证伪的工业试验草案。优先判别固定选区和相同出口行数下，局部频率编码能否优于经过同量训练的空间投影。工业未见类召回、仪表读数与端到端延迟仍待实测。

**文献入库。** 15 篇中，本路完成 S056–S067 共 12 篇。复用方向 3 已完成的 S078 Wave-ViT 与 S082 初代 LLaVA-UHD，已核两份原件哈希和对应来源页。S068 Saliency JPEG 已在线回核，但尚缺可归档原件，按库规保留待补。方向 1 复用本路 S061 DynamicViT 和 S062 TokenLearner。[逐篇原件与唯一页入口](../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md) · [MLLM 共享主题](../../../../../../MLLM/wiki/vision/Resolution-and-Token-Budget.md)

**验证范围。** 文献按逐篇登记范围计入 `read` 或 `partial`。五个 Qwen 宿主和七条作者源码路径见静态核查，DocPedia 作者实现仍为 `unchecked`。资源 `requirements-listed`，执行 `not-run`，最近运行 `n/a`。未下载权重、工业数据包或运行训练推理。三路总索引按任务书交由总协调人收口。

**阅读入口。** [中文导读](../../literature/READABLE-GUIDE.md) · [全文证据矩阵](../../literature/01-BLOCK-HYBRID-LANDSCAPE.md) · [分块机理与成本](../../literature/02-BLOCK-MECHANISM-AND-ROUTING.md) · [Qwen 接口与工业数据](../../literature/03-QWEN-BLOCK-INTERFACE-AND-INDUSTRIAL-DATA.md) · [四个判别实验](../../designs/04-RESEARCH-OPPORTUNITIES.md)

Phase 0 已复核 S001–S055 索引及下列三份种子。非对称路线提出 4×4、7 个 AC 和 1→4 个可寻址输出。地址与内容路线指出同一证据区域的内容分辨率与语言行数可以分开分配。混合路线列出混淆选区效果的三种因素，即纹理、位置和内容重复。三份均作为 `secondary-relay` 线索，后续引用以本轮原页为准。

- **只读复用资产**：[fourier-channel-space-asymmetric](../../../../candidates/fourier-channel-space-asymmetric/literature/READABLE-GUIDE-V2.md)、[address-content-decoupled-vtc](../../../../candidates/address-content-decoupled-vtc/literature/READABLE-GUIDE.md)、[freq-spatial-hybrid-vtc/IDEAS.md](../../../../archive/freq-spatial-hybrid-vtc/IDEAS.md)（Bifocal / S²Prune / SpecFlow 线索）、只读库 `MLLM`。

## 阶段执行台账

| 阶段 | 状态 | 负责人 | 审核状态 | 备注 |
| --- | --- | --- | --- | --- |
| Phase 0 · 种子摸底与排重基线 | `verified` | 主进程 | 已核种子与55项登记快照 | 用户要求执行至结项 |
| Phase 1 · 三路宽域并行扫描 | `verified` | 三路文献检索 | A1 已回核 | 59篇矩阵；50篇原PDF、另2篇原HTML独立复核 |
| Phase 2 · 块机制非退化与路由器解剖 | `verified` | 数学与路由两路 | A2 修订后回核 | 同 K 三插点、监督匹配、窗口算量 |
| Phase 3 · 小尺寸 Qwen 分块接口 + 工业数据 + MLLM 经典候选 | `verified` | 源码与经典排重 | A3 定向复核完成 | 5个宿主、7个作者代码路径、15项数据与15篇论文 |
| Phase 4 · 开放式机会地图与导读 | `verified` | 主进程 | A4 终审通过 | 四个草案的预算、读出头和迁移限制均已复核 |

## 审核问题与纠错链

| 层面 | 初述、原证据、修订和复核 |
|---|---|
| A1 速度 | HiRED 的 19.49→4.21 s 曾被误标为含生成，正式 PDF p.6 §5.2 指向 TTFT。SmartRes 的总体延迟限定为同步 CUDA Event GPU 测量。Rescuing 的 1,605,632 是评估像素上限。三项修订经定向回读 `verified`。 |
| A1 预算与工业监督 | SpecFlow 固定实现先扣 sink，再补至总额；论文每个实验行开关未逐行核明。FE-CLIP 使用辅助域测试掩码作源监督，跨域效果与目标域零样本范围重新写清。`verified`。 |
| A2 数学与成本 | 原像素例只给取源数，补齐同 K 的视觉主体 3.873/15.911 TF；修正 56/112px 指 resize 后跨度，通道打包按实发槽数、学习 W 单列新增训练。精确零均值反例、PACE 图2/表11、Rescuing 表3及监督公平性复核 `verified`。 |
| A3 来源和源码 | Qwen3 首三层的视觉旁路写入时序、VisionWeave 的 LayerNorm、MMAD 原版与修订版题数已复核。MVTec AD 2 正文 §3.1 末段 2.6–5 MP 与表3约 2.29–5.01 MP 并列；RealGauges 更正表号、SpecFlow 式15–16 与固定源码分别定位。独立复核未能复开三处 Hugging Face 固定数据树，公开数据卡与对应论文已核，文件可用性未验证。 |
| A4 学术终审 | 复算 DCT 反例与两档分辨率的三段 FLOPs。按 QLIP 补充 §E 标出 Qwen 直接移植失败。重点区增强固定 448 个实发槽与相同坐标，专用头仅读实发 K 行；100% 输入是质量参照。已定向复核。 |
| MLLM 学术与结构验收 | S057 原稿把 24S 分到具体颜色通道，原文支持 24S 总数 24，14/5/5 对应 24D，已修订复核。12 份 PDF 的 SHA-256、字节数、页数、原页引用、读后状态、索引和主题双链均核对；共享文件用同一互斥体串行更新。严格全库检查报告 46 项，涉及历史文档 2、旧链接 37、既有来源哈希 3、其他主题的原件链接 4，本路交付及本次共享落点命中 0 项。Obsidian 应用内显示未实测。 |

A1 原页抽样按 01 三表从1起依次编号。核心12项为 1、2、16、21、24、26、33、36、44、45、53、58，全部核到 PDF。其余47项独立回核38项（80.9%），行号 3、4、5、7、8、9、10、11、13、14、15、17、18、19、22、23、25、27、29、30、31、32、34、35、37、38、39、40、41、46、47、48、49、50、51、54、55、56。分层命中/分母：变换线 2017–23、2024–25、2026 为 8/11、3/3、3/3；空间线 3/4、7/7、5/7；工业线 2017年前 1/1、2017–23 3/4、2024–25 3/4、2026年2/3。HTML另核 Saliency JPEG 与 HiFRA-AD，不计入原 PDF 分子。
