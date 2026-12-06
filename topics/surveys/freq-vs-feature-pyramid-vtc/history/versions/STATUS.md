# DCT 全局与空间细节对照特征金字塔 · 权威状态

## 2026-12-02 深度补读

**已完成，独立终审通过。** [逐篇消融档案](../../literature/01B-DEEP-ABLATION-DOSSIER.md)覆盖[任务书](../plans/GPT-DEEP-READ-PLAN.md)的 26 个编号、33 篇独立论文（经典视觉 11、视觉语言 14、工业与读表 8）。每篇列出版本、实际阅读范围、方法、消融、附录、判断及对实验的影响。文末横表可按同像素、同来源层、同槽数或同评价目标找到可比的对照。

[机制比较](../../literature/02-DCT-RESIDUAL-VS-FEATURE-PYRAMID.md)与[实验设计](../../designs/04-RESEARCH-OPPORTUNITIES.md)已原地修订，[中文导读](../../literature/READABLE-GUIDE.md)同步解释清晰与模糊双路干预、纯 LL 对照和效率口径。Literature：70 篇宽表保留 `partial`，33 篇在各自明列的方法、消融和关键附录范围记 `read`，其余附件逐篇标出。Code：沿用 03 已核路径，补核 AnomalyCLIP 两次提交。Resources `requirements-listed`，Execution Milestone `not-run`，Latest Run Outcome `n/a`。本轮限 Tier 1–2，MLLM 增量增强建议集中在 01B 末尾，前次入库结果见下方历史检查点。

| 最初疑点 | 回到原页得到的修订 | 已改入 |
|---|---|---|
| 多尺度输出的收益是否一定来自浅层 | FPN 表 1–2 中，同样只留融合后的 P2，小目标提议 AR@1000 下降 9.8 点，共用完整 FPN 提议的检测头仅下降 0.5 AP。ViTDet 表 1 在 plain ViT 上从一张末层图构造多尺度检测输出有效。PANet 表 3 的小目标框 AP 24.2→23.3 限未启用自适应池化的行。 | 01B 横表和逐篇结论，明确提议、检测头和取层分别控制。[FPN](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-1) · [ViTDet](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-2) · [PANet](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-5a) |
| 原始 DeepStack 和 Qwen 的后注入能否统一解释为细节恢复 | 原始 DeepStack 表 6 重复原向量与关闭注入均为 49.1，高分支路为 51.1。Qwen 报告表 12 是内部 15B-A2B 预训开关；Du 等 v1 表 2 是固定权重入口干预，Qwen 2B 有三个后续入口，原始 DeepStack 有四个。§5 同样损失 50 点的条纹任务，8B/32B 的恢复分别为 7.8/48.4 点，32B 在等损失短文本中恢复为零。 | 02、04、导读拆开训练与干预，2B 另设主路清晰/退化 × 旁路清晰/退化的四臂，分别测条纹、短字和真实目标。[原始论文](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-10) · [固定权重干预](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-11b) |
| 综合分或同槽优势是否可推及 OCR 及耗时 | Braco v2 表 1/11/12 的 25 槽均分胜 TokenPacker，TextVQA 和视觉编码至 prefill 时间落后。坐标切换阈值计低频骨架槽，依编码器和数据变化。FMVR 附表 11 的 144 槽 TextVQA 对该表 baseline 为 57.3→55.5，正文表 2 对具名 M³ 则为 54.8→55.5。 | 02、01B 回填对照名、任务、预算和测量边界。[Braco](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-19) · [FMVR](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-17) |
| 小波收益是否来自高频、不同层是否真被送入读出头 | WE-PaDiM 初稿与刊版逐类最优不同。刊版 §IV-D.1 按图级与像素级在测试集逐类选优，两组图/像素 AUROC 分别为 99.32/92.52、97.50/96.65，刊版正文核实 MVTec AD 的 15 类像素最优均选 ResNet-18、一级 Haar、LL。AnomalyCLIP 的修复去除了重复层输出，随后公开测试改取末层，修订稿同时更改局部训练损失权重。 | 02、04、导读加入等槽纯 LL；04 加入多层缓存、数值和单路替换检查。01 将两版 WE-PaDiM 数字分列。[WE-PaDiM](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-25b) · [AnomalyCLIP](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-23) |
| 延迟和工业指标的小数是否能从文字抽取可靠复原 | FastVLM 正式表 6 的 430/125 是视觉塔百万参数；补充表 9 的视觉编码才是 2721.4/116.3 ms。WinCLIP 正式表 8 的末层 patch 为 2.3 PRO，组合窗口为 64.6。DialBench 表 5 的 1% 命中从 58.3% 升到 62.4%，平均参考误差同时从 0.056 升到 0.063，原表没有逐例误差。 | 01 定点改单位和小数；04 要求同时记命中、覆盖、逐例误差与尾部。[FastVLM](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-20a) · [WinCLIP](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-22) · [DialBench](../../literature/01B-DEEP-ABLATION-DOSSIER.md#paper-24) |

**独立原页核验。** 8/8 篇影响本轮 02/04 判断的论文均已回查：TokenPacker、Interpreting DeepStack、FMVR、Fourier Compressor、Braco、AnomalyCLIP、DialBench、WE-PaDiM。对其余条目使用 Python `Random(20261202)`，按 01B 顺序从 25 篇抽 11 篇（44%），依次为 5a、20b、8a、1、4、15、6、16、20a、22、21。用同一随机生成器从剩余 18 个升序编号另抽 8 个（44.4%）：21、2、13、26、3、16、22、10；合列编号的两篇均查。两次随机抽样合计覆盖 18 篇独立论文，另核 Qwen 技术报告（11a）。合并必查和抽查，终审实际回到 **27/33 篇原表或原页，覆盖 23/26 个编号**；其余 6 篇在终审中仅查结构。33 篇的六项与全部目录锚点已验。

| 独立终审指出的差错 | 修订后的原页与口径 | 复验 |
|---|---|---|
| Interpreting DeepStack 表 2 标成 p.4，后续入口容易混读 | v1 PDF p.5 表 2。原始模型同时替换四个后续入口，Qwen 替换三个；表中五个 Qwen3-VL 与两个同谱系 Cosmos3 分列。 | verified |
| Cambrian-1 作者 v2 被多算一张封面 | 51 页原 PDF 的物理页与印页一致，表 3、4、5–6 在 pp.12、14、15，D.1/表 10 在 pp.33–34，D.3 在 p.38，F/表 22 在 pp.46–47。 | verified |
| Framing Pyramids 的稀疏重建只给正文近似增益 | 原刊印 p.2337（PDF p.9）表 III 的三张图、三档系数、18 个 SNR 已逐格对读，九组 REC-2 相对 REC-1 的增量为 0.19–0.81 dB。 | verified |
| WE-PaDiM 表 5 的固定配置与逐类最优宏均引用过近 | 逐类测试集选优的配对宏均来自刊版 §IV-D.1，固定配置读表 5，MVTec AD 15 类所选子带读 §IV-G。 | verified |

**原件可见范围。** WE-PaDiM v1 的 15 类图级/像素级选带和成绩已逐行列出，刊版已核正文、附表说明与明确披露的类别，附表 9–12 的完整逐格值仍待取得。MMFuser 的消融数值锁定公开作者稿 v1。Fourier Compressor 已核作者稿 v3 和 ECCV 正文；两版可读原件未给任务书设想的全套算子、截断形状及冻训交叉表，另行发行的附件未取得。

## 2026-12-02 首轮宽调研与正式入库检查点

**已完成**。Tier 1–2 研究及四轮审查完成，追加授权的 MLLM 正式摄入 15/15 已验收。Literature `partial`（70 篇定位核读）；Code `core-path-verified` 限 03 已钉住的路径；Resources `requirements-listed`，Execution Milestone `not-run`，Latest Run Outcome `n/a`。

## Phase 0 已核的种子

| 入口 | 本轮用途 |
|---|---|
| 只读 MLLM 的 [总索引](../../../../../../MLLM/wiki/index.md) 与 [来源登记](../../../../../../MLLM/maintenance/source-registry.json) | 登记连续 S001–S055。S024 LLaVA-NeXT、S028 Qwen3-VL、S035 Braco、S036 Fourier、S046 FastVLM、S054 Matryoshka 有单篇页。索引中的 Resolution-and-Token-Budget 与 Compression-Information-and-Utilization 提供取样位置和预算口径。 |
| [频域全景](../../../../projects/fourier-backbone-landscape/literature/landscape.md) 与 [机制谱系](../../../../projects/fourier-backbone-landscape/literature/method-genealogy.md) | 追到 Braco v2 正文/附录、Fourier v3、WaveZip 与已发表的邻近算子。既有判断只作索引。 |
| [V2 增量台账](../../../../candidates/fourier-channel-space-asymmetric/literature/01-DELTA-LANDSCAPE-V2.md) 与 [V2 方法裁决](../../../../candidates/fourier-channel-space-asymmetric/literature/02-SCALE-METHODS-AND-VERDICT-V2.md) | 定位 UHD v3、F2Net、多尺度与同计算对手。F2Net 的详细定位实际在后一文件。 |

原[任务书](../plans/GPT-TASK-PLAN.md) §0.2 的三路总索引仍由总协调人维护。用户在本轮追加授权本路正式摄入，在 MLLM 另按其库规处理。
## 阶段与交付

| 阶段 | 已交付内容 | 审核与边界 |
|---|---|---|
| 0　资料摸底 | 上述三组种子与 S001–S055 基线 | verified。原表为启动时快照。 |
| 1　全景 | [70 篇正文矩阵](../../literature/01-PYRAMID-AND-MULTISCALE-LANDSCAPE.md)，另列 58 个带链接的浅录入口及 14 个工业题名线索 | A1 独立原页回核 20/20 核心和其余 50/50，每篇至少一项方法或结果。未将这一抽核记作所有字段均获认证。 |
| 2　理论与设计 | [六维对照、等价判据与两条融合路径](../../literature/02-DCT-RESIDUAL-VS-FEATURE-PYRAMID.md) | A2 独立查公式、消融、计时和直接近邻；修改已定向复核。 |
| 3　资产与补库 | [五个模型、六个实现、13 项工业资产](../../literature/03-QWEN-DEEPSTACK-AND-INDUSTRIAL-DATA.md)；[15 个唯一候选](../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md) | 模型实现固定 v4.57.1；A3 核对五份配置、代码、数据及候选身份并完成定向复核。 |
| 4　研究判断 | [机会地图](../../designs/04-RESEARCH-OPPORTUNITIES.md)、[中文导读](../../literature/READABLE-GUIDE.md) | A4 定向复核通过。四臂统一原生早层注入开关，逐层与逐算子比较。原像素采样对照另行匹配同一 ROI、视觉塔和接口。 |

## 实质纠错链

| 原判断或疑点 | 原页核查与修订 | 状态 |
|---|---|---|
| Braco 池化正交残差；同格中层自动意味着更高分 | Braco v2 p.6 式 13、p.18 附 I 池化原 X；常量例确定其含 DC。Qwen3 源码按相同 grid 共享 mask；8B 的层号与 2/4B 不同。 | verified |
| 只要把原值换成显式残差，就增加了线性信息 | 固定或可恢复的 W，搭配相同 BX，两个联合表示可逆换算；若权重随样本且未交付，结论要另证。DCT 粗格定位于采样中心，核可覆盖全图。 | verified |
| UHD v3、WE-PaDiM、PatchCore 可以直接用简写对照 | UHD v3 表 4 的 160ms 有 refined patch embedding 与三次 WTC；WE-PaDiM 两个 AUROC 分别优化；PatchCore 正式 p.7 的 2+3 vs 1+2+3，图级与像素级异向。 | verified |
| 拉普拉斯粗预测总是投影；读表模糊结果代表全部工业集 | Do 印 2334 定理 3 给出投影条件；Qwen 私有读表表 7 的 4.43%/19.92% 限 SE with range 子集与三级高斯模糊。 | verified |
| HRNet 三篇独立；MMFuser 只有预印 | TPAMI 对应长稿明示 1904.04514 的 full version；MMFuser 另有 ICPR 2026 DOI 与署名差异，论文证据注明实际版本。 | verified |
| 读数数据包含独立角度/单位标注、像素 AU-PRO 等于零件召回 | DialBench 按文本读数标注，部分所谓角偏差采用读数相对误差；MVTec AD 2 的 FPR 截断是像素级。无产线/型号字段不能声称跨组。 | verified |
| 原生 Qwen 三路旁路可混入纯末层实验，将高分单流胜出归为输入采样 | 04 与导读固定旁路开关，单列全长参照、等槽质量与等时效率；同 ROI 原像素与低清放大配对。MeasureBench 表 2 定位改 PDF p.5，HRNet 表 13 为 V2p-W48。A4 回核。 | verified |

## 授权后正式摄入

15 篇均已正式入库，ID 为 S069–S083，详见[逐篇清单及唯一页链接](../../literature/05-MLLM-CLASSIC-INGEST-CANDIDATES.md)。17 份原版 PDF 均复算 SHA-256、大小、页数，核对唯一页的原件定位及[综合专题](../../../../../../MLLM/wiki/vision/Feature-Pyramids-and-Visual-Interfaces.md)的实质双向关系。登记、索引与批次日志在三路共用写锁内更新。本批无阻塞项。

S077 Cambrian-1 与 S082 初代 LLaVA-UHD 各有两版，方向 1 直接复用这两页。UHD 的作者初稿和 ECCV 版分别用 64 和 144 个槽编码每片，表中 TextVQA 分别为 67.7 与 67.0。ViTDet 专题表经回核，已分别标明单末图基线和三种多尺度检测头的路由。既有参照复用 S024 LLaVA-NeXT、S028 Qwen3-VL、S035 Braco、S036 Fourier Compressor、S046 FastVLM、S054 Matryoshka Multimodal Models。

最终运行 MLLM 全库 strict 共报 46 项，涉及既有原件哈希、历史维护文档、来源字段与链接。本批新增来源、原件和专题匹配到 0 项错误；改动的导航文件、15 行状态与批次日志已另验。Obsidian 应用内显示与 PDF 跳转未实测。工业压缩质量和时延均为待测项。
