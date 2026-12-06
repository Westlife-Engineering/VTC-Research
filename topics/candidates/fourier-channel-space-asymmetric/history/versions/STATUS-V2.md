# 路 3 · V2 增量状态
2026-12-01。Tier 1 + Tier 2，Method 轨道。主进程单写，其他路线与 MLLM 只读。执行依据为 [V2 任务书](../plans/GPT-TASK-PLAN-V2-SCALE.md)。为同时保留任务书中间文件的角色编号并满足用户指定的 `*-V2.md` 后缀，三份技术文档采用 `../../literature/01-DELTA-LANDSCAPE-V2.md`、`../../literature/02-SCALE-METHODS-AND-VERDICT-V2.md`、`../../designs/03-SCALE-EXPERIMENTS-V2.md`，不制作重复副本。

## Phase 0 · 继承与防扎堆
从 [V1 状态](STATUS-V1.md)、[裁决](../../literature/02-METHODS-AND-VERDICT.md)及[导读](../../literature/READABLE-GUIDE.md)继承已核的 20 个 VLM 条目、12 个跨域原语、Qwen3 源码接口及评测入口。V1 得分 3.30，L3、P3，未实跑。末层 3×3 离线 PCA、64 维地址码、336² 短词 CTC 封存。放宽的是中层可训练结构、动态高分、多页及训练预算。其他三路的系数流蒸馏、GDN、图像生成不进入路线。读取 [方向 6](../../../../../knowledge/landscapes/2026-vtc-landscape.md)和 [FastVLM 资料页](../../../../../../MLLM/wiki/papers/vision/representation/FastVLM.md)作二级起点。

2026-06-01 至 2026-12-01，网页/arXiv 定向检索：native resolution + in-encoder pruning + Qwen DeepStack；frequency/wavelet + inside encoder + OCR；orthogonal channel + frequency fusion + high resolution；日期限制前后均查。**黄灯偏拥挤**。四条新命中 Rescuing Your Pruning、CoVisco、Glance-ETD、CAR，分别逼近早压重训、编码器内压缩、选择前移和多层对齐。仅凭标题或摘要列为 screened，以下阶段逐项核实。通用早压和“少送 token”已有强对手，完整先例风险交 W1 优先核。快检截点为 12 月 1 日；属于定向筛查，不能外推出论文数量或排他性新颖声明。[Rescuing](https://arxiv.org/abs/2610.33688) · [CoVisco](https://arxiv.org/abs/2609.39924) · [Glance-ETD](https://arxiv.org/abs/2611.20006)

初始状态：增量文献 screened；资源 unchecked；执行 not-run；latest run n/a。配置与模型/数据仅作小型静态文本核查。V1 六份文件的 SHA-256 已在开始时采集，将在终审复核。

## 首次来源纠错
方向 6 的“1.6M 像素，LLM 3.49×、整机 1.54×”已对回原文。1,605,632 是每张图预处理上限。3.49× / 1.54× 属于 **E70+P10** 联合臂；单独 P10 为 3.38× / 1.38×。保留三个原始时间及质量分组见[增量台账](../../literature/01-DELTA-LANDSCAPE-V2.md)。状态 verified。早压能触及真实瓶颈已有依据，本路线早压是否更快仍待测。

V1 与 V2 的 Stage 审核分开。本次任务书指定的 W1/A1/W3 查新/W4 使用 explore (gpt-6.2-sol / high)，W2/W3 裁决/A4 使用 deep-review (gpt-6.2-astra / high)。主进程服务端实际模型和推理档未提供可独立核验的标识。

## Phase 1 放行
独立 A1 复读后修正：Rescuing 的 5,000 是题样本，同图可重复；Glance 的 3.13× 是 HR4K 首 token，端到端为 2.73×，低分回退、OCR 反例和 A800 条件已补。RVLM 的区域寻址与 LookZoom 的问答引导缩放补入增量版图。Qwen3 的三路是按位置相加的额外特征，各有投影与写入成本，KV 始终按物理序列长度建账。更正落盘后转 Phase 2。

## Phase 2–4 · 决策与复核状态

| 阶段 | 原判断 → 证据 → 修正 | 状态 |
|---|---|---|
| A1 来源 | RVLM v1 → 11 月 25 日 v2 的定位实验；PixelPrune 单卡含混 → 8 卡 H20 的 B1 评测，单请求拓扑未确认。UHD v3 会议接收与实际读取的作者版本分别登记。 | verified |
| W2 | C/4 细分会在方图产生 448 等物理槽，原比例 resize 难精确匹配。Qwen3 主档改 3C/16，得到 400/800/1600；Qwen2.5 单独选 441/882/1764。门和三条 tap 均保留独立计数。 | verified（整数及静态公式） |
| W3 | 完整检索补 AQuaUI、F2Net、LUVC、DVSP；LUVC 的文字任务关闭前端合并。四个反射只能改变至多四个独立方向。自由空间矩阵可精确包含 DCT，Pilot 必含从 DCT 初始化的可学习臂。 | verified（文献与代数） |
| W3 路线 | L3、P4、V3.40、T2；保留一个候选。主文取决于真实等时质量前沿及算子归因。通过早压节省计算仍需实机。 | verified（独立处置） |
| W4 | 完整矩阵按两档留出修正为 116 GPU·h，1–2 卡超过两天，改为 4 卡独立跑臂；增加原生高分定位、整图缩小的等时臂及侧路置换。原生 RefCOCO 作为定位护栏。完整主表基础版 928 GPU·h，补双臂固定路由重训后单种子 944，两个端点的实际胜者去重后复种，完整表 1088–1160。 | verified（协议/预算）；资源 requirements-listed |
| A4 | 九档成本均重算，复核 RVLM 的朴素区域分母、真实父/子数、六项配对检验与 dev 锁强规则。92→116 GPU·h 补足两档和开发集；928–944 单种子→1088–1160 完整主表，含两端点胜者去重后复种。A4 回读改稿，确认四路快照、7B/32B 代表范围和路线处置一致。 | **verified，独立终审通过** |

Tier 1/2 的静态验证与实验执行独立。模型配置为官方固定版本；数据只查元数据，机器、FA2 内核分派、峰值、预言的任务收益、时钟和训练吞吐均未实测。

## 最终恢复点
Phase 0–4 已结束。**推进至 Tier-P，Tier-S 有条件，L3 / V3.40 / P4 / T2。** [两页导读](../../literature/READABLE-GUIDE-V2.md)为决策入口，[方法账本](../../literature/02-SCALE-METHODS-AND-VERDICT-V2.md)与[实验协议](../../designs/03-SCALE-EXPERIMENTS-V2.md)共用同一门槛。完整先导预算 116 GPU·h；完整主表 1088–1160 GPU·h。资源 requirements-listed、execution not-run、latest run n/a、实际 0 GPU·h。当前目录无实验 runner 或测量日志。

五个交付文件用 Pandoc GFM 解析并检查本地链接；全部目标存在。导读以本机 Chromium 按 A4、17/18 mm 页边距、10.5 pt 正文字号在内存排印为两页，第二页标题在第 2 页。Markdown 的其他阅读器可按窗口重新排版。

开工和终审对下列 V1 文件 SHA-256 的完整值逐项比对，一致；V2 任务书也一致。列出前 12 位便于定位。

| 只读输入 | SHA-256 前缀 |
|---|---|
| STATUS.md | 9521F7C1A3E4 |
| 01-LANDSCAPE-AND-PRIMITIVES.md | 3A6BE2491184 |
| 02-METHODS-AND-VERDICT.md | 20B5339C4AA9 |
| 03-FIRST-PROBES.md | 9486F306F570 |
| READABLE-GUIDE.md | 1E3F828C7C64 |
| GPT-TASK-PLAN.md | 4C0E8E9DAA96 |
| GPT-TASK-PLAN-V2-SCALE.md | C1EA33E77799 |
