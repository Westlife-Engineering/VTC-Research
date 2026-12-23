# 一件产品，从采图到最后一条判定

> Tier 1 · Method · 2026-12-19 · [候选与查新](../IDEAS.md) · [项目边界](../README.md)
> 研究问题是给定整件时间和显存，怎样让模型同时读对细小标记、判断装配关系、指出具体违规处。以下导读和迁移判断为 `workspace-inference`，数字按下文来源分列。

**2026-12-20 专项补检**　[训练视觉 Token 打分器的论文与效果](LEARNED-SCORERS.md)集中核查 MLP、Transformer、答题成败监督、强化学习及工业缺陷剪枝。第 4 节结合 E006 重查了训练的目标。**VisA 微小缺陷中，ST 的 447 张漏报有 435 张已命中缺陷格。** 先分别查缺陷格丢失、周围参照丢失、全量也答错。[E008](../../industrial-visual-routing/experiments/E008-native-compression-ratios/results/REPORT.md) 还显示，VisA 原分辨率留 1/12 时，P61 比固定动作 AP192 多检出 8 张，配对区间含零。训练打分器先验证相对简单动作的收益，分列有库和无库条件。

## 一页导读

**先找信息在哪一步消失，再决定从哪一步省钱。** 例如，工单要求“带白点的卡扣须装在刻字端，反装时指出槽位”。只有白点、只有刻字、只数卡扣或只报异常，都无法完成这张工单。把白点移到相邻卡扣上，合格结论和定位要一起改变。这个例子是设计假设，真实样本与条款仍待核对。

| 先问什么 | 最有力的现有反例 | 决定下一步的比较 |
|---|---|---|
| 塔前缩小后，白点和划痕还可辨吗 | PACE 能省塔和语言计算，但整图只选一个缩放比例。PixelPrune 已能按局部预测残差分配分辨率 | 给两个常规缩图近乎相同、高清答案相反的工件同一短网格，试能否从原像素一次编码出差别 |
| 两侧配件都在，模型还知道谁配谁吗 | RVLM 把每块原图映回区域，保留定位。SAM-LAD 已能对照正常件匹配物体 | 保持数量、外观集合和几何边界，交换部件归属。比较保留单体、保留对应关系和直接规则执行 |
| 同一表面反复打光，必须反复过塔吗 | 光度立体已经能把一组光照折成法线。金属亮斑、色印和结构起伏需要的证据可能相反 | 让光照维先压成固定张数，同时考普通纹理和只在特定方向显现的缺陷。对手包括单最佳灯和 RGB 加法线 |
| 打分器该学什么 | [E006 覆盖原表](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/results/mechanisms/coverage.csv)中 DINO192 在 722 张微小图上全部命中，仍漏报 437 张。KeepAD 表 15 证明其稠密教师有助于保留缺陷格 | 固定 192 行，分开换回缺陷格与周边正常参照，看能否救回 Full 原本答对的图。按同批正常图核误报 |
| 工单多问，能省几次视觉计算 | 完全相同的全量前缀也可共享。相似图近似复用会带入旧证据，条件变化时还要重算 | 单件算一次准备、各问分支和最后读回，比较共享 Full、联合一次回答、短前缀，另测缓存容量 |
| 只剩二元报警时还需要通用模型吗 | 专用视觉排序可强于语言判分，身份、数量、阈值都已知时规则执行代价低 | 通用模型须在未见条款、组合关系、可核查定位上带来额外正确工件，才有业务理由 |

**独立建图的结论。** 开放搜索得到三个可以改变计算路径的切口，分别从重采样、部件对应、光度成像借方法。前两者改变压缩表示，第三个直接减少编码次数。另保留硬件稀疏、视频编码信号和跨请求复用作为反例。普通的“预览再选”“大教师教小模型”“共享缓存”已有完整实现或论文实证，单独拿来做贡献很难成立。以下先列成本与证据，再与旧工作交叉核对。

## 1　两个现实约束

**整机墙钟。** `local-measurement` 取自 [E006 效率 §1–2、5–6](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/REPORT.md)、[运行配置](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/results/config.json)及[分段账](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/results/ledger.csv)，归档提交 [d0a698f](https://github.com/Westlife-Engineering/VTC-Research/commit/d0a698f44fdf508881d122c79b4e2b2508af3b07)。RTX 3090 单卡 B1、BF16 SDPA、Qwen2.5-VL-7B-Instruct、672²、P61-160510。视觉塔完整运行，LM 入口 576→192 行。

| 问题 | 实际证据 | 设计含义（推断） |
|---|---|---|
| 哪段省了 | 独立同步分段均值，纯 LM prefill 145.0→82.5 ms，1.76×。含首步全序列词表投影共省 68.0 ms | 改成只投影末位时，重测两臂。不能直接借这笔余量 |
| 谁吃掉它 | 在线路由 128.6 ms，其中搬库 28.7、三层检索 75.3、其余检索 9.1，合占 87.9% | 单去搬运仍余约 99.9 ms，简化最后的排序还不够 |
| 顾客等了多久 | 100 图正反配对，内存 RGB 至 Yes/No 同步读回 P50 423.2→473.1 ms，增加 11.8%。自然生成均为 3 ID，P50 477.3→526.9 ms | 主测 P50 差 49.9 ms 与独立分段均值差 57.2 ms 分开。这里没有多问或采集时延结论 |
| 存储省在哪 | 首步 KV 含文本 33.52→12.52 MiB，峰值 allocated 15.90→17.07 GiB，平均搬库 657.7 MiB/请求 | 把塔激活、检索临时量、锁页主存和共享页分别列账 |

**保留、读出和决策。** 前序本地讨论稿 `e006-postmortem.md` §三、四与[原报告 §3–5](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/REPORT.md)的 `local-measurement` 显示，VisA 上同源 DINO 直接检出 359，热图选 Qwen 行为 285，后者选全相交格的 554 张中仍漏 311。KSDD2 全异常 AP 为 P61 53.85%、PatchCore224 87.50%、AnomalyDINO672 88.06%。另一面，P61 相对 Full 在已见 VisA 微小组救回 73、丢 23，正常误报 47→33。历史回放经过选型，只支持保留有益信号、同时防范回退。旧复盘按前序项目 E004 推算的约 81 ms 余量已由专门测速更新。**这两个约束共同要求把最小判别单位从“保留一格”换到“同件的结论和依据同时正确”。** 后一句为推断。

## 2　检索顺序与可复核范围

2026-12-19 先读[多轴框架](../../../../knowledge/framework.md)、[跨题复用](../../../../knowledge/research-reuse.md)、项目边界及上述实证。以 2026-06-19 至检索日为快检窗口，在 arXiv 域加 `after:2026-06-19` 做四组检索。日期以版次复核，搜索返回旧稿只作追溯。下表是检索线索，命中不作计数推断。

| 实际关键词 | 近期命中 | 拥挤的主张 |
|---|---|---|
| visual token compression vision encoder acceleration high resolution VLM | PACE、CAPT、VisCo | 泛称提前压缩和适配 |
| industrial anomaly inspection multimodal multi-view reasoning MLLM compression | Anomaly-LR、GLLS 等线索 | 泛称局部证据辅助推理 |
| visual prefix KV cache reuse multi turn VLM | CAR-KV、VisMemo | 共享、差量发送、近似命中 |
| token compression visual VLM distillation projector grounding | TBD、CAPT | 全量教师指导压缩学生 |

先按信息损失位置建图，再读 MLLM 和本项目三份草案、前序两篇报告。补检 arXiv、CVF、ACL Anthology、NeurIPS、OpenReview、Semantic Scholar、期刊站和官方 GitHub。检索摘要只用于筛选。下列为精选全文切片，补检词见[逐案审计](../IDEAS.md)。同一方法会议与作者稿合并，旧综述索引沿用原登记。未做穷尽计数或跨硬件排名。

只读 MLLM 交叉核对（`secondary-relay`，路径相对兄弟库）。`maintenance/research/visual-token-compression-research/status.md` 的 I0–I3 试点提醒同名预算仍可能没有严格可比组。`wiki/efficiency/Visual-Token-Compression.md` 的位置与补充分量、`Compression-Information-and-Utilization.md` 的训练暴露、`Resource-Ledger.md` 的 FastVLM 分段计时分别落实在下表的坐标、训练、墙钟三列。检索归档后，粗压后展开、双坐标尾读、全层保留副本、频空选点微调、物理块静态预写仍按[原复议条件](../../../../knowledge/research-reuse.md)处理。

## 3　最值得拆开的系统

**统一主改造对象选 PACE。** [PACE: A Unified Condense-and-Extract Paradigm for Fast VLM Inference](https://arxiv.org/pdf/2608.27206v2#page=4)，[EMNLP 2026 Findings 正式条目](https://aclanthology.org/2026.findings-emnlp.1138/)，核作者稿 v2。它在表 1 的固定分辨率各档综合结果领先该表对手，有同宿主实测及公开实现。这里采用这个可复核范围内的强基线。尚无统一工业工单下的跨论文领先排名。

- **路径**（`primary-paper`，pp.4–6 §3、表 1，p.19 式 9–10）。免训。先用浅层视觉预览估全局冗余及局部细节，APC 对整图选一个分辨率，再从头编码。DDAE 融合视觉与语言注意力，默认前两层仍看 APC 后全序列，后续层才短。单图、无正常库，无外部专家。固定档是初始像素预算 2048×28²，10% 对应全流程名义保留率。
- **质量**（`primary-paper`，p.6 表 1）。固定 10% 时 Full、去 APC、完整 PACE 的 DocVQA ANLS 分别为 94.74、65.54、69.55，MMBench 82.99、80.07、83.33。加入 APC 后两列都回升。把 DocVQA 缺口全归给缩放缺乏证据。p.8 表 4 把提取推迟到第 24 层，ChartQA 73.52→78.96，prefill 35.26→68.12 ms，分母是关掉 DDAE 的 74.52 ms。
- **墙钟**（`primary-paper`，pp.7–8 表 2、pp.14–15 附录）。单 RTX 4090，DocVQA 与 TextVQA 平均 TTFT 365.89→116.79 ms，含预览及缩放，未含后续解码。93.8% 是九任务相对综合表现。表 2 计时只取两任务，附录 pp.19–20 表 12 另列同档九任务平均 TTFT 374.58→112.08 ms（3.34×），也含 APC。
- **代码**（官方源码，`core-path-verified`，静态核查）。[jjL357/PACE @ 240b2206ef0e5a995c3c4d73d39caecc899a0c72](https://github.com/jjL357/PACE/tree/240b2206ef0e5a995c3c4d73d39caecc899a0c72)，以下均在 `pace_vlm/models/`。[AdaptivePixelCompressor.score / compress](https://github.com/jjL357/PACE/blob/240b2206ef0e5a995c3c4d73d39caecc899a0c72/pace_vlm/models/adaptive_pixel_compressor.py#L201-L262) 用实际取整比例 r 和双三次缩放。[generate_until](https://github.com/jjL357/PACE/blob/240b2206ef0e5a995c3c4d73d39caecc899a0c72/pace_vlm/models/pace_qwen2_5_vl.py#L132-L198) 拒绝视频与非单图，设置剩余比例 min(B/r,1)。[语言模型 forward](https://github.com/jjL357/PACE/blob/240b2206ef0e5a995c3c4d73d39caecc899a0c72/pace_vlm/models/modeling_pace_qwen2_5_vl.py#L1291-L1375) 打分、取 top-k、同步收紧位置。r 小于 B 时不会补回整档。DDAE 随文本变，逐问共享最多先假设到不变边界。
- **口径纠错**（`verified`）。公开脚本的 `end_to_end_latency` 在 APC、处理器与搬运后才包围 `generate`，含后续生成。直接抄它会同时漏计前端和混入解码。[复现说明](https://github.com/jjL357/PACE/blob/240b2206ef0e5a995c3c4d73d39caecc899a0c72/docs/reproduction.md) 默认 FA2。今后需独立外包整件计时，另复测论文边界和 SDPA 对照。权重 revision、依赖与双图移植未核。

**改哪个决定。** 先锁预览、选定的输出尺寸和下游规则，只换“每个粗位置怎样从原始像素取值”。其次单独替换 DDAE 的独立选格。多灯只改输入构造，使用单图入口。多图版、取消 DDAE 的共享版均按移植命名。直接竞争系统限原版 PACE、共享 Full、产业专用前端加规则、任务适配型 JUDO、资源匹配的 FastVLM。其余为相应机制的必比近邻。跨宿主只能报完整系统，单因素结论留给同宿主移植。

## 4　方法矩阵与一手证据

本节与 §5 的论文条目均为 `partial`，所列页、节、表是实际核查范围，机制与表内数字为 `primary-paper`。p. 从 PDF 第一页起计，链接版本固定，HTML 用章节。仅标作者稿的条目按预印本引用，所列会议或期刊另有标明。未列跨问缓存实验时只采用原任务边界。表中“未取时”表示未从核读部分采信可用的整程时延。适用性为 `workspace-inference`。除 §3 及 §6 的仓库外，代码与权重均为 `unchecked`。

### 4.1　省塔、保留几何，还是靠语言端适配

| 完整方法及版本 | 首次减量、信号和输出 | 训练与在线依赖 | 同篇结果、实际边界与迁移限制 |
|---|---|---|---|
| [Token Merging: Your ViT But Faster](https://arxiv.org/pdf/2210.09461v3#page=4)，ToMe，ICLR 2023 | 塔内按键相似性二分匹配，逐层合并，输出带大小的聚合特征 | 无额外专家或参数，可免训或带合并训练，前层仍稠密 | pp.3–4 §3、表 1，MAE ViT-L/16 消融基准 85.96% top-1、93.3 im/s。图像分类吞吐。相似铆钉可能被合并，数量要单测 |
| [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/pdf/2301.12597v3#page=3)，ICML 2023 | 全塔后 Q-Former 用固定学习查询跨注意力，输出短潜变量，原网格身份隐去 | 冻结两端，分阶段学接口和映射，无参考库 | pp.3–4 §3、p.6 表 2，ViT-g 配 FlanT5-XXL 零样本 VQAv2 val 65.2、test-dev 65.0。单图 QA，未取时。固定查询可作区域压缩的底线 |
| [FastVLM: Efficient Vision Encoding for Vision Language Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Vasu_FastVLM_Efficient_Vision_Encoding_for_Vision_Language_Models_CVPR_2025_paper.pdf#page=7)，CVPR 2025 正式版 | FastViTHD 提前降采样，卷积及后段注意力，多尺度特征合成短空间网格 | 换塔，投影预对齐再联合训练，单图无需专家 | pp.4–5、7–8，印刷 19772–73、19775–76，表 6 R29/R31，256 行对 576 行，TextVQA 70.6 对 58.2，TTFT 577 对 1297 ms。CoreML 塔加 MLX prefill 的拼合估算，训练量和分辨率也变。适合作整机竞品 |
| [PixelPrune: Pixel-Level Adaptive Visual Token Reduction via Predictive Coding](https://arxiv.org/pdf/2604.00886v1#page=5)，2026 作者稿 | ViT 前二维邻居预测，默认精确相等才跳过，保留原坐标的变长 patch | 无参数、可免训。须让后端真正跳过格子，另有训练实验 | pp.4–5 §3.2、pp.8–9 表 4，Qwen3-VL-2B、H20、B1，科学界面图保留 26.2%，选择 1.2 ms，TTFT 833→198 ms。文档/界面常有整片同色，传感器噪声可能使相等率接近零 |
| [MoE-ViE: Mixture of Experts Vision Encoder for Efficient Image and Video Understanding](https://arxiv.org/pdf/2608.17402v1#page=24)，作者仓库标 ECCV 2026 | 视觉 FFN 按 token 选少量专家，保留网格，省激活计算 | 训练新塔并接入 VLM，专家为塔内参数，依赖稀疏内核，无外库 | pp.9–11 §4.2、表 7，p.24 表 18，H100、2 帧 4 tiles，H/14 整程 433.3 ms，SigLIP2-g 432.8、PEcoreG 493.2。换参照就改变结论 |
| [RVLM: Fewer Tokens, Better Resolution Scaling, Fine-Grained Spatial Grounding](https://arxiv.org/pdf/2611.29146v2#page=8)，2026 技术报告 | 完整 ViT 后按图像连通区域聚合，保留 patch→区域映射，定位再解码 | CPU 分区，不用外部语义专家，联合训练塔、连接器、LM 两阶段 | pp.4–5 §3、p.8 图 3、p.21 表 11。相同逐图预算，Image QA 对 VisionZip 84.4 对 84.4，计数 91.1 对 65.4。H100 B1 限输出 1 token，PVLM→RVLM 的 E2E 从 1 crop 的 38.6→41.1 ms 到 32 crops 的 163.3→106.2 ms。不要把多 worker 吞吐当串行尾延迟 |
| [CORE: Compact Object-centric REpresentations as a New Paradigm for Token Merging in LVLMs](https://arxiv.org/pdf/2511.14072v1#page=3)，2025 作者稿 | ConvNeXt-L 共享塔及 Mask2Former 头提物体掩码，按物体池化、质心排序，固定或自适应长度 | 视觉组件冻结，先训投影，再加语言 LoRA。分割头始终收费 | pp.3–5 §3、p.7 表 3–4，POPE 固定档 CORE 160 行、86.0、总 1122 s，LLaVA-NeXT-7B 2880 行、86.8、2293 s。表下注称部分结果转引，未逐行标明。保守将对手行列作 `secondary-relay`，不用作同机加速证据 |
| [Rescuing Your Pruning: Rethinking Visual Token Pruning and Post-Training Recovery in MLLMs](https://arxiv.org/pdf/2610.33688v1#page=10)，CAPT，2026 作者稿 | 塔内 ToMe、投影处 AIM、LM 内剪合分层组合，各层长度不同 | 带压缩续训，单 LM 级只开语言模型，其余全开。推理无教师 | pp.4–5 §3、p.8 表 2、p.10 表 3。A100 B1 SDPA、TextVQA 单 token，E70+P10 的 TTFT 213.06→138.61 ms，一般理解保留 100.2、细粒度 ATR 85.3。后者是任务保留口径。表 2 的续训归因限 LM 内 |
| [VCompactor: Learning Compact Vision Tokens for Frozen VLMs](https://arxiv.org/pdf/2612.09375v1#page=21)，2026 作者稿 | 全塔后双流压缩器与学习查询，产出固定数潜变量，可多预算 | 冻结宿主，重建、逐层对齐、输出匹配。推理保留压缩器，去教师 | pp.3–5、p.8 表 5、pp.20–21 §D.2 表 S14，LLaVA-OneVision-7B、32 帧 B1，1% 档 TTFT 200 ms，Full 256、SimpleCluster 192。GPU 计时含塔、压缩和 prefill，后 16 步分列。极短序列不保证最快 |
| [Token-Budget Distillation: Transferring Full-Token Semantics to Compressed Video Vision-Language Models](https://arxiv.org/pdf/2608.28138v2#page=6)，TBD，[ACM MM 2026](https://doi.org/10.1145/3767308.3835088)，核作者稿 | 压缩视频学生对齐全 token 预测，长度由压缩路径规定 | 冻结主干学 LoRA，教师只在训练期，保留原压缩代价 | pp.3–4 算法、pp.5–6 表 1，LLaVA-Video 四基准均分 60.7→59.7（20%），10% 为 58.9。未用该表推导在线时间 |
| [ResiSight: Adapting Decoders to Visual Token Compression via On-Policy Self-Distillation](https://arxiv.org/pdf/2612.16368v1#page=8)，2026 作者稿 | 保持压缩输出形态，调整读出。全量与保留视图共同指导学生 | EMA 教师在训练期，解码 LoRA，部署沿用原压缩器 | pp.5–8 §3、表 1，PDrop 排名，GQA 语义评分 52.30→61.28。质量恢复对照，未取时 |

**对算子的取舍。** 相同短格可来自预先缩图、训练式重采样、层内合并或全塔后的变换。前两者有机会减少塔的读取，末两者更容易保留上下文。频域对照沿用[Fourier 谱系](../../fourier-backbone-landscape/literature/method-genealogy.md)和[频空混合归档](../../../archive/freq-spatial-hybrid-vtc/literature/LITERATURE.md)（`secondary-relay`）。DCT 截断再逆变换给粗空间格，系数直接入模须另给基坐标，Braco 还追加学习池化的空间行。同数据同更新模块下才可谈表示差别。把相同 DCT 换块大小或换选点日程，列作消融。

### 4.2　多图、多问和工业任务

| 论文与版本 | 路径、条件、训练与表示 | 同篇结果、缓存边界与工业含义 |
|---|---|---|
| [VisCo: Leveraging Large Language Models as Intrinsic Encoders for Visual Token Compression](https://arxiv.org/pdf/2607.12756v2#page=8)，作者确认 ACM MM 2026 录用 | 全图先经编码路径，学 memory token 及编码 LoRA，冻结解码器复用短逐层 KV，无外库 | pp.4–5、p.8 表 6、图 7，32 行档另付 63.7 ms 编码，固定长答推理列 5.5→4.8 s。短答要分摊首次编码，未知问题可复用的部分须逐层确认 |
| [VLCache: Computing 2% Vision Tokens and Reusing 98% for Vision–Language Inference](https://arxiv.org/pdf/2512.12977v2#page=7)，2025 作者稿 v2 | 相同图像哈希命中可复用塔输出，非前缀层再选择性重算 KV。依赖已有缓存和校准，未引入图像专家 | pp.3–5、p.7 表 1，H20-3e、Qwen3-VL-8B、5K，原始、免 ViT、动态重算 TTFT 分别 1.993、1.631、1.222 s。命中收益与首次建池分列，完全同前缀优先精确共享 |
| [Visual Cache Reuse for Efficient Multimodal Inference](https://arxiv.org/pdf/2610.25136v1#page=10)，VisMemo，2026 作者稿 | 相似图检索，低熵位置候选，当前问题预热注意力决定旧 KV 复用、重算或屏蔽。需要缓存索引和当前视觉路径 | p.4 图 4、p.10 图 12，GLM-4.6V-Flash 2K miss→近似命中 prefill 48.2→53.7 ms，Qwen3-VL-32B 8K 近似命中降 48.3%。缺陷可能恰是相似工件的细小不同 |
| [SIEVE: Preserving Cross-Image Evidence via Depth-Aware Token Compression](https://arxiv.org/pdf/2611.00351v2#page=7)，2026 作者稿 | 免训，全塔后逐图池化，层内按问题选并在图内合并，逐图分配、按层减量，无外库 | pp.3–5、p.7 表 4–5，LLaVA-OneVision-7B、H100，层均 12.5% 档 prefill 含 LM 前缩减，100.4→53.5 ms。跨图任务要保留图源，不能直接套整件倍数 |
| [CodecSight: Leveraging Video Codec Signals for Efficient Streaming VLM Inference](https://arxiv.org/pdf/2604.06036v5#page=9)，2026 作者稿 | 免训，借码流运动和残差在塔前剪，跨重叠窗口复用、刷新 KV。依赖视频编码结构 | pp.3–6、8–9 表 2、图 9，流式负载平均 TTFT 加速范围 3.0–5.4×，视频 QA 最多降 4.64 点。静态多光原图若额外转码须计入 |
| [JUDO: A Juxtaposed Domain-Oriented Multimodal Reasoner for Industrial Anomaly QA](https://arxiv.org/pdf/2605.20284v1#page=7)，ICLR 2026 | 正常与查询图并置，对照定位与语言回答。分割监督、领域 SFT、GRPO，在线一张参考。质量竞争者，无显式固定 K | pp.4–7 图 1、表 1，MMAD 一参考，7B 基座→JUDO 七项 72.56→81.20，定位 61.17→73.01，判别平衡准确 71.39→65.04。未取时。均分提高仍会多放行或误拒 |
| [ADOPD: Calibrated Reference-Privileged On-Policy Distillation for MLLM-Based Industrial Anomaly Detection](https://arxiv.org/pdf/2608.09789v2#page=5)，2026-12-17 v2，[作者仓库](https://github.com/withTai/ADOPD)标注 AAAI 2027，按作者稿核读 | 训练用匹配/错配参照与冻结 32B 教师，一轮蒸馏 4B。上线只送查询图，省参考整条路径 | pp.3–5 图 2、表 1，[HTML 表 1](https://arxiv.org/html/2608.09789v2)，零参考 Qwen3-VL 七项 71.17→77.28，定位 58.58→63.08。未取时。与一参考主轨分表 |
| [SAM-LAD: Segment Anything Model Meets Zero-Shot Logic Anomaly Detection](https://arxiv.org/pdf/2406.00625v4#page=9)，[Knowledge-Based Systems 2025](https://doi.org/10.1016/j.knosys.2025.113176)，核 v4 | SAM 分割、正常参考、物体匹配再估异常，输出分数和位置。专用视觉系统，不走 LM | §§3–4，pp.9–10 表 2、§4.4.2。作者相对表中最强既有方法报告图 AUROC +0.7、像素 sPRO +5.4，部分对手为转引。未取时。实例表加规则是必须跨过的门槛 |
| [Visual Anomaly Detection under Complex View-Illumination Interplay: A Large-Scale Benchmark](https://arxiv.org/pdf/2505.10996v1#page=6)，M²AD，[Pattern Recognition 2026 录用，刊版入口](https://www.sciencedirect.com/science/article/pii/S003132032600631X)，数值用 v1 | 12 视角×10 灯，Synergy 按件合并检测分。Invariant 经可检性筛选，约留 75% 异常图。无原生换规问答 | pp.4–5 §3、pp.6–8 表 2–3、图 4。Dinomaly Cube 224→448，O-AUROC 按表 82.3→96.4，正文起点 82.6，保留冲突。RD++ 从 48→72 配置降 0.9 点。单灯独有证据须在未筛选组核实 |
| [MMVIAD: Multi-view Multi-task Video Understanding for Industrial Anomaly Detection](https://arxiv.org/html/2605.10833v1#S4.T3)，2026 作者稿，HTML | 视角序列，VISTA 用结构化 SFT 加可见性奖励 GRPO，输出多任务及可见时间。未直接减塔 | §4 表 3，Unseen 四任务均值 45.0→57.5。联合读出有单独训练价值，视频帧与固定相机多灯分开。未取时 |
| [Real-IAD MVN: A Multi-View Normal Vector Dataset and Benchmark for High-Fidelity Industrial Anomaly Detection](https://arxiv.org/pdf/2605.07149v1#page=8)，2026 作者稿 | RGB 与法线双流 ViT，CPRN 学共享原型、重建和熵正则，输出异常图。需要法线输入，逐视角再聚合 | pp.4–5、p.8 表 4，五视角聚合 P-AUPRO 为 RGB 0.6410、朴素拼接 0.8104、完整 0.8558。没有语言质量和等时结论。提供现成法线与从灯栈估法线需分账 |

## 5　查新阶段补入的完整近邻

以下按解决的问题列出，沿用 §4 证据与阅读标记。三类原语都有先例。把算子名称换成工业术语不会增加方法贡献。

| 针对问题 | 方法与准确定位 | 已有证据与限制 |
|---|---|---|
| 缩图能否学习 | [Learning to Resize Images for Computer Vision Tasks](https://arxiv.org/pdf/2103.09950v2#page=3)，ICCV 2021，核作者稿 pp.3–5 图 3、表 4 | 原像素 CNN、双线性特征重采样与跳连，联合训练任务模型，输出常规小图。Inception-v2 256→224 的 top-1 错误 24.0%，普通原图双线性到 224 为 26.7%，表列 FLOPs 也增加。无专家，无工单计时 |
| 同短格的高频 | [Wavelet-Based Image Tokenizer for Vision Transformers](https://arxiv.org/pdf/2405.18616v1#page=5)，2024 作者稿 pp.5–6 式 10–18、p.9 表 2 | 小波低频和细节通道对齐后块稀疏投影，随 ViT 训练，无库。512²、256 token，db1-5 对 patch/32 的 ImageNet top-1 81.63 对 80.89。投影宽度 H 也变，训练吞吐不能代表推理 |
| 学生该模仿什么 | [Multi-Granularity Distillation of Intervention Sensitivity Representations for Multimodal Large Language Models](https://pmc.ncbi.nlm.nih.gov/articles/PMC13766345/)，[Sensors 2026 期刊版](https://doi.org/10.3390/s26216963)，HTML §3、§4 表 3 | CMVAD 通过局部干预、教师归因与证据排序训练学生，表 3 的 GQA 和 TextVQA 分别为 63.3 和 57.3。推理使用学生。未取时，改变证据敏感性的监督已有先例 |
| 挑一个局部够吗 | [Foveated Compression: Selective High-Resolution Preservation for Token-Efficient VLMs](https://arxiv.org/pdf/2610.07729v2#page=7)，2026 作者稿 pp.2–4 图 1、p.7 表 1 | 全分辨率编码后自蒸馏 3×3 合并，学习恢复一个区域。20.99% 行宏分 69.61，近预算缩图 19.82% 得 70.99，同动作真值上限 82.73。上限不代表可部署，表为质量 |
| 位置和外观能否一起存 | [Region Covariance: A Fast Descriptor for Detection and Classification](https://www.merl.com/publications/docs/TR2005-111.pdf#page=8)，ECCV 2006，核 MERL TR2005-111，PDF pp.4、8–10 式 2、13、图 3 | 区域坐标、色彩、梯度的协方差，包括位置及外观交叉块。用模板匹配定位，图 3 对照直方图。无需训练，未提供本任务的读回证据 |
| 简单标记能否消掉错绑 | [Visual Structures Help Visual Reasoning: Addressing the Binding Problem in LVLMs](https://arxiv.org/pdf/2506.22146v4#page=7)，NeurIPS 2025，核 v4 pp.2–4、p.7 表 4 | VISER 在原图加线和说明，免训、不减行。Qwen2.5-VL 的 3D 关系准确率 78→82.5，Natural 80.10→77.04。按分组检查遮挡和捷径 |
| 物体槽是否足够 | [Lost in the Slots: Revisiting Object-Centric Representations in the era of Foundation Models](https://arxiv.org/pdf/2611.38775v1#page=4)，2026 作者稿 p.4 表 2 | 学习槽对照稠密特征。DINOv1、Qwen2.5-7B，RefCOCO 三列首列 dense 46.5、SPOT 27.1。只作信息瓶颈反例，移植仍需对齐预算、头和训练 |
| 灯向残差能否显缺陷 | [A Contrario Multi-scale Anomaly Detection Method for Industrial Quality Inspection](https://arxiv.org/pdf/2205.11611v1#page=9)，[2023 书章](https://mtailanian.github.io/publications/)，核 2022 v1 §V、pp.9–10 图 6、表 IV | 同件五灯 PCA，末三分量的皮革缺陷更明显。PCA+PixelNFA 粗标 ROC AUC 89.53%。该表未隔离只取末三分量的贡献。在线拟合、输出检测图，无 LM |

**收敛时追加的直接挑战。** [Messages, Not Tokens: Grounded Coresets for Faithful VLM Compression](https://arxiv.org/pdf/2608.02134v1#page=6)（GMC，2026 作者稿 v1，`primary-paper`，pp.2–4、p.6 表 1）。在模型内部选择承载行并拟合群体传给解码器的有符号消息，免训练，随后恢复原生注意力。Qwen2.5-VL-7B 最终 256 行，进入第 2 和第 16 块前压缩的平均相对保留分别为 97.78%、100.36%。早层成本不同。对位置读回的挑战是通用消息匹配是否足以保住特定错装，须比较同预算与同时间两档。

**复用旧证据。** 前序项目的 `mllm-task-and-gaps.md` §2–4 和 `direction-exploration.md` A–H、版本表均为本地讨论稿。以下只补改变裁决的边界。

- 复核 [AnoPrune v1，2026 预印本附 C.3](https://arxiv.org/html/2612.05432v1#A3.SS3)（`primary-paper`），98.8% 的分母是异常图错答，其中至少留一缺陷格。按旧报告 §3.2–3.3（`secondary-relay`），无领域知识的五题、双图、完整塔和正常库，去位置句后平均 66.41→67.33，定位 61.31→61.26。原系统加提示的收益不可归给短序列。完整有库方法、无库单模板差分、全文本提示对照分表。
- 复核 [CASCADE: Constraint-Aware SCAffolded DEcomposition for Logical Anomaly Detection v1](https://arxiv.org/pdf/2611.13820v1#page=6)，p.6 表 I（`primary-paper`，ICDM 2026 议程身份沿用旧报告）。Splicing Connector 配对，原图 61.4、偏移 ID 38.6、约束编号加颜色 88.3。条款标记本身是强干预。
- [MSDD 期刊版](https://doi.org/10.1038/s41597-025-04454-6)本次网页受限。沿用方向报告 H 的 Image mixing、表 4（`secondary-relay`），静态混合对 TSCM 的 YOLOv5-m6 mAP50 为 0.704 对 0.774。保留已学融合为强对手。采用原图堆栈时要另核实际开放的原帧及配准。旧报告的 KeepAD、ADoRe、VMAD、Triad、QViD、REFILL、SparseVILA、CAR-KV、GapSight、FOCUS、TGAD、StreamDelta、GLLS 等只在对应决策处引用，身份与版本不升级。

## 6　官方实现登记

访问日同上。以下为 `docs-browsed`，README 文档记录了实现或权重入口。可下载性、权重内容、环境均未验证。主对象代码另见 §3。

| 仓库与固定 README | Git commit | 已核入口和移植边界 |
|---|---|---|
| [KlingAIResearch/VCompactor](https://github.com/KlingAIResearch/VCompactor/blob/4779bef8c28c0d9aef36a44b3e30e60722292747/README.md) | `4779bef8c28c0d9aef36a44b3e30e60722292747` | README 第 81–84 行有单预算与嵌套预算权重，视频版需改图像分组 |
| [OPPO-Mente-Lab/PixelPrune](https://github.com/OPPO-Mente-Lab/PixelPrune/blob/8d347eb1bdec92c5991057e75d424ecc1ecfe53e/README.md) | `8d347eb1bdec92c5991057e75d424ecc1ecfe53e` | 第 14、136–139 行，免训入口另有 GUI 微调权重要求，Qwen3 与 2.5 需分开 |
| [apple-aiml-research/ml-fastvlm](https://github.com/apple-aiml-research/ml-fastvlm/blob/6f7b13179bbc81e6aa7d921bc7c6335c43904778/README.md) | `6f7b13179bbc81e6aa7d921bc7c6335c43904778` | 第 38–49 行有 PyTorch 权重，部署计时另走苹果栈 |
| [withTai/ADOPD](https://github.com/withTai/ADOPD/blob/35c9a1d1178e20cfd24912162c0464787e8b086e/README.md) | `35c9a1d1178e20cfd24912162c0464787e8b086e` | 顶部模型、6K 数据和训练/评测入口，先审教师数据谱系 |
| [woodavid31/JUDO](https://github.com/woodavid31/JUDO/blob/70194e1ceda3e9dbaea10e9f96c6f56513c90970/README.md) | `70194e1ceda3e9dbaea10e9f96c6f56513c90970` | 第 7–8、41–44 行给权重及数据入口，需核对主榜权限 |
| [facebookresearch/moe_vie](https://github.com/facebookresearch/moe_vie/blob/7c34cb2f3897c53aa7131cdbbbd35b1c5412c365/README.md) | `7c34cb2f3897c53aa7131cdbbbd35b1c5412c365` | 顶部 Models、Scale 表给视塔权重，完整多模态对齐另计 |
| [Zyvpeng/VisCo](https://github.com/Zyvpeng/VisCo/blob/f5b3e039a68909bb5870a8e3a4e3b8a7aaeab949/README.md) | `f5b3e039a68909bb5870a8e3a4e3b8a7aaeab949` | 第 48、55–58 行，Qwen2-VL 36 行权重，非表 6 同宿主 |
| [Odysseusq/VLCache](https://github.com/Odysseusq/VLCache/blob/59b871d6ff895ce4bed2801514031cdd7c42c0b1/README.md) | `59b871d6ff895ce4bed2801514031cdd7c42c0b1` | 第 6–12 行区分本仓库与 SGLang 性能实现，不能把链接当已验证内核 |

[MMAD 官方规则 @ 49db95b39b49acd344c7b915d0b422b09d303102](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/LEADERBOARD.md#main-track-rules)（`docs-browsed`，2026-12-19）。修订七任务主轨每图一张默认正常参考，四源全覆盖。MMAD 及 MVTec-AD/DS-MVTec、VisA、MVTec-LOCO、GoodsAD 不用于训练、建库、校准或选型，教师与辅助专家同限。外域开发需按源图、工件、视频、重编码和衍生问答排重。BBox 独立模板、旧已见 VisA、换规自编工单、零参考或多灯研究另报。旧结果驱动的方案须标明探索性及已知来源接触。

## 7　从证据到方法

| 设计或瓶颈缺口 | 正常工作点与触发条件 | 待验证原因 → 方法动作 |
|---|---|---|
| G1 首次降采样后的局部可辨性 | PACE 的 MMBench 稳住，DocVQA 仍大幅低于全量。Foveated 的单块选择又落后近预算缩图 | 假设关键信息在缩图后已混同。用与宿主缩放对应的余量编码，固定行数，分开验证塔前和下游损失 |
| G2 同组内位置与属性的归属 | RVLM 图 3 相同 Image QA 下计数分开，CORE 能压物体，VISER 对自然图反向。重复配件、空槽或互换时触发 | 假设少量保留可按槽查询的统计量能胜过整组平均。独立改变配对，检验定位与换规 |
| G3 多光重复编码和唯一可见证据 | M²AD 表 2–3 有分辨率收益，增加配置也有退化。RGB 加法线比单 RGB 强 | 假设汇聚时丢失了哪盏灯显出细节的证据。压光照轴并留来源，给结论附可复核灯位 |
| G4 外部依赖与重复读取 | E006 检索超额，VLCache 暖命中和 VisMemo 短上下文反向 | 分开验证只读查询图的打分头、整套零参考推理和按工单一次选格。比较双方都可复用 KV 时的整件耗时。训练只用外域，取舍见[打分器专项第 4 节](LEARNED-SCORERS.md) |

**归因与协议缺口。** 路由分数偏移、后端差别、位置提示、比较阈值、教师看过更多数据、多工人吞吐和单件等待差别，都可推翻一个解释。它们决定对照设计，单独不列方法候选。按[评测](../../../../protocols/benchmark-evaluation.md)、[延迟](../../../../protocols/latency-measurement.md)及[复现](../../../../protocols/reproducibility.md)分开记录。最终选择见[决策导读](../IDEAS.md)，资源 `unchecked`，新方法执行 `not-run`，最近运行 `n/a`。
