# Fourier 视觉 token 压缩：从论文主表到第一组复现

**阅读结论。** 在截至 2026-11-30 核查的 2024–2026 六会 15 届题录中，直接用变换形成单图视觉入口的工作有两篇。Fourier Compressor 将低频系数逆变换成粗网格，Braco 将一部分预算留给从原空间特征池化的细节槽。两者在各自协议下都能保住不少通用问答分数，读字对预算更敏感。单卡第一组值得比较的是 **LLaVA-1.5-7B dense 576、已适配 Fourier 144、同入口 144 槽的 VisionZip**，先看同图的文字错误与物体存在性错误如何变化。[全景与论文原页](../literature/landscape.md) · [任务热图与原表定位](../literature/tasks-and-baselines.md) · [复现入口](../designs/reproduction-playbook.md)

## 研究版图

| 时间 / 范围 | 已有工作集中在哪里 | 证据仍缺在哪里 |
|---|---|---|
| 2024–2025 | FastV 等工作建立了层内选择对照。SparseVLM 用在线矩阵秩调配裁减，METEOR 用离线期望秩分配多视觉塔预算。Fourier-VLM 于 2025-08 首发，和 ECCV 2026 的 Fourier Compressor 是同一身份。 | 名义保留数相同，首层看到的视觉信息仍可不同。重看早期结果需知道第一次裁减发生在哪一层。 |
| 2026 单图 | Fourier 在 projector 前输出粗网格，Braco 划分基槽和空间槽。在 Braco 的同一 9 槽消融中，4 基槽＋5 空间槽、9 个基槽、9 个空间槽相对 dense 的聚合表现分别为 93.2、89.8、92.0。 | 此消融支持将部分预算拨给空间分支。稀疏归一化、温度调度、梯度先验各自贡献，以及对小字或精确框定位的逐题恢复率，原表没有分解。 |
| 视频、谱近邻与缓存 | FreshMem 用频率系数和稀疏残差构成视频历史，是第 3 个变换主干。11 个谱信号近邻中 10 个有全文卡，SWIFT 仅初筛。TACT-KV 和 AttentionPack 单列缓存表示边界，近六个月预警另有 7 族，其中 2 个是边界。 | 时间记忆、原始位置的剪除、缓存字节各有不同分母。两篇单图核心的八项主表均只有一列 TextVQA，均缺直接的框定位和文档专表。 |

从 12 维设计卡看，已有较多比较覆盖**从原 patch、帧或 KV 中选谁**，同一宿主、物理入口 K、训练暴露量下比较**系数/粗格怎样和局部证据配合**的设置较少。后一个判断限本次论文池。量化后的缓存字节、层均 token、裁图数量均不能替代首层输入数。[逐届范围与 12 轴卡](../literature/landscape.md) · [Braco v2 Fig.5，p.9](https://arxiv.org/pdf/2609.35232v2#page=9) · [Table 6，p.20](https://arxiv.org/pdf/2609.35232v2#page=20)

## 底座决定了适配成本

| 宿主 | 论文与代码已经支持什么 | 迁移时先核什么 |
|---|---|---|
| LLaVA-1.5 | Fourier 以 558k 图文对训练 projector 一轮，再用 665k 指令数据两轮，更新 projector 与 LLM LoRA，视觉塔冻结。7B 发布 36/64/144/256 四档，13B 发布 144。Braco 同样用 558k＋665k，各一轮，逐方法逐预算重训。阶段一训压缩器与 projector，阶段二再开放 LLM。 | 真实送入 LLM 的槽数、预算专用权重、LoRA 或全参更新；NeXT 要多记每个 tile、拼接与换行符。Braco 查到训练栈，未核到作者预算成品。 |
| Qwen2-VL / 2.5-VL | Fourier 有 2B / 3B 各一组专用权重。两者均在原生 merger 后变换，用 600k 单图对话训练两轮，开放视觉塔、merger 和 LLM。发布名 0.67 表示每个空间轴约留 2/3，总槽还受双轴取整影响。FreshMem 报告 Qwen2-VL-7B 视频实验，未核到官方实现。 | 逐图对应网格、占位符与 M-RoPE。Qwen2.5 视频还要传回依赖 FPS 的每格秒数。Braco 使用 Qwen2.5 **语言**骨干的实验沿用 LLaVA 式视觉接口。 |
| Qwen3-VL | 本次未核到两个单图核心的原生 Qwen3-VL 发布。缓存边界 TACT-KV 有 Qwen3-VL 论文结果；近邻 MuKV 涉及 Qwen3-VL 视频缓存。 | 若改视觉入口，要同时对齐 DeepStack 多层视觉特征、每个图像占位与位置编号。使用原生 Qwen3-VL 的缓存侧结果无法验证这项接口。 |

[分底座方法卡](../literature/landscape.md) · [权重 revision、接口、依赖与资源分档](../designs/reproduction-playbook.md)

## 血统、胜负与反例

- **最常出现的名字与作者实际借用的算子要分别数。** 在 21 个有全文的非 V0 目标、53 个机制行中，87 篇非 Fourier 邻居共命中 121 次。FastV 为 8 次，VisionZip 与 PruMerge 各 7 次，三者各覆盖 6 篇；作者采用或明示设计动机分别仅 1、2、1 次。PruMerge 同时出现于两个非 V0 核心，FreshMem 明引事件质心合并，Braco 只将它列作对照。Braco 空间支路直接可追到 TokenLearner 与 sparsemax，权重作用在原网格 X。两个非 V0 核心都未实现 CDPruner 的问题条件 DPP、PPE 的多来源位置编码或 DSTP 的按需回取；分别要解决有正负取值的变换系数与原空间位置的相关性、全局基的锚点、以及供回取特征的存储成本。[实现关系、引用等级与 0/2 分母](../literature/method-genealogy.md)
- **高频对手中，FastV 与 PruMerge 的证据性质不同。** 13 篇可查主表合计 43 个基线家族、141 个“家族×表”出现项。FastV 与 PruMerge 均出现于 7 篇，但前者的 7 篇全是谱信号近邻。Fourier Table 3 的对手多为转引，只有 MQT 在该表能按共同物理档逐列比，Fourier 为 28 胜、1 平、3 负。标成 144 的 PruMerge+ 是多任务平均，ATP 是层/样本平均。Braco 的同流程逐档重训给出更强对照，TokenPacker 在 25、16、9 槽的 TextVQA 均胜 Braco，QueCC 在共同任务格为 12 胜、12 负。4 槽 QueCC 聚合保留 91.4，Braco 为 91.2，而原表单图 prefill 为 64.17 对 40.97 ms。[胜负格、协议与成本](../literature/tasks-and-baselines.md)
- **均分会掩盖细节。** Fourier 从 576 减到 144 槽，八项均分均为 64.6，TextVQA 已从 58.2 降到 54.7。36 槽时 TextVQA、POPE、SQA 分别保留 87.6%、97.8%、103.3% 的同表 dense 分数。Qwen2.5-VL 的作者 Avg 71.1→72.6 无法由展示列等权复算，保留为 `open-disagreement`。这些比例描述论文分数，逐题改对或改错需要同批预测。[Fourier v3 Table 3，p.10](https://arxiv.org/pdf/2508.06038v3#page=10) · [Table 4，p.11](https://arxiv.org/pdf/2508.06038v3#page=11) · [2,085 条任务记录](../evidence/task-budget-ledger.tsv) · [1,674 个比较格](../evidence/baseline-comparisons.csv)

## 拿到卡后的第一组观察

**24 GB 候选**先做 7B 三臂单图。显式加载 Fourier 144 权重并传 `reserve=12`，VisionZip 固定 dominant/contextual 构成后核首层实出 144。三臂同图、同问、同模板、同解码上限，记录各自实际生成的 token 数，使用独立进程。先看 POPE popular 的物体存在性与 TextVQA 的小字，再补 GQA 空间关系；单列原本正确却变错的题。**40–80 GB 候选**再做等数据、等步数、等更新模块的适配对照。**多卡候选**才进入 Braco 两阶段重训，并与 QueCC、TokenPacker 在相同槽位对打。这里给出的是 `workspace-inference` 与容量 `estimate`，所有命令 `unverified`，本轮执行 `not-run`。[第一日配置、六项评分器与开源资产](../designs/reproduction-playbook.md) · [独立审核与保留分歧](../history/decisions.md)

## 第一组复现之后的实测观察（2026-12-06，LLaVA-1.5-7B，gpu39）

以下都是同一宿主、同一 144 token 预算下的配对实测，数字与口径在 [FINDING](../history/verified-measurements-2026-12-06.md)，证据链在[诊断报告](../experiments/E003-llava-baseline-comparison/DIAGNOSTICS-REPORT-GPU39.md)与[运行报告](../experiments/E003-llava-baseline-comparison/RUN-REPORT-GPU39.md)。RefCOCO 的诊断结论只来自标准 UNC val 里抽出的 128 张图、955 条表达式；原版方法在完整标准 UNC val（10,834 条）上的分数记在 FINDING。分数都是把预测框逆补边还原到原图后的 ACC@0.5，不能与论文的绝对值互比。

- **视觉 token 的位置编号是免训练选择类方法在指代定位上的首要因素。** CDPruner 与 VisionZip 原方法在这个子集上只有 3.46% 与 3.35%，Vanilla 是 75.18%；在完整的标准 UNC val（10,834 条，同样的还原评分）上是 4.38% 与 3.89%，Vanilla 是 74.64%。只把 RoPE 位置换成各 token 在未压缩图像里的位置，CDPruner 升到 54.35%，VisionZip 升到 38%–39%；选点、特征、顺序、解码都没有动。LayerPos（arXiv:2609.23715v1，预印本）与 Nüwa（ICLR 2026）在各自协议下报告的方向相同，量值不可互比。
- **位置要由各 token 自己的原索引算出，布局铺在原范围上并不够。** 不要求 token 回到自己位置的四种布局（尾部、打乱、散布、等距）只拿回原位置增益的 16%–47%，拿回的部分集中在目标框较大的表达式上。保持先后顺序的比例缩放（RPME，本机按论文公式重建）与原位置没有可分辨的差别。`workspace-inference`：模型依赖的是各 token 位置之间的相对几何，不只是“视觉段大致落在图像范围内”；机制没有分离。
- **位置对应时 CDPruner 比 VisionZip 高 15–16 pp，上下文 token 的聚合项至多占其中一小部分。** 位置对应时 CDPruner（144 个按 DPP 选出的 patch）比 VisionZip（120 个按 CLS 注意力选出的主导 token 加 24 个合并的上下文 token）高 15–16 pp。把 24 个上下文 token 换成各自锚点的原特征后是 38.85%，对原位置的 38.01% 差 +0.84 pp（区间 −1.06 到 +2.80）：去掉聚合项没有带来可分辨的变化，一次运行的区间只给出上界（至多约 2.8 pp）。其余差距来自哪里没有分离，选点策略本身与 CLS 占用一个名额是尚未检验的候选。
- **VisionZip 的上下文 token 接近其锚点原特征的加长版。** 实测（投影之前的隐状态上，对全部 24 个上下文 token 计算）原上下文 token 与锚点原特征的余弦平均 0.973，被去掉的均值项的模是原 token 的 37%；只看发生变化的 token，余弦平均 0.968，去掉的均值项的模约为原 token 的 45%（`estimate`）。`workspace-inference`：各个 patch 的隐状态有很大的公共成分，均值项主要来自它，所以“上下文”里混进来的别处信息并不多；这与上一条相容，没有单独验证。
- **跨方法的分数差同时包含训练与表示变换。** 换回原位置后 CDPruner 仍比同一子集上的 Fourier F144、TokenPacker、MQT 低 19–26 pp；后三者各自适配过权重，两个剪枝方法复用 Vanilla。这一差距不作为复现故障来追（研究者 2026-12-06 的决定）。
- **历史 ScienceQA-IMG 数字要先对齐图像预处理口径。** LLaVA-1.5 发布时的脚本走短边缩放加中心裁剪，本机基线走补边；裁剪使 Vanilla 低 1.54 pp。本机补边比历史 66.8 高 2.66 pp，裁剪高 1.12 pp；注意力实现、题面空格、解析器与生成长度都已排除，剩余 1.12 pp 没有定位。六个臂的 ScienceQA 结果都是补边口径下相对同一个补边 Vanilla 得到的。

对本课题的含义（`workspace-inference`；IDEAS 没有据此改动）：在 LLaVA-1.5 这类宿主上，任何改变视觉序列长度的压缩都要先决定保留 token 的位置编号。保留原 patch 的方法可以零成本地取回原位置；合并或池化出来的 token 没有原位置可取，粗网格一类的输出需要另外的约定。比较不同压缩方法时应把位置处理列为显式因素，否则训练方式与位置处理的效应会混在一起。
