# 训练一个视觉 Token 打分器，能多答对多少，能省多少时间？

> 2026-12-20 · Tier 1 · Method 专项核读 · [返回总综述](LITERATURE.md) · [项目边界](../README.md)
> 本册区分打分网络、训练目标、打分结果的用途。主表为 `primary-paper`，逐篇 `partial`，核读范围见各行。跨文献解释为 `workspace-inference`。未复现实验，资源未查，执行 `not-run`，最近运行 `n/a`。

## 一页导读

**最贴近本项目原型的是 VisionSelector。** 它在 Qwen2.5-VL-7B 已有的 merger 输出上训练一个只看图像的打分器，冻结主干，硬选原始视觉行，作者给出了权重入口和分段计时。若需要让问题改变分数，先看 MVP。若要判断 RL 值不值得，再读 RLTR 和 GRIP-VLM 的同模型消融。工业侧先看 KeepAD 与 Anomaly-OV，分别解决剪枝后保留缺陷和让语言模型注意缺陷的问题。

| 直接问题 | 最能回答的原文对照 | 证据边界 |
|---|---|---|
| 最简单的 MLP 有用吗 | LearnPruner 表 6 单级 CLS → MLP，94.6% → 96.1%。第二级 MLP 与文本注意力同为 96.9% | 前一级有收益，后一级没有额外收益。该表的数字是相对全量的平均表现 |
| 冻结 MLLM，只学打分器可行吗 | VisionSelector 表 1、4，Qwen2.5-VL-7B 留 20% 时九项相对表现 94.83%。另测单图含塔 prefill 68.73 → 47.65 ms | 计时样本有 682 行视觉特征。单图生成与同件多问尚无对应计时 |
| 让答题成败指导选点，有人做过吗 | MVP 用多个 mask 的成功与失败给每格排次序，20% 档比同表 VisionZip 多 2.83 个百分点 | 多个位置一起换，成功关联不等于单格的独立贡献 |
| 直接用 RL 学排序更强吗 | RLTR 在 10% 档比监督预热高 4.9 点，比多预算监督续训高 0.5 点，比专用监督低 0.1 点。GRIP 单次塔后选择在 192 档高于监督 0.33 点 | 位置、初始策略和预算都影响收益。RL 是训练方法，可以训练 MLP 或注意力网络 |
| 工业异常检测与学习式剪枝已经相交吗 | KeepAD 在 ViT 内训练两个选择器，双层剪枝后吞吐 27.8 → 37.8 张/秒，图级 AUROC 88.8 → 86.1 | 终点是检测与像素图。Anomaly-OV 做问答但追加视觉信息，AnoPrune 真压短但免训 |

**本地最值得先查的现象。** E006 的 ST 在 VisA 微小图上漏报 447 张，435 张已经保留至少一个缺陷格。第 4 节把覆盖与读出拆开，补入 3090 的时间预算、打分头移植和外域监督的取舍。

**阅读数字时先认分母。** 下文的“保真”沿用各文用全量模型作分母的平均相对成绩，100% 表示该表的全量参照。它可能超过 100%，并不统计原本答对的每一道题是否仍答对。不同表任务与评分器不一。每图固定 K、每图平均 K、层平均 K 和分辨率相关的比例分别记录。TTFT 为到首个输出 Token 的时间，prefill 只到提示处理结束，整件还要付后续问答与复用成本。本册引用的单问结果均未核到同一件产品多问共享前缀的完整账。

## 1　网络长什么样，训练信号从哪里来

一个选择器有三个独立决策。先计算每个位置的分数，再决定留哪些行，最后决定用什么信号更新参数。例如检测头可以用缺陷标签训练，视觉排序器可以用答案交叉熵训练，强化学习也可以从蒸馏过的排序器开始。把三者拆开才能读懂论文的消融。

| 方法、版本与核读位置 | 在线打分、条件与真正缩短的位置 | 离线训练与输出预算 | 原文效果及计时口径 |
|---|---|---|---|
| [DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification](https://arxiv.org/pdf/2106.02034v2#page=4) · NeurIPS 2021，v2 pp.4–6 式 1–7、表 1 | ViT 内 MLP 拼局部与全局上下文，逐级保留原行。无文本 | Gumbel-Softmax、分类、保留率及教师约束。教师只在训练期 | DeiT-S，ImageNet，每级保留 0.7，Top-1 79.8 → 79.3，RTX 3090 B32 吞吐 1337.7 → 2062.1 图/秒。只作架构起点 |
| [Dynamic-LLaVA: Efficient Multimodal Large Language Models via Dynamic Vision-language Context Sparsification](https://arxiv.org/pdf/2412.00876v4#page=8) · ICLR 2025，v4 pp.7–8、21、24 表 1、14–15 | 第 2 层附近，视觉预测器先降到 512 维，两个 ViT 块加 512→256→128→2 的 MLP，另有输出文本预测器 | Gumbel 直通与稀疏约束，预测器和宿主续训一轮。7B 图文联合版用 8 张 A100 约 13 小时 | 表 1 只剪视觉的 7B，576 → 115，GQA 62.0 → 61.4，TextVQA 58.2 → 57.0。表 14 的 prefill 124.52 → 72.51 ms 是 **13B 且同时剪图文** |
| [LearnPruner: Rethinking Attention-based Token Pruning in Vision Language Models](https://arxiv.org/pdf/2604.23950v2#page=10) · [ICLR 2026](https://openreview.net/pdf?id=Dxb6gBJHby)，v2 pp.6–7、9–10、15 表 1、4–6 | 第一阶段塔后 0.53M MLP 做保留/丢弃二分类，配多样性名额。第二阶段在 LLM 第 12 层按问题注意力重排 | 冻结宿主，LLaVA-665K 的 10%，直通估计、答案损失和数量约束。表 1 报层平均行数 | LLaVA-1.5-7B 平均 64，表 6 单级 CLS 94.6%、单级学习 96.1%、两级 96.9%。Qwen2.5-VL-7B 平均 426/1280 时 99.3%，FastV 98.9%。同文表 1 平均 64 档，VisionZip 93.0%、VisPruner 94.3%、LearnPruner 96.9%。表 5 另测 POPE 见下 |
| [LearnPrunerV2: Learnable Progressive Token Pruning for Vision-Language Models](https://arxiv.org/pdf/2610.36986v1#page=8) · [ACM MM 2026](https://doi.org/10.1145/3767308.3836571)，v1 pp.4–6、8 式 6–12、表 1、4–6 | LLM 内多层，层专用 MLP 提取 shadow token 与图像的相关性，共享 MLP 打分。设定层预算后再顾及多样性 | 冻结宿主，LLaVA-mix665k，直通、答案与剪枝损失。输出按层缩短 | 7B 平均 64，五项消融只看隐藏态 96.6%，加相关性 97.2%，再加门控 97.8%。同分数直接 top-k 97.7%，多样性选择 97.8%，平均 32 时差距扩大至 95.3% 对 96.2%。A100 上 NeXT 的 POPE 全集 Total 3569.8 → 967.5 秒对应平均 160 |
| [VisionSelector: End-to-End Learnable Visual Token Compression for Efficient Multimodal LLMs](https://arxiv.org/pdf/2510.16598v2#page=5) · [ACM MM 2026](https://doi.org/10.1145/3767308.3835408)，v2 pp.3–7、13 图 2、表 1、4、7 | merger 后做 Q、K 投影，按每行与全图的平均点积排序。只看图，无外部专家和正常库，硬选后恢复原顺序 | 12.85M，冻结宿主，约 144K 混合图文样本一轮，答案 CE、可微 top-k 与软硬约束。固定 20% 训练，推理换比例 | Qwen2.5-VL-7B 留 30/20/10% 保真 97.20/94.83/87.75%。20% 的 DivPrune 为 86.75%，移植的 Dynamic* 为 85.51%。单图时延及代码见 §4 |
| [The Model Knows Which Tokens Matter: Automatic Token Selection via Noise Gating](https://arxiv.org/pdf/2603.07135v1#page=5) · AutoSelect，2026 预印本 v1 pp.4–6、8–9 表 3–4 | 全塔后 Transformer 编码块加线性头，不看问题。推理只留打分和硬 top-k | 冻结 VLM，约 84M 可训练参数含训练用去噪器，ImageNet 图注。低分处加噪，用下一词损失学分数 | Qwen2.5-VL-7B 剪 66.7% 时五项保真 98.3%，TextVQA 84.8 → 79.0。另测 LLaVA-1.5-7B 留 64，总 prefill 149.51 → 72.73 ms。相关稿件重复见下 |
| [Stepwise Token Selection for Efficient Multimodal Large Language Models](https://arxiv.org/pdf/2606.16067v1#page=7) · StepPrune，2026 预印本 v1 pp.4–7、9 表 1、3 | 两个 ViT 块联合编码图文，指针解码器按已选集合再挑下一行，可选择停止。塔后短前缀 | 冻结视觉塔和 LLM，训练指针、编码器、去噪器等，噪声代理损失加长度惩罚。按输入变长 | LLaVA-1.5-7B 测试平均 192 行保真 97.9%，VisionZip 固定 192 为 97.8%。平均 64 行为 94.6%，prefill 149.5 → 79.5 ms。均值相近时仍须看长尾 |

**两处容易误读的结果。** LearnPruner 表 6 从 94.6 到 96.1 按显示值差 1.5 个百分点，正文写 1.7%。表 5 中 LLaVA-1.5-7B 平均 32 的 prefill 463.2 → 201.4、Total 761.6 → 507.3，表列 2.3×、1.5×。p.10 正文将同一档写成 5.4×、2.3×，其中 5.4× 对应表中 TFLOPs。按表内分子分母引用，保留冲突。

**同组稿件去重。** [Beyond Surrogate Gradients](https://arxiv.org/pdf/2605.28051v1#page=9)（2026 预印本 v1，pp.4、8–9）和 [DiffPrune](https://arxiv.org/pdf/2608.01985v1#page=9)（2026 预印本 v1，pp.4–6、9）与 AutoSelect 第一作者相同。后两稿均使用 DiffPrune 名称。AutoSelect 与 8 月稿的 Qwen 表 3 三档本法五个分项逐一相同，LLaVA 表 4 的选择器和 LLM prefill 都是 0.69 和 41.61 ms，总数分别写 72.73 和 73.73 ms。按相关证据处理，不计作三次独立复现。三个 arXiv 编号分开保留，版本间关系未获作者确认。

## 2　用答题成败训练选择器

### 直接从正确与错误的选择集合学习

[MVP: Multi-View-Guided Token Pruning for Vision-Language Models](https://aclanthology.org/2026.emnlp-main.2066/) 已发表于 EMNLP 2026。[正式 PDF pp.4–6](https://aclanthology.org/2026.emnlp-main.2066.pdf#page=5)（印刷 47057–47059，图 4–5、式 2–6）给出了与“自己训练收益分”最接近的一套监督路径。

1. 在 LLaVA-665K 的部分问答上，用注意力、多样性、问题引导定位生成一批不同保留集合。冻结 VLM，分别作答。
2. 对每个位置，统计成功集合中有多少支持它，以及失败集合有多少选过它。按来源可靠性加权，生成软标签。训练采用排序损失和预算约束。
3. 在线仅用视觉自注意力、问题交叉注意力、SwiGLU 与线性打分头选 K 行。生成训练标签的定位模型和多次作答不进入在线流程。换问题可能换图像前缀。

[表 4、7、8，PDF pp.13–14，印刷 47066–47067](https://aclanthology.org/2026.emnlp-main.2066.pdf#page=13) 将成本和效果分开。Qwen2.5-VL-7B 动态分辨率留 20%，五项保真 91.74%，VisionZip 88.91%。TextVQA 全量 77.70、VisionZip 58.26、MVP 64.00。留 30% 时 GQA 上 VisionZip 58.72 略高于 MVP 58.40。单 RTX PRO 6000 的 MME 推理总时，全量、VisPruner、MVP 分别为 281.10、233.04、211.81 秒，平均行数 867.59、173.52、173.85，作者列每例 118.41、98.16、89.22 ms。构造监督花 20.7 GPU 小时，其中问题定位 12.0、判题 6.4，其余 2.3。该数只含数据构造。

**对原有判断的修正。** 已有工作直接用多组选择后的真实对错监督排序。一个成功集合可能同时保留细线和边界，MVP 统计两者在成功集合中的共现。固定其他位置只交换一格的损失差，还要额外控制换出的那一格。二者的差别本身不足以判定新颖性。

### 强化学习的净收益取决于拿谁作对照

[Text-Residual Visual Token Pruning for Efficient Vision-Language Models via Reinforcement Learning](https://arxiv.org/pdf/2612.10406v1#page=3)（RLTR，2026 预印本 v1，PDF pp.3–5 图 2、式 13–15、表 1）冻结宿主。三块网络以视觉自注意力提供初始排序，把问题交叉注意力作为残差。训练时从打分中采样排序，同一顺序的前 40%、30%、20%、10% 构成嵌套选择。冻结 VLM 对标准答案的归一化对数似然给出奖励，按组内相对表现优化排序。推理直接选指定预算，无需重复试答。Qwen3-VL-2B 的选择器 75.5M，LLaVA-1.5-7B 为 324.6M。监督预热用 19,978 个样本一轮，RL 在随机 10% 子集上每例采 20 个排序，每个排序评四档。

[PDF pp.6–7 图 4、表 2–4](https://arxiv.org/pdf/2612.10406v1#page=6) 给了两种不同的参照。下表均为同篇 Qwen3-VL-2B，不跨论文拼数。差值按表内显示值相减，单位是保真百分点。

| 训练对照 | 留 10% | 留 20% | 留 30% |
|---|---:|---:|---:|
| 图 4 及 p.7 正文，监督初始化后继续 RL 相对仅初始化的增量 | +4.9 | +4.4 | +2.1 |
| 表 4，多预算监督续训 Multi SFT | 87.9% | 92.3% | 94.9% |
| 表 4，多预算 Trajectory RL | 88.4% | 92.4% | 95.1% |
| RL 相对 Multi SFT 的增量 | **+0.5** | **+0.1** | **+0.2** |

从头训练 RL 低于监督初始化。若只关心固定 10% 档，专门训练的 Single SFT 是 88.5%，略高于共用策略的 88.4%。在训练未直接覆盖的 15% 档，Trajectory RL 对 Multi SFT 是 90.3% 对 88.4%。表 4 中 Trajectory RL 和 Multi SFT 用时列分别给 2.5 h 和 4.4 h，正文扣除共用预热写约 2 h 和 4 h。训练材料暴露与计算量也有差异。Qwen 20% 档，单 H20、BF16、B1，RLTR 首 Token 46.7 ms，VisionZip 44.3 ms，SparseVLM 59.0 ms。表 2 无全量行，也没有最后一个输出的耗时。

| 其他 RL 方法 | 学习目标及推理路径 | 可核比较 |
|---|---|---|
| [GRIP-VLM: Group-Relative Importance Pruning for Efficient Vision-Language Models](https://arxiv.org/pdf/2605.13375v1#page=10) · 2026 预印本 v1，PDF pp.8–10、18（印刷 5–7、15），§4、表 1、4 | 局部特征、全局冗余与预算经 FiLM 调制。蒸馏预热后 GRPO，每例 16 个样本，封闭题按答对奖励，开放题按相对损失，超预算受罚。只训 scorer。Encoder 版塔后、投影前剪一次，Decoder 版在语言第 3/7/16 层逐次剪 | LLaVA-1.5-7B，Encoder 监督 → RL 在 192 档 98.14 → 98.47，VisPruner 98.15、VisionZip 98.52。在 64 档 93.77 → 94.14，VisPruner 93.98。Decoder 的等效 128 档 96.68 → 98.22，64 档 RL 仅 90.71。GQA 表 4 TTFT 标秒，全量 64.60、64 档 Encoder RL 36.40，分母未核清，不转成每图毫秒 |
| [TOP-RL: Task-Optimized Progressive Token Pruning with Reinforcement Learning for Large Vision Language Models](https://doi.org/10.1609/aaai.v40i18.38614) · AAAI 2026，[正式 PDF pp.4、6–7](https://ojs.aaai.org/index.php/AAAI/article/download/38614/42576#page=7)（印刷 15827、15829–15830）表 1、3 | 冻结宿主，PPO 学逐层二值掩码，任务得分与保留率共同给奖励。早层仍处理长序列 | LLaVA-1.5-7B 平均 192，保真 97.6%，VisionZip 94.3%。另测 LLaVA-NeXT-7B 的 POPE，平均 320，Full、VisionZip、TOP-RL 的 F1 分别 91.6、86.4、87.2，整套用时分别 28 分 21 秒、13 分 27 秒、14 分 48 秒。正式 PDF 经独立核读，二次直连失败 |
| [Language-Guided Token Compression with Reinforcement Learning in Large Vision-Language Models](https://arxiv.org/pdf/2603.13394v1#page=13) · TPRL，2026 预印本 v1 pp.8–13，表 1、4、5、8 | 自编码器压缩状态，以 50K 条 VisPruner 轨迹模仿初始化，注意力加 MLP 的策略用 PPO 权衡任务与效率，另有 LLM 适配 | LLaVA-1.5-7B 层平均 192，表 8 全局 MLP → 注意力加 MLP，VQAv2 相对值 87.4 → 99.6，POPE 89.3 → 99.7。表 5 冻结/微调宿主的 POPE 为 98.6/99.7。表 4 Full、SparseVLM、本法报 57.8、26.0、26.7 ms，边界未完全核清。缺等容量证明，不据此给网络结构作普遍排名 |

### 框监督能否帮助早剪

[Glance, then Select: Evidence-Tempered Visual Token Selection for Extremely Compressed Multimodal LLMs](https://arxiv.org/pdf/2611.20006v1#page=4)（Glance-ETD，2026 预印本 v1，pp.4–6 图 2、式 2、表 1）有两套训练。交叉注意力加 MLP 的 1.9M scorer 用 TextOCR 和 Visual-CoT 方框覆盖率作列表监督，读取问题和视觉特征。宿主适配用全量教师做在线策略自蒸馏。推理先在粗网格挑 25% 区域看高清，再用分数调制多样性选点。无在线教师。

- 在 Qwen3.5-4B 严格逐图保留 5% 下，14 项保真，冻结宿主 DivPrune 71.3%、ETD 82.0%。相同自蒸馏训练配方、完整视觉编码时换选择器，85.6±0.2% → 90.5±0.4%，加入 Glance 为 91.6±0.3%。适配三行为三个种子的均值和标准差。
- [p.26 表 S14–S15](https://arxiv.org/pdf/2611.20006v1#page=26)，A800 BF16、B1、30 问中位数。HR-4K 全量、完整视觉编码加 ETD、Glance-ETD 的端到端分别为 4329、3658、1588 ms。TextVQA 上完整 Glance-ETD 的 TTFT 与端到端加速比分别为 0.89×、0.96×，都慢于全量。4K 的 2.73× 同时包含减少视觉编码的收益。

## 3　工业检测、视觉剪枝和多模态问答在哪里相交

### 最直接的交集是 KeepAD

[Keep the Needle, Prune the Haystack: Defect-Preserving Token Pruning for Efficient Zero-Shot Anomaly Detection](https://arxiv.org/pdf/2608.03681v3#page=3)（KeepAD，2026 预印本 v3）。[版本史](https://arxiv.org/abs/2608.03681)有 v2 撤回记录，本节使用 8 月 9 日 v3。PDF pp.3–4、12，图 3 与附录 A.6。先在冻结 CLIP ViT 上训练检测头，再冻结检测器，训练两个共约 1.97M 参数的选择器 10 轮。第 8 层用学习的投影在局部保底并补选，第 12 层结合异常原型响应和学习门控，动态决定保留哪些块。训练有任务、预算、缺陷掩码和稠密教师约束。在线硬剪，按原坐标恢复稠密异常图，无语言生成。

[表 11，PDF p.14](https://arxiv.org/pdf/2608.03681v3#page=14) 的 MVTec AD → VisA 同宿主对照。RTX 5090，518²，B1，FP32，仅前向，预热 20 次、五次测量取中位数。保留率为末段剩余比例。

| 计算路径 | 末段保留 | 图级 AUROC | 像素 AUROC | 图/秒 |
|---|---:|---:|---:|---:|
| Dense-24 | 100% | 88.8 | 95.8 | 27.8 |
| 只剪第 8 层，L21 早退 | 30% | 84.7 | 95.1 | 38.4 |
| 只剪第 12 层，L21 早退 | 57% | 86.1 | 95.4 | 32.8 |
| 第 8 和 12 层都剪，无早退 | 约 14% | 86.1 | 94.3 | 37.8 |
| 双层剪枝再早退 | 约 14% | 86.1 | 94.3 | 41.1 |

按显示值相除，双层剪枝约 1.36×，连同早退约 1.48×。两条单层路径均含 L21 早退，不能把 38.4 和 37.8 的差值归给第二个选择器。附录 D 的受控吞吐默认每迁移方向固定 100 图，质量用完整测试集。表 6 的简写容易混淆单层和整套配置，拆分采用表 11。**[表 15，PDF p.17](https://arxiv.org/pdf/2608.03681v3#page=17) 还直接比较了训练 scorer 时要不要教师。** 同方向去掉教师 → 加回教师，实际保留率 14.6% → 14.3%，缺陷 Token 保留率 40.39% → 56.12%，缺陷 Token 全漏率 6.92% → 0.42%，图级 AUROC 83.4 → 86.1，像素 AUROC 94.4 → 94.3。蒸馏有助于这个选择器保存缺陷证据，像素指标没有同步提高。

这项研究第二阶段使用源域 test split，再测试另一目标域。其跨域结果按原协议阅读。若采用本项目 [MMAD 修订主轨规则](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/LEADERBOARD.md#main-track-rules)，MMAD 和四个母库均须从训练、蒸馏、校准与选型中排除。不能直接复用该训练配置申报主轨。

### 工业打分、增强和真正剪短的区别

| 论文与一手定位 | 得分最终改变了什么 | 结果和边界 |
|---|---|---|
| [SimpleNet: A Simple Network for Image Anomaly Detection and Localization](https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.pdf#page=4) · CVPR 2023 正式版，PDF pp.1、4–6（印刷 20402、20405–20407），§3.4、图 2、表 1 | 冻结特征提取器，适配局部特征，用高斯扰动合成异常。线性层、BN、LeakyReLU、线性层判别每个位置，取最异常处作图级判断。推理无正常库，输出异常图 | MVTec AD 图/像素 AUROC，PatchCore 99.1/98.1，SimpleNet 99.6/98.1。作者报 3080 Ti 上 77 FPS。可学逐格分，但没有做语言模型选点 |
| [SuperSimpleNet: Unifying Unsupervised and Supervised Learning for Fast and Reliable Surface Defect Detection](https://arxiv.org/pdf/2408.03143v2#page=11) · ICPR 2024，v2 pp.5–8、11、19–20 图 3、表 2、6 | 用 Perlin 区域扰动和可用的真实缺陷掩码训练分割头。独立分类头读取特征和异常图，输出整图分数。无语言端 | KSDD2 有监督，表内 SimpleNet → SuperSimpleNet，检测 AP 93.5 → 97.4，定位 AP 75.9 → 82.1。系统变化还包括合成策略和检测头。表 6 单独报 V100S 推理时间 9.3 ms、吞吐 268.8 张/秒，两列按原定义保留 |
| [Towards Zero-Shot Anomaly Detection and Reasoning with Multimodal Large Language Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Xu_Towards_Zero-Shot_Anomaly_Detection_and_Reasoning_with_Multimodal_Large_Language_CVPR_2025_paper.pdf#page=4) · Anomaly-OV，CVPR 2025 正式版，PDF pp.4–6、8（印刷 20373–20375、20377），式 3–10、表 4 | 两个 MLP 产生正常与异常描述，四层特征形成可疑度图。加权池化再用 Q-Former 聚合。先以图级 balanced BCE 训练专家，再适配投影和语言模型。生成时**保留原视觉行，追加可疑区域摘要与提示** | VisA-D&R，同数据微调的 LLaVA-OV-0.5B* → Anomaly-OV-0.5B，检测准确率 0.71 → 0.79，F1 0.76 → 0.82。表中比较整套专家增强，未核到其缩短总输入的速度收益 |
| [IADGPT: Unified LVLM for Few-Shot Industrial Anomaly Detection, Localization, and Reasoning via In-Context Learning](https://arxiv.org/pdf/2508.10681v1#page=11) · 2025 预印本 v1，pp.5、11 式 7–8、表 4 | 工业训练过的 Qwen2.5-VL-7B。以第一张正常图为锚，固定余弦规则压其余正常参考，首图和待检图全留 | VisA 4-shot，后三图各留 20%，合计参考行减少 60%，图/像素 AUC 93.5/97.5 → 93.4/97.4。此表无时间对照，选择规则本身无学习头 |
| [AnoPrune: Training-Free Normality-Guided Token Pruning for Industrial Anomaly QA](https://arxiv.org/pdf/2612.05432v1#page=5) · 2026 预印本 v1，pp.5–6、17 表 1、附 C.3 | Qwen2.5-VL-7B，提示用一张正常图，另有正常库，按差异和正常性选行，可再加位置句。完整视觉塔，免训 | MMAD 五题型，2432 → 平均 327 行。Full、无位置句、带位置句的均分 66.41、67.33、68.93，定位 61.31、61.26、70.75。RTX A6000 预处理后至答案 logits 中位 690、422、422 ms。正文给差异计算和选择约 33 ms。定位大增主要出现在加位置句后 |

**交集的边界。** 工业异常分、训练式视觉剪枝、MLLM 工业问答都已有实证。要找“训练逐格 scorer，压短待检图，直接测工业 MLLM 多任务问答及同条件耗时”，本轮核读中尚未确认一篇同时提供这四项的论文。该结论限本次检索。另一相邻方法 [VMAD 作者稿 v2 §VI 表 IV](https://arxiv.org/html/2409.20146v2#S6) 训练局部聚合投影器，用低分查询读取高清特征，属于重采样，未计入硬选择器。其[期刊勘误](https://doi.org/10.1109/TASE.2026.3685023)正文未核，本册不使用其结果作排名。

## 4　哪些结果可以接到本项目

### VisionSelector 的单图时间账

[原文 p.7 表 4](https://arxiv.org/pdf/2510.16598v2#page=7) 为同一张图、单 A800、CUDA events 100 次均值。682 行视觉加 27 行文本，压缩后 136 行视觉加 27 行文本。

| 分段，ms | Full | 20% |
|---|---:|---:|
| ViT 与 merger | 26.55 | 26.42 |
| 打分 | — | 0.14 |
| 硬选点 | — | 0.09 |
| LLM prefill | 42.18 | 21.01 |
| 含塔 prefill 合计 | 68.73 | 47.65 |

**项目解释。** [E006 分段报告第 36 行起](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/REPORT.md) 的 `local-measurement` 是 3090 上 672²、B1、576 → 192，语言侧省 68.0 ms，路由花 128.6 ms，搬库和检索占 87.9%。VisionSelector 在机制上可以去掉这两项。它仍支付完整视觉塔，且自身表 1 在 20% 档的 ChartQA 由 83.40 降至 68.84。表 4 的 0.23 ms 不能直接挪入 E006 的时间账。若要复用视觉前缀，目前最贴合原项目问题的是这种只看图的打分器。MVP、RLTR 换问时可能改变被选集合，比较时要计入重建前缀的时间。

### 先看本地漏报发生在哪一步

**在 E006 已测的有库方案里，最容易量化的缺陷全漏率已接近零，报警仍有很大改进空间。** 下表取 [E006 覆盖原表](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/results/mechanisms/coverage.csv) 的 VisA、micro、192 行，配合[报警原表](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/results/mechanisms/localization_to_alarm.csv)与[报告 §5](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/REPORT.md)核对。均为同一批 722 张掩码面积小于原图 0.25% 的异常图，576 留 192。命中指保留至少一个与掩码相交的格，选全指保留所有相交格。报警按各臂原校准判定，已见样本，单图二元任务（`local-measurement`）。

| 选点 | 零命中图 | 选全图 | 选全仍漏报 | 全部漏报中已命中至少一格 | 实际检出 |
|---|---:|---:|---:|---:|---:|
| ST | 13 | 284 | 131 | 435 / 447 | 275 |
| AN16 | 4 | 482 | 270 | 442 / 445 | 277 |
| AP192 | 4 | 453 | 235 | 420 / 423 | 299 |
| DINO192 | 0 | 554 | 311 | 437 / 437 | 285 |

ST 的漏报中 **97.3% 已命中**。只修复零命中且维持其余预测，能救回的只有 12 张，另 1 张零命中已报警。AN16 与 AP192 的零命中数相同，前者选全多 29 张，检出却少 22 张。这里比较的是计数，具体图像、上下文与校准可不同。这个结果约束了训练目标，尚不能判断新无库打分器的全漏率。先在新路径重算，再决定该优化哪一步。

**最有区分力的小对照**（`workspace-inference`）。在有掩码的外域留出集，先分开 Full 也错、压缩后才错和压缩后反而答对的图。对压缩才错的图固定 192 行、问题、位置与读出规则。漏选时等量换回缺陷格，与换回同数无关格相比。已经选全时锁住缺陷格，分别补周边正常纹理、远处同类部件或随机背景，换出同一批非目标格。加入同批正常图的匹配替换检查误报。真值只用于这项诊断，另报全体双向转移。若只补上下文才有效，就让打分器学缺陷与参照的组合。若 Full 在 672² 也错，优先用更高分辨率 Full 复查可辨性。

### 原分辨率下，先查路由比简单动作多做对什么

已归档的 [E007 §1](../../industrial-visual-routing/experiments/E007-native-resolution-routing/results/REPORT.md) 和 [E008 摘要与计时表](../../industrial-visual-routing/experiments/E008-native-compression-ratios/results/REPORT.md)（[源提交 90b95d2](https://github.com/Westlife-Engineering/VTC-Research/commit/90b95d25b5bfc282080299dcdbd16354c1fedc32)，`local-measurement`）补充了两条约束。

- **强压缩时，先和简单动作比。** VisA 原分辨率保留 1/4，P61-160510 与 AP192 微小检出 364 对 332，差 +32，配对区间 [+5, +58]。留 1/12 时为 369 对 361，差 +8，区间 [−14, +44]，同期 Full 为 309。AP192 是动作名，实际各留 468–486、156–162 行。MVTec AD 留 1/4 时 P61 相对 Full 多误报 14 张 [+1, +24]。这些已见样本支持在外域对比两种预算下学习路由的额外价值。区间含零的比较尚不能判定等效。另设无库对照，避免把有库的收益算给打分网络。
- **高分辨率并未消除视觉塔成本。** E007 的 3090 已分配显存峰值 22.07 GiB。E008 的 VisA 视觉塔约 1.30 秒/图，主通道十动作平均语言读出从留 1/8 的 88 ms 降至留 1/12 的 68 ms。继续减行只在此分段再省约 20 ms。两档的线上路由和整件墙钟还需重测。优先单图、单卡、分步取特征，原分辨率对比可沿用已测档位。若目标是进一步降低总耗时，比较塔前缩图与完整过塔后选点，保留同等末端行数和直接测时两种对照。

### 怎样把五条文献判断用到 3090 上

1. **固定预算先用监督。** [RLTR 表 4，PDF p.6](https://arxiv.org/pdf/2612.10406v1#page=6) 在 10%、20%、30% 的专用 Single SFT 为 88.5、92.4、95.4，统一 Trajectory RL 为 88.4、92.4、95.1。未直接训练的 15% 档，统一 RL 又比 Multi SFT 高 1.9 点。表中统一 RL 用时 2.5 h，Multi SFT 4.4 h。当前只需一个固定预算，先省去多次采样与宿主评分。跨预算泛化成为目标时再考虑 RL。该表无法算出通用的收益保留比例或 3090 显存倍数。
2. **把教师拆开测。** [KeepAD 附录 A、B，PDF p.12](https://arxiv.org/pdf/2608.03681v3#page=12) 从同图未剪的第 12 层取异常响应，对高对比局部块监督第 8 层选择。表 15 反向 VisA → MVTec AD 加回教师也把全漏率从 4.29% 降至 0.95%。两方向均支持测试稠密教师。其全漏率按异常图统计，37×37 网格、任一异常像素即算相交。迁到 24×24、微小子集、留三分之一时须重算。VisionSelector 的 ChartQA 退化只提供排查细节损失的线索。AnoPrune 的位置句应在相同选集上开关，另给 Full 同样提示。
3. **特权参考单独验证。** [ADOPD v2 表 2，PDF p.5](https://arxiv.org/pdf/2608.09789v2#page=5) 的无参考 OPD、带参考 OPD、带校准 ADOPD 均分分别为 74.95、75.18、77.28。最大一步在引入错配对照与校准之后。它监督生成序列，KeepAD 监督空间保留。可先缓存冻结特征，独立训练同一个小 MLP，比较掩码监督、再加同图稠密教师、再加同件正常参照差异。最后一组再用错配正常件替换，检查收益是否来自配对。先看未见品类上的覆盖、报警和误拒，再让冻结 7B 评估入围选集。训练头时无需把 7B 反向图或 32B 教师同时放进显存。
4. **先算整条路由，再算整件。** [E001 草案](../experiments/E001-lightweight-routing/PLAN.md)用[独立同步分段均值](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/results/ledger.csv)估算，若其余段不动、路由耗时为零，最多省下 68.04 / 447.16 ≈ 15.2% 的判分时间，目标降 10% 则留给整条路由约 23.32 ms（`estimate`）。计入取特征、打分、排序、收紧和位置处理。1 ms 仅作分项观察。旧主测的[完整生成、判分中位数和显存](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/REPORT.md)另计。3090 单卡 B1 的 Full / P61 峰值 allocated 为 15.90 / 17.07 GiB，支持优先试同宿主推理。该新头的训练、双图共享、原分辨率在线路由及 7B 反传均未实测。
5. **共享取决于前缀内容。** 对 [E004](../experiments/E004-shared-prefix/PLAN.md)，固定工单可让路由器一次读全部允许提前知道的检查项。未知追问可固定一份视觉核心，在允许的输入顺序下逐问追加少量新行。逐问重选也可复用塔特征，KV 只能直接复用到首个分歧之前。任何路径都先核同一输入、位置、掩码和共享前后的 logits。若两臂均共享，整件节省等于一次准备时间差加各问分支时间差之和。问得更多可能稀释一次性收益。比较共享 Full、共享短前缀和逐问选点时统一计入缓存复制、重建和生成。

### 两个会改变先导做法的公开文件细节

- **VisionSelector 可以先查单独移植打分头。** [7B 发布目录](https://huggingface.co/JulietChoo/VisionSelector-Qwen2.5-VL-7B/tree/14fcfd71d53b56024efe0d4caf8f261c77ab1dd3)是 16.6 GB 整模。[权重索引](https://huggingface.co/JulietChoo/VisionSelector-Qwen2.5-VL-7B/blob/14fcfd71d53b56024efe0d4caf8f261c77ab1dd3/model.safetensors.index.json)显示 `visual.importance_scorer` 的 Q/K 两个权重和两个偏置全在第一分片。沿用 [E006 宿主](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/PLAN.md)前先核特征、预处理、权重加载和原坐标。单移植列为适配对照。由[论文式 18，PDF p.13](https://arxiv.org/pdf/2510.16598v2#page=13)和下方源码可推得，每行分数为 $q_i^\top \bar{k}/\sqrt{d}$。可先求平均键，省去显式两两矩阵。双图合算会让查询分受参考图影响，改成逐图均值会改变算法。先对齐官方路径，再分别测试跳过软分支和改变求和顺序，核对边界并列、实际入选索引、logits 和完整耗时。
- **ADOPD-6K 的正常图也有框。** [论文附录 B，PDF p.11](https://arxiv.org/pdf/2608.09789v2#page=11)用同实物、同视角的正常与异常图，正常查询也沿用对应裁框。[数据卡与目录](https://huggingface.co/datasets/withstaticTai/ADOPD-Dataset-6K/tree/aba89dde8ce22ab68c65867b7038b9ff101d4b03)及 [train.jsonl](https://huggingface.co/datasets/withstaticTai/ADOPD-Dataset-6K/blob/aba89dde8ce22ab68c65867b7038b9ff101d4b03/train.jsonl) 头部抽查，记录 10 的来源是 woodstick/OK，仍有 bboxes。先按原图状态和工件身份校验，正常对应框可作困难负例。像素监督须回查原掩码，带红框教师裁图只用于教师。按工件隔离视角和衍生问答，再按品类留出。抽查字段未见标准答案，直接训练答案交叉熵还需可靠标签。两套发布元数据均于 2026-12-20 核对，未下载权重或图像包。

**评测边界。** 依据 [MMAD 修订主轨](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/LEADERBOARD.md#main-track-rules)，外域开发前核查所有组件的数据来源，冻结后再测四源七任务。主轨使用一张默认参考，可让打分头只读查询图，宿主仍看参考图。整套零参考另报。旧 VisA 回放只描述已见样本，保留其探索性标记。把四项组合起来仍需提出可验证的方法贡献。

### 核查公开代码后，哪些复现条件还缺

以下为 2026-12-20 静态核对。代码 `core-path-verified` 只适用于列明符号，未加载模型、未验证论文数字。权重核对止于发布文件与索引，未验证本地可用性。

- **VisionSelector** · `core-path-verified` · [JulietChoo/VisionSelector @ 0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1](https://github.com/JulietChoo/VisionSelector/tree/0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1)。[TransformerScorer.forward](https://github.com/JulietChoo/VisionSelector/blob/0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1/qwen-evaluation/token_compression/selector_scorer.py#L34-L55) 确实显式构造 QK 全矩阵并取行均值，未做 softmax。[视觉 forward](https://github.com/JulietChoo/VisionSelector/blob/0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1/qwen-evaluation/token_compression/selector_model.py#L179-L194) 在 merger、恢复顺序后硬取最高分，按原序重排。第 190 行还计算 last_combined_scores，走 [TopK 与 _find_ts 的 64 次二分](https://github.com/JulietChoo/VisionSelector/blob/0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1/qwen-evaluation/token_compression/selector_model.py#L56-L92)。表 4 计时是否执行此分支待核。该段按展平总行数取预算，双图分别 192 还需另核。README 链到 [7B 权重](https://huggingface.co/JulietChoo/VisionSelector-Qwen2.5-VL-7B) 等，7B 分片索引见上文。
- **RLTR** · `core-path-verified` · [JHW5981/RLTR @ ee2d1df90463484bf7f8b8f2ccc264a6c7a1a425](https://github.com/JHW5981/RLTR/tree/ee2d1df90463484bf7f8b8f2ccc264a6c7a1a425)。[VisionTokenPruningAdaptor](https://github.com/JHW5981/RLTR/blob/ee2d1df90463484bf7f8b8f2ccc264a6c7a1a425/src/models/rltrqwen3_vl/modeling_rltrqwen3_vl.py#L967-L1148) 的采样路径把 top-k 索引按位置排序后交给 _plackett_luce_log_prob，该函数文档要求按扰动后分数降序。两种顺序可能不同。[训练器](https://github.com/JHW5981/RLTR/blob/ee2d1df90463484bf7f8b8f2ccc264a6c7a1a425/src/open_r1/grpo_trainer.py#L720-L859) 的 _generate_and_score_completions_pruning_adaptor 使用 keep_ratio 并对生成文本计奖。[MME demo](https://github.com/JHW5981/RLTR/blob/ee2d1df90463484bf7f8b8f2ccc264a6c7a1a425/recipes/RLTR_Qwen3VL_2B/grpo/config_demo_mme.yaml#L9) 设 0.2、10 个生成、rltr_match。此路径与论文的有序前缀、四预算、标准答案似然尚未对齐。未确认完整配置和权重。
- **MVP** · `docs-browsed` · [正式发表后更新的 README，92a2062e359530837ced04a730a90f860fd26e2b](https://github.com/Chenxi-CCW/MVP/blob/92a2062e359530837ced04a730a90f860fd26e2b/README.md#L17-L35) 列出离线 Qwen3-VL 与 SAM3，公开实现于投影前筛选，评测面向 LLaVA-1.5 单图 24×24，多图会退回原模型，未随仓库附带 checkpoint。Qwen 表需另核实现。
- **其余代码** · `docs-browsed`。[KeepAD](https://github.com/7HHHHH/KeepAD/tree/e980fcc82aa5362c627d72ebb94b367ad56c2c21) 标待发布，[AutoSelect](https://github.com/MedHK23/AutoSelect/tree/808590c57649650b751d50345f7508260765a3ab) 仅标题，[Glance-ETD](https://github.com/yxwang1215/Glance-ETD/tree/2bca81342daa3145db2b5848dcd156a1a598b198) 给训练步骤、未附权重。[Dynamic-LLaVA](https://github.com/Osilly/dynamic_llava/tree/c29249799b43a5ad1c30ec940332092582ea3e91) 有权重链接。[DynamicViT](https://github.com/raoyongming/DynamicViT/tree/1322e626d1e9eca18cc150569908fb4af29e15f7)、[TPRL](https://github.com/MagicVicCoder/TPRL/tree/6617257f9afff5879b0d4849ed86febd0aefd641)、[SimpleNet](https://github.com/DonaldRR/SimpleNet/tree/351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b)、[SuperSimpleNet](https://github.com/blaz-r/SuperSimpleNet/tree/5efb1170899ea7afca176f93a4835dd4d29008a2)、[Anomaly-OV](https://github.com/honda-research-institute/Anomaly-OneVision/tree/d85bec0eefdbd31be15ddbec2acc035ca96687cb) 有项目说明，权重未逐个核。其他条目本轮代码、权重均为 `unchecked`。

## 5　检索范围和保留的判断

2026-12-20 聚焦补检。先查[跨课题索引](../../../../knowledge/research-reuse.md)和只读 MLLM 的 Visual-Token-Compression、Compression-Information-and-Utilization、四会 status，沿用训练暴露和同预算核查。四组近期检索限定 2026-06-19 之后的 arXiv，关键词为 visual token pruning + reinforcement learning、learned token selector + MLP、industrial anomaly detection + learned patch selection、industrial anomaly QA + token compression。再向前追 DynamicViT 及 2023–2025 工作，交叉查 OpenReview、会议正式论文、ACL Anthology、Semantic Scholar 网页线索、作者仓库和版本史。以正文、表格及官方实现作证。预印本年按本文所读版本记录，未推定投稿去向。

优先纳入训练后会改变区域得分或视觉保留集合的论文。工业侧另收直接输出异常图的监督头，以及能解释“谁在训练、哪里真的变短”的近邻。只给最终回答做 RL、只决定总预算、只用现成注意力排序的工作不算直接证据。预算以外还要区分动作，例如 [GapSight v2，2026 预印本 pp.3–4 表 1](https://arxiv.org/pdf/2608.21762v2#page=4) 用答案损失改善训练补框，在 InternVL2.5-8B 上均分 52.25 → 64.29，视觉行均值也从 256 → 391，不能回答固定 192 行内怎样替换。

**本轮结论。** 学 MLP、学问句条件排序、用成功与失败构造选点监督、用 RL 学保留策略、让工业检测器在视觉塔内学剪枝，都有直接先例。现有证据支持把这些方法列为对照。它们在多个工件批次上能否同时降低整件时间、保住违规位置和正常误拒，还要看同一宿主和负载下的结果。本册结束于文献核读，原有候选排名和三份实验草案维持原状。
