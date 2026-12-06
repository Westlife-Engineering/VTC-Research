# 谁已经能在高分页上少算，谁能在一个位置里多看？

## 一页读完

**局部高清编码、划分可变大小的格子、保持稀疏坐标、把多个特征写回一个位置，都已有先例。** 仍可检验的工作点是将一次高清取样用于两种不同支出。同一位置上“6”和“8”难辨时，可以用细笔画改写一个向量；同格包含两行数字时，可以把不同位置交给语言模型分别匹配。它们在自然页面出现的比例、是否分别救回不同题、节约的语言时间够不够支付视觉前端，都是开放问题。

后续定向查重找到两个更接近的实现。VisionWeave 已在同一个高清块上选择一行或四行；Foveated Compression 已固定全页预算，交换各区域得到的高清位置。因而本路要测的是提早省下局部编码、同时按任务分配语言位置后带来的前沿变化。正文逐项区分视觉计算、语言位置与问题条件，能力判断为 `workspace-inference`。Phase 1 来源查阅于 2026-12-01 至 02，所列章节为实际核查范围。[完整近邻比较](02-METHODS-AND-VERDICT.md)

## 高分编码与独立位置

| 工作、身份与实读范围 | 已覆盖的机制和证据 | 本题还需控制什么 |
|---|---|---|
| Vision Transformers With Mixed-Resolution Tokenization，CVPR Workshops 2023 正式版，PDF pp.3–6，§3、Alg.1、Eq.1 | 递归将一个方块拆四份。比较像素模糊误差、语义特征误差、知道类别的 Grad-CAM oracle，已指出高频背景会误导分块。`primary-paper / partial` | 图像分类中的预言机知道类别；本题另须测保留原位置的内容动作，以及盲分的自然错漏。[CVF 全文](https://openaccess.thecvf.com/content/CVPR2023W/ECV/papers/Ronen_Vision_Transformers_With_Mixed-Resolution_Tokenization_CVPRW_2023_paper.pdf#page=3) |
| Scaling Vision Pre-Training to 4K Resolution (PS3)，CVPR 2025 正式版，PDF pp.3–4，§2.2、Fig.3 | 低分语义与轻量高分特征预测相关性，按尺度选 patch；选中行加入位置和尺度嵌入，访问低清 KV。`primary-paper / partial` | “语义选块后只算局部高清”已有先例。需与同框、同底座的两种读出比较。[CVF 全文](https://openaccess.thecvf.com/content/CVPR2025/papers/Shi_Scaling_Vision_Pre-Training_to_4K_Resolution_CVPR_2025_paper.pdf#page=3) |
| AQuaUI，2026 预印本 2605.19260v1，§3.2、App.A.5.1–2 | 在 Qwen3-VL 的 pre-ViT 路径按四叉树选代表、打包补齐、依原网格插值绝对位置、重建两端旋转坐标。Qwen2-VL 默认路径在塔后。`primary-paper / partial` | 方差选块应使用同原图、相同预处理边界，且要统计 padding；截图结果与文档 QA 分列。[作者稿附录](https://arxiv.org/html/2605.19260v1#A1.SS5) |

## 只读继承的比较锚点

继承范围包括 F2Net、CoVisco、FastVLM、RUTA、LookZoom 及方向 1 淘汰的“能量判误停再回看”。它们分别约束多尺度融合、塔内稀疏、可学习预算和局部再编码。单独回查的近邻与训练数字见下文。链接到原记录的陈述在本轮按 `secondary-relay` 使用。[路线 3 V2 增量台账](../../fourier-channel-space-asymmetric/literature/01-DELTA-LANDSCAPE-V2.md) · [粗到细方向的归档裁决](../../../archive/coarse-to-fine-feature-expansion/IDEAS.md)

| 继承项 | 与本题直接相关的边界 |
|---|---|
| Rescuing Your Pruning，2610.33688v1，PDF p.10 Table 3 | Qwen2.5-7B 原生 E+P / LLM / TTFT 为 121.08 / 85.10 / 213.06 ms；只在 projector 保留 10% 的 TTFT 为 154.54 ms，联合 E70+P10 为 138.61 ms。1,605,632 是像素上限，A100、B1、SDPA、单 token；不能把联合臂加速归给仅剪投影。[原表](https://arxiv.org/pdf/2610.33688v1#page=10) |
| PixelPrune，2604.00886v1，PDF pp.8–9 Table 4、App.E | 利用像素级冗余并保留原坐标。多页 B1 成绩包括 selector、视觉编码与后续语言开销，单页密集 OCR 的实际时延仍需单列。[原表](https://arxiv.org/pdf/2604.00886v1#page=9) |
| DVSP，2611.11058v1，§III、§IV-B、App.D | 软虚拟槽训练后投影成硬的可变长四叉叶，注意力质量守恒，并与熵驱动多尺度比较。COCO 检测和分类的骨干时延限制可外推范围。[作者全文](https://arxiv.org/html/2611.11058v1#S3) |

## 两个最接近的实现

**APT 在视觉入口已经可以把一个大格里的高清子块编码进同一行。** 熵四叉树决定区域尺度；对大 patch，缩小版的 embedding 加上由原尺寸子 patch 经卷积及零初始化 MLP 算出的残差。小 patch 则各占一行。它把内容打包与细格并置在同一张图上。与它竞争的关键是让**同一个候选格**在原槽补内容和支付额外语言位置之间选择，再测它比“粗格一律补、复杂格一律拆”多救回多少题。`primary-paper / partial`。[APT，ICLR 2026 正式 PDF pp.3–5，§§3.1–3.2、Fig.3](https://openreview.net/pdf?id=SzoowJtd14#page=4)

**Select and Compensate 已明确区分“留下哪些地址”和“每个地址携带哪些证据”。** 它先按页面冗余调节全图分辨率，在已完成编码与合并的网格上选 anchor，把丢弃源的内容和相对坐标经门控残差送回已有行。原始 decoder 预算固定，冻结塔、merger 和 decoder；作者还报告 soft mask 训练时保留全序列，每个新阶段各 2,000 次更新，另有继承的初始 scorer。方法和训练事实为 `primary-paper / partial`。只有在昂贵塔层之前就能针对同一局部源选择动作、并在真实同时间预算下胜过这一直接对手，早分流才有独立的方法价值。[Carry the Fine Print，2026 预印本 2611.25506v1，§§3.1–3.5、4.4–4.5](https://arxiv.org/html/2611.25506v1#S3)

## 适配和读出原语

| 论文与实读定位 | 可复用设计及对本课题的约束 |
|---|---|
| Matryoshka Multimodal Models，ICLR 2025，正式 PDF pp.9–10，Table 11 | LLaVA-NeXT 的 DocVQA，表内 576 / 36 / 1 格，更新 LLM 分别 72.61 / 55.94 / 31.63，冻结 LLM 分别 69.15 / 44.08 / 17.37。此改动配置说明语言接口适配很重要；此处没有本方案 LoRA 秩或工时的实证。[正式版](https://openreview.net/pdf/f7eb80c06c453cd205dbc2cbb08c4a344fb81594.pdf#page=10) |
| ViCO，2510.12793v2 作者稿，PDF pp.3–5 Fig.2、§3.2 Eqs.2–4，p.7 Table 3 | 随机改变一块的压缩率，用预测分布变化训练策略。先对 ViT、projector、LLM 做适配，再单训路由。InternVL3.5-8B 在 DocVQA val 的原模型 / 原权重应用同一路由 / 完整训练为 91.3 / 57.9 / 90.8。不能从只训练路由的末阶段推出全套低 GPU·h。把反事实监督本身列为已有原语。[作者稿](https://arxiv.org/pdf/2510.12793v2#page=7) |
| Positional Preservation Embedding (PPE)，ICLR 2026 正式版，PDF pp.5–6 Eqs.5–7、p.10 Table 5 | 在同一行的不同旋转维度保留多个源位置，仍共享该行的 KV 与 softmax 权重。是检验“同一行已足以容纳子位置”最便宜的解释。§4.4.2 描述 projector 适配，须与 §4.2 主表训练叙述分开使用。[正式版](https://proceedings.iclr.cc/paper_files/paper/2026/file/6e73c39cc428c7d264d9820319f31e79-Paper-Conference.pdf#page=5) |

本表均为 `primary-paper / partial`。跨论文的分数不排序，训练量只有在同硬件、步数、数据暴露和有效可训练参数一致时才作因果解释。

**反事实监督与强对照。** GapSight 已用正确答案的损失差或选项 margin 训练分流器，并按例统计获救和退化；在其固定协议中报告了 107 次修复、27 次回退。Q-Zoom 把局部高分 ROI 的行放回原图连续坐标，并用引入 ROI 后答错的样本适配。S²Prune 按 Laplacian 方差分配局部预算、保留位置 ID，选择发生在完整视觉塔之后。这三项分别约束标签的创新表述、子位置对照、等方差干扰对照。`primary-paper / partial`。[GapSight，预印本 2608.21762v1，PDF pp.2–6，Fig.1、Tables 3–4](https://arxiv.org/pdf/2608.21762v1#page=5) · [Q-Zoom，预印本 2604.06912v1，p.7 §III-D、Eq.15](https://arxiv.org/pdf/2604.06912v1#page=7) · [S²Prune，预印本 2609.01224v1，pp.5–6、12](https://arxiv.org/pdf/2609.01224v1#page=5)

**对手的收益随预算变化。** Carry 在固定原网格与 learned ranking 时，Ovis 的 25% 保留档加补偿从 83.880 到 87.448（+3.568），50% 档移除补偿在 Ovis / Logics 上都变化不足 0.1。其 Ovis 训练约 2.65 GPU·h，包含继承 scorer 的拟合，排除未压缩转录标签生成；输入适配另付中位 101.8 ms/页。PACE 在一张 RTX 4090、Qwen2.5-VL-7B、固定分辨率、10% 保留档上，DocVQA 的 TTFT 从 353.82 降至 117.54 ms，已计预览与缩图。两者都是已有同成本竞争压力，不作为本方案的 GPU·h 或 ms 标定。`primary-paper / partial`。[Carry PDF pp.7–8，§§4.4–4.5](https://arxiv.org/pdf/2611.25506v1#page=7) · [PACE v2 PDF p.8 Table 2](https://arxiv.org/pdf/2608.27206v2#page=8)

## 早期分块与单页部署的增量核查

| 来源与正文定位 | 实际改动与适用范围（`primary-paper / partial`） |
|---|---|
| APT，ICLR 2026，PDF p.8 Table 3、pp.17–18 | 在 336² LLaVA-1.5-7B 的 VQA 试验只更新新增部件；APT 与 resize 均 4.51 img/s，TextVQA 为 56.9 / 56.5，dense 为 58.2。新方法须移植“同格内容补偿＋自适应细分”到同宿主对打。[正式版](https://openreview.net/pdf?id=SzoowJtd14#page=8) |
| SPLIT，2611.05742v1，2026 预印本，§§3.2–3.4、§4.2 Table 3、App.D | 利用父子语义差、PPO 和实际行数约束学习输入端拆分。1536² 的 EVA-02-L 检测吞吐 1.61→2.02 图/s，噪声干扰另有实验。学习拆分和抗纹理测试都有先例。[作者全文](https://arxiv.org/html/2611.05742v1) |
| One Patch Doesn’t Fit All（AdaPatch），ICLR 2026 正式版，PDF pp.4–8，§§3–4 | 用初层信息密度和分辨率给整图选 patch size；预训练卷积权重可伪逆适配。是逐图调预算的对照，与 APT 的同图多粒度有区别。[正式版](https://openreview.net/pdf?id=six75YUGgS#page=4) |
| PACE，Findings of EMNLP 2026，正式 PDF §§3.2–3.3、Table 2 | 浅层预览决定整页缩多少，视觉和语言注意力再选词元。其变长方案应与开发集调过的直接缩图并列。[正式版](https://aclanthology.org/2026.findings-emnlp.1138.pdf) |
| OneVision-Encoder，2602.08683v3 作者稿，PDF pp.4–6 §2.2 Eq.5 | HEVC 运动和亮度残差驱动的是视频模式；单张图仍以普通 patch 序列进入编码器。只借用其非均匀坐标思路。[作者稿](https://arxiv.org/pdf/2602.08683v3#page=5) |
| PixelPrune，2604.00886v1，PDF p.10 Table 7 | 锁定同一保留 mask，Qwen3-VL-2B 的塔前、block 4 后和塔后 DocVQA 为 92.0 / 92.2 / 92.2。不同插点的计算估算不能替代单页计时。[作者稿](https://arxiv.org/pdf/2604.00886v1#page=10) |

补充检索还命中 *Entropy-based Patchification Creates Semantic Tokens*（作者稿，PDF pp.2–4，§3、Figs.1–2，局部熵四叉树、局部注意力和 MergeMLP）。其正式身份和训练口径待核，仅作为增量线索。[作者稿](https://openreview.net/pdf?id=AyoGBKzOqn#page=3)

**其余原语的承接。** Qwen3-VL 原生 DeepStack 在语言浅层向同一个视觉位置加入不同深度内容；三次投影各有源行和读写成本。LookZoom 的 v1 离线裁图/warp 动作搜索与 v2 的跨分辨率教师训练属于不同版本，计算量分别追踪。ViCO 的会议收录与具体实验取值分别以会议列表和 v2 核实。[Qwen3 既有源码定位](../../fourier-channel-space-asymmetric/literature/02-METHODS-AND-VERDICT.md) · [LookZoom v1 App.A](https://arxiv.org/html/2610.32664v1#A1) · [v2 §4](https://arxiv.org/html/2610.32664v2#S4) · [NeurIPS 2026 官方目录](https://neurips.cc/Downloads/2026)

**固定位置的内容对照。** TokenPacker 用粗 query 读对应高分多层局部 K/V，按每个粗 query 写回一行。144 行时其表内六任务均值 62.8，对平均池化 60.9；速度须按原文 TPS 口径。DeepStack-L 与 LLaVA-1.5-7B 均使用 576 个上下文位置，却分别消费 2,880 与 576 份视觉源特征；DocVQA val 分别为 39.1 / 28.1，训练路径也不同。两者分别要求加入“优质单槽聚合”对手和跨层读取账本。`primary-paper / partial`。[TokenPacker，IJCV 2025，作者稿 v4 pp.4–5、8，Table 3](https://arxiv.org/pdf/2407.02392v4#page=8) · [DeepStack，NeurIPS 2024 正式 PDF pp.4–8、Table 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/29cd7f8331d13ede6dc6d6ef3dfacb70-Paper-Conference.pdf#page=8)

**阶段 1 的阅读范围。** 以上记录展示所读章节、实证口径与比较边界。新增原语按方法去重，LookZoom 两版本归于同一项，宿主接口另列。文献为部分精读；本课题自定义原型的代码、资源与执行状态见[权威状态](../history/versions/STATUS.md)。

## 一手事实抽审

- **RVLM** 的 86.6 对 84.4 是 1.7B PixMo-Point 使用粗细两级定位时的分数。直接输出坐标的 patch 为 77.5，朴素区域为 72.7，最终 RVLM 此格为 n/a。专用头取回池化前特征，细读出仍可用一个区域语言槽完成。Table 11 的 PixMo-Cap、单 H100、B1、单输出 token，4 crops 时 PVLM→RVLM 为 46.2→49.4 ms，8 crops 为 63.0→56.1 ms。两阶段联合训练视觉塔、连接器和语言模型。强对照要允许保留可定位的局部特征，并为专用头收费。[RVLM，2026 作者稿 v2，PDF p.16 Table 5、pp.20–21 Tables 11–12](https://arxiv.org/pdf/2611.29146v2#page=21)
- **Glance-ETD** 先从概览图找到高分区域；未选中细编码的格子将粗向量复制到候选原位置，再由 ETD 选最终语言行。小于 4096 patches 回退 dense，OCRBench 约 15% 触发 glance，TextVQA 约 8%。Qwen3.5-4B / A800 / B1、30 题中位：HR-4K 首 token 4035→1290 ms（3.13×）；OCRBench 0.90× TTFT / 1.10× E2E，TextVQA 0.89× / 0.96×，DocVQA 1.57× / 1.30×。低触发率和额外选择是解释，论文未逐题隔离全部因果。4.7 h × 8 A800 = 37.6 A800 GPU·h 仅覆盖自蒸馏；另有框监督 scorer 的训练。[2026 作者稿 v1，PDF pp.5、13、21、25–26，Alg.S1、Tables S14–15](https://arxiv.org/pdf/2611.20006v1#page=25)
- **LLaVA-UHD v3** 在 ViT 内以逐通道权重做规整 2×2 聚合。patch16 的平均 / 自适应池化在 256 行出口分别为 OCR&Chart 53.4 / 55.6、82 / 83 ms；同一 SigLIP2 消融的 patch8/RPE 为 160 ms，发布模型则始自 MoonViT。时间基于一张 A100 80GB、1024²、BF16/FA2、100 次平均。Table 1 三阶段数据量 4.3M、5M、13.3M；§4.1 给整套约 300 h × 32 A100 80GB，约 9,600 A100 GPU·h。此数按全程相乘，不能全归给第一阶段，也不能用来断言本题一定要类似算力。[ECCV 2026 接收，2511.21150v1 作者稿 §§3.1.2、4.1–4.2、Tables 1、4](https://arxiv.org/html/2511.21150v1#S4.SS1)

以上均为 `primary-paper / partial`；跨协议解释为 `workspace-inference`。上述对手均未给出本方案在自然单页上的同源双动作反转率。

**训练口径复核。** UHD v3 的 Table 4 来自以 SigLIP2-SO-400M 为视觉塔的消融（包括 patch8/RPE 的 160 ms 行）。采用 MoonViT 初始化的是发布模型。4.3M 对应发布方案的阶段一；约四百万预对齐消融样本是其子集。两组实验的训练和 TTFT 分别引用。[UHD v3 §4.1、App.A.4](https://arxiv.org/html/2511.21150v1#S4.SS1)
