# 视觉模型能从信号处理借到什么？

2026-12-25 · Tier 1 文献调研 · 计划第 1、2 步

[近期工业近邻](#near) · [视觉模型原文](#vision) · [干预位点表](#interfaces) · [信号处理原文](#signals) · [算子与开销对照](#operators) · [工业路由讨论](#industrial-routing)

## 一页导读

同一条亮线，在布面上可能是断纱，在零件上可能是倒角，在玻璃上可能是灯的倒影。高通能把三者都提亮。更有用的问题是，**什么变化本来就该出现，什么变化出乎预料，模型还需要看到什么才能判断？** 下面从文献里找不同的回答。先读有兴趣的一行，再沿编号查原文。

| 想看什么 | 文献中实际做过的事 | 顺着读 |
|---|---|---|
| 让细节显眼，同时保留物体原貌 | 保留 RGB。残差可以改变局部分数、产生旁路特征、决定哪里值得重读。三种接口的训练和计算成本各不相同 | [W01、04](#group1) · [W08、09](#group2) |
| 看清重复纹理里的例外 | 把强周期谱峰压平，或找到图案周期后比较同一花纹位置。后者能直接指明预期图案 | [S1](#s1) · [S7](#s7) |
| 在强背景里找微弱目标 | 让目标同周围杂波、同类正常块或一组方向匹配的滤波器比较。边缘强度、偏离程度和形状证据分别计算 | [W05](#group1) · [S3](#s3) · [S6](#s6) · [S8](#s8) |
| 识别哪些变化属于成像过程 | 合成斑点、改振幅、改变采样相位、估计两次曝光各自的模糊。原任务有时恰好要求把这类变化消掉 | [W10](#group2) · [W11–13](#group3) · [W14–17](#group4) · [W27–30](#group7) · [S5](#s5) |
| 让频率进入网络内部 | 可以拆出近似恒定的部分，学会保留其余变化，也可以在下采样处留一条可重建的支路 | [W18–21](#group5) |
| 让频率决定模型花多少计算 | 对比一次压缩、层间变化选点与跨时间步缓存。频率在这里负责表示或调度 | [W22–25](#group6) |
| 发现单帧看不出的东西 | 两帧之间的形变、反射条纹的弯曲、温度变化的滞后都能成为视觉输入。关键自由度来自采集 | [W26](#group7) · [S9](#s9) |

**三组值得先读的反例**

- **同一个残差，接法改变了误报。** 在 FreqPrompt-AD 中，高斯残差不经过语义门控时，正常 PCB 纹理的块级误报率为 16.8%。以语义置信度调节后为 8.4%。同篇同一协议下，高斯残差与 FFT 高通配合同一门控，四库平均像素 AUROC 只差 0.2 个百分点。见 W01。
- **滤掉规则结构也会滤掉缺陷。** 仅相位变换能压制整片重复花纹，长直划痕自身也很规则。反过来，偏折术能透过轻微污渍看见凹坑，却可能让本来就要检查的污渍消失。见 S1、S9。
- **“频率”要带坐标读。** 同一个词，可能指像素空间、patch 网格、重排后的特征通道、图的邻接关系或时间。W03 的通道 DCT、W25 的步间变化和 S9 的热波相位分别有自己的观测对象，不能共用一个“高频更重要”的结论。

**怎样读证据**　W01–W30 是视觉 Transformer 及其直接变体的 30 个主条目，另有 3 处同题补读。S1–S9 是可独立阅读的信号处理路线。文献各行的做法和数字为作者报告（primary-paper），均按列出的正文、图表或公式局部核读（partial），另标 screened 的只作题录线索。p. 指所链接 PDF 的物理页，另列不同的印刷页。HTML 用节号、式号或表号，网页查阅日同页首。标“预印本”按所核版本引用，未确认正式发表的条目不据此推断投稿状态。跨领域类比、接口建议和故障推演为 workspace-inference，开销为按运算步骤给出的 estimate。不同论文的数字只在各自协议内读。AUROC 衡量正负样本排序，AP 汇总精确率与召回率，AUPRO 侧重各标注区域的覆盖。图级、像素级与问答准确率各有自己的分母。

背景可选读 [原计划](GPT-LITERATURE-REVIEW-PLAN.md) · [E009](../../fourier-backbone-landscape/experiments/E009-industrial-ad/MMAD7-REPORT.md) · [E010](../../fourier-backbone-landscape/experiments/E010-defect-frequency-localization/REPORT.md)。小波谱系和常规压缩另见[几何变换综述](../../../surveys/wavelet-geometric-vtc/README.md)与[工业视觉综述](../../../surveys/industrial-anomaly-and-visual-compression/README.md)。

**按信号查原文**　[幅相与谱残差](#s1) · [选带与模态](#s2) · [杂波与白化](#s3) · [低秩与形态](#s4) · [参考对消](#s5) · [图信号](#s6) · [周期晶格](#s7) · [点线与区域](#s8) · [主动成像](#s9)

<a id="near"></a>

## 1　快速扫雷｜已经有人把信号处理接到异常检测了吗？

**有。** 已有单张原图、冻结 CLIP、无正常库、免训练的频率旁路，也已有冻结 DINO 后的图方法和工业问答选点。下表区分它们依赖的信息及最终输出，方便检索近邻。这里的“免训练”指原论文对应配置，未复现发布代码。

2026-12-25 先做五组定向检索，再沿引文、正式论文集与同名预印本回查。近半年以 2026-06-25 至查阅日为重点，向前补到 2025。检索覆盖 arXiv、CVF、Springer、MDPI 等，时间筛选与无时间筛选并用。后续跨任务检索另扩至 2021 年及更早的信号处理原典。

| 检索词组（省略同义变体） | 最接近的证据 | 读者需要分开的条件 |
|---|---|---|
| industrial anomaly + DINOv2 + Fourier + training-free | W03 FreqAnchorAD | 无目标域训练，另有带标注源域 |
| CLIP + high/low frequency + wavelet + MVTec | W01 FreqPrompt-AD、W02 FE-CLIP | 同为零样本，前者有全免训版本，后者学适配器 |
| MMAD + frequency guided + token pruning + MLLM | W06 AnoPrune、W23 CLSE | 前者有工业问答和正常库，后者有谱选点和通用问答。两篇合读仍缺两条件同时成立的实测 |
| defect + training-free + DINOv3 + spectral residual / reference | W05 ANoCo、W07 校准融合 | 正常参考、正常集合及单图内部统计，三种信息权限不同 |
| MVTec + frequency-aware + high-frequency residual + DINOv2 | W04 HiFRA-AD | 固定滤波器嵌入需训练的重建器，另付局部重读成本 |

这里能确认的是**已有可直接借鉴的论文级做法**。一套可原样接入不同冻结 MLLM、同时验证工业判别、定位、解释与时延的通用组件，本轮没有核实到。下文继续保留远离这个接口的工作。

<a id="vision"></a>

## 2　Wave 1｜视觉模型怎样使用信号

<a id="group1"></a>

### 2.1　工业近邻｜先弄清信号到底改了什么

**W01　给语义分数加权。** [FreqPrompt-AD: Frequency-guided local semantic prompting for zero-shot industrial anomaly detection and segmentation](https://link.springer.com/content/pdf/10.1007/s44443-026-01084-9.pdf#page=6) · Journal of King Saud University Computer and Information Sciences 38, 696，2026 期刊版。pp.6–8 式 4–8、算法 1、§4.2，pp.10–12 表 2、3、5、7，p.14 表 10。

冻结 CLIP ViT-L/14@336 读原图。另一条路径计算各像素与高斯模糊图的绝对差，在 patch 内取均值，按图中第 5、95 百分位截断归一化成 $w_i$。令 $a_i$ 为经校正的图块与正常、异常文本比较得到的异常概率。频率项给它加上 $\lambda w_i a_i^2$。同样强的边缘，语义分从 0.1 变到 0.5，附加量就变为 25 倍（据式 8 推算）。随后还融合图内正常原型距离、空间平滑和高分区域聚合。严格零样本版无训练参数和外部正常库，FT 版另训瓶颈层。

| 同一冻结主干下改变先验，表 3 | 四库平均图级 AUROC | 像素 AUROC | AUPRO |
|---|---:|---:|---:|
| 无频率先验 | 91.9 | 94.0 | 84.1 |
| Sobel / Laplacian | 92.6 / 92.8 | 95.0 / 95.3 | 86.7 / 87.1 |
| Haar 高频 | 93.6 | 96.1 | 89.5 |
| 高斯残差，无语义门控 | 94.2 | 96.6 | 90.1 |
| FFT 高通，半径 30%，有门控 | 94.7 | 97.1 | 92.1 |
| 高斯残差，σ=3，有门控 | 94.9 | 97.3 | 92.4 |

四库为 MVTec AD、VisA、BTAD、MPDD，单位 %。表 7 在同一最大 F1 协议阈值下，原始图块与文本的匹配分数 → 无门控残差 → 门控后，正常边缘误报 9.8 → 12.6 → 6.1，PCB 纹理 13.5 → 16.8 → 8.4，金属反射 11.2 → 14.3 → 7.2。分母是选定正常高频块。**读法**　这里最有信息量的对照是“给谁加分”。若语义分一开始就接近零，平方项也很小，极弱目标可能无法靠此项翻身。

**W02　学习局部频谱的两种表示。** [FE-CLIP: Frequency Enhanced CLIP Model for Zero-Shot Anomaly Detection and Segmentation](https://openaccess.thecvf.com/content/ICCV2025/papers/Gong_FE-CLIP_Frequency_Enhanced_CLIP_Model_for_Zero-Shot_Anomaly_Detection_and_ICCV_2025_paper.pdf#page=6) · ICCV 2025 正式版，pp.2–4、6（印 21222–21224、21226）图 2–4、§4.1–4.2、表 3–4。冻结 CLIP ViT-L/14@336，在中间 patch 上做局部 DCT。FFE 回到空间表达，LFS 汇集局部谱统计，再与文字对齐。只训适配器 9 轮，测 MVTec 时用 VisA 测试数据训练，反向及其他目标用 MVTec 测试数据训练。MVTec 像素 AUROC，卷积适配器 89.0，FFE 90.6，LFS 91.5，联合 92.6。联合版换 FFT 为 92.8，VisA 则从 95.9 变成 95.5。空间分布与局部统计互补的证据强于某一变换基普遍更优的证据。

**W03　把通道先排出顺序，再谈谱。** [FreqAnchorAD: Language-Free Zero-Shot Anomaly Detection via Frequency-Deviation Anchoring](https://arxiv.org/pdf/2608.00695v1#page=7) · 2026 预印本 v1，pp.3–5 图 2、式 3 及训练目标，p.7 表 5–7。冻结 CLIP 或 DINOv2，LFCM 在空间邻域做 DCT 补偿，FDAP 再按源域统计给通道排序、铺成网格，投影后比较正常与异常锚。源域用标签和掩码。CLIP、VisA → MVTec，表 7 的通道基取恒等、DCT、Hadamard，像素 AP 分别为 42.9、43.6、43.7。表 5 关闭锚监督 AAS，反向 MVTec → VisA 从原 token 到 LFCM+FDAP，像素 AP 22.3 → 28.3，图级 AUROC 87.5 → 86.4。改变坐标系、学习投影、选择读出目标各有影响。

**W04　放大局部变化，再去原图找证据。** [HiFRA-AD: High-Frequency Residual-Aware Sparse Refinement for Unsupervised Industrial Anomaly Detection](https://www.mdpi.com/2073-8994/18/11/1922) · Symmetry 18(11), 1922，2026 期刊 HTML，§3 式 6–7、表 7、10。冻结 DINOv2，在重建前将 $F-\mathrm{AvgPool}_{3\times3}(F)$ 按固定比例加回，训练瓶颈和解码器。推理从全局图选 4 个去重峰，重新编码局部并校准。MVTec AD 像素 AP，基线 67.5，仅增强 68.8，仅重读 69.2，两者 70.7，再校准 71.6。ViT-S、单 RTX 4090、batch 1 端到端 10.0 → 20.8 ms，含重读等整套增量。便宜的是局部减均值，整体成本还要算重新看图。

**W05　让正常邻居解释当前块。** [Anomaly as Non-Conformity via Training-Free Graph Laplacian Energy Minimization](https://openaccess.thecvf.com/content/CVPR2026/papers/Seo_Anomaly_as_Non-Conformity_via_Training-Free_Graph_Laplacian_Energy_Minimization_CVPR_2026_paper.pdf#page=7) · CVPR 2026 正式版，pp.3–5、7（印 21338–21340、21342）式 6–10、表 2。ANoCo 用 DINOv3-L/16 第 18 层建查询与正常参考的二分图，固定参考，在保真与向参考靠拢间求平衡，用所需位移打分。免训，1-shot 下普通近邻非二分图 → 近邻二分图 → 锚点检索二分图，图级 AUROC 在 MVTec AD 为 93.7 → 95.8 → 97.9，在 VisA 为 86.3 → 90.5 → 92.7。图连谁和如何检索都贡献变化，见 S6。

**W06　用旁路挑选原 token。** [AnoPrune: Training-Free Normality-Guided Token Pruning for Industrial Anomaly QA](https://arxiv.org/pdf/2612.05432v1#page=7) · 2026 预印本 v1，pp.4–5 §3、§4.1，pp.7–8 表 3、5。冻结视觉语言模型，产品正常库保留 10% 核心特征，依据中间层对正常库的偏离和与参考图的相似度选择查询 token。MMAD、Qwen2.5-VL-7B、禁用空间提示、固定保留 13.4%，五项平均准确率为 66.98%，同表 DivPrune 62.27%，完整输入 66.41%。这是非频率接口对照。库的建立和参考访问仍有代价，固定比例与同均值的自适应列须分开读。

**W07　保留一条回答“少了几个”的通道。** [Training-Free Logical and Structural Anomaly Detection via Calibrated Fusion](https://arxiv.org/pdf/2609.05091v1#page=11) · 2026 预印本 v1，pp.4–7 §§3.1–3.4、p.11 表 3。冻结 DINOv2 和 CNN，合并 RGB 与深特征集合统计、双 patch 记忆及开放词汇计数，在正常集上校准。LOCO 图级 AUROC，移除计数 → 完整，逻辑异常 85.6 → 89.0，结构异常 96.7 → 95.9。移除纹理分支后结构分为 94.3。一个位置的纹理完全正常，也可能在整套装配里多出一个部件。这是空间关系的边界对照。

<a id="group2"></a>

### 2.2　把第二种视图和原图放在一起

| 文献与核读范围 | 信号怎样进入模型 | 最能区分机制的证据与代价 |
|---|---|---|
| **W08** [Explicit Visual Prompting for Low-Level Structure Segmentations](https://arxiv.org/pdf/2303.10883v2#page=6)，CVPR 2023，核 v2 pp.3–4 图 3、式 4–7，p.6 表 7 | 原图 FFT 后压低中心频率，逆变换出细节图。和冻结 SegFormer 的 patch 嵌入分别映射，再用可学提示逐层注入，训练提示和解码器 | 在已有嵌入提示上加入高频支，CASIA 篡改 F1 从 .619 到 .636，CAMO 伪装目标 MAE 从 .063 到 .059。只用高频支时前者 .540。两种提示传递不同信息 |
| **W09** [TBFormer: Two-Branch Transformer for Image Forgery Localization](https://arxiv.org/pdf/2302.13004v1#page=4)，2023 预印本 v1，pp.2–3 §II、p.4 表 I | BayarConv 约束卷积从邻域提取难以预测的噪声，彩色图与噪声各进一套视觉 Transformer，训练分层融合与掩码解码 | 合成集 RGB → 加噪声 → 分层融合，F1 .890 → .892 → .893，精确率 .922 → .924 → .917。噪声里藏有篡改线索，也能引入误报 |
| **W10** [Enhancing Tampered Text Detection through Frequency Feature Fusion and Decomposition](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04834.pdf#page=13)，ECCV 2024 正式版 pp.5–8 §§3.2–3.4、图 3，p.13 表 5 | 用 JPEG 亮度 DCT 与量化表读出压缩历史。只取 Swin-S 变体，训练频域头与 RGB 融合、分解模块 | DocTamper-T 上 Swin-UPer → 加 DCT → 完整，像素 F1 .73 → .79 → .82，参数 81 → 85 → 100 M。图 3 中部分 RGB 可见的改动在融合后漏掉。压缩来源本身可能成为捷径 |

三者都保留原图，第二路分别告诉模型**哪里变化快、哪里很难被邻域预测、哪里经历了不同的编码过程**。设一块平面上印有等间隔细字。第一路会强烈响应字边，第二路有机会学到正常印刷规律，第三路甚至可能只响应后期重压缩的矩形边界。三张图在视觉上都像“细节图”，可传递的证据各不相同。

<a id="group3"></a>

### 2.3　改变输入或拆开幅相，哪些信息会随之消失？

**W11　测试时滤掉频带，训练时扰动频带。** [Improving Vision Transformers by Revisiting High-frequency Components](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136840001.pdf#page=8) · ECCV 2022 正式版，pp.2、4–5 图 1、式 1–2，pp.7–8 表 1、图 5，p.11 表 4。先把 ImageNet 验证图逐通道做 DFT 遮罩与逆变换，原有 ViT-B/16 在高通图上的准确率明显下降，且曲线落到部分 ResNet 之下。再看另一组训练实验，基线、低频、高频、全频对抗扰动训练的干净 Top-1 分别为 82.0、81.9、83.0、83.2。完整 HAT 让 ViT-B 的 ImageNet-C 平均腐蚀错误指标 mCE 从 46.4 降至 42.2，ViT-T 的 ImageNet-A 准确率却从 7.7 降至 7.3。增强训练所带来的鲁棒性要指明具体扰动。

输入破坏的量级可查 [Uniformity First: Uniformity-aware Test-time Adaptation of Vision-language Models against Image Corruption](https://arxiv.org/pdf/2505.12912v2#page=4)（W11 补读，[TMLR 接收信息](https://arxiv.org/abs/2505.12912v2)，2026 v2 pp.3–4 表 1、p.7 §5.1、p.9 表 5）。同一常规提示、未适配 OpenCLIP ViT-B/16，干净 ImageNet 66.97%，ImageNet-C 最强一级的离焦 28.18%，JPEG 36.77%，亮度扰动 54.75%。取的是冻结对照，文中 UnInfo 路径有测试时更新。这里给出强扰动压力测试，温和增强的效应需单独观测。

**W12　分别学习什么样的幅度、什么样的相位可以跨域复用。** [Learning Spectral-Decomposed Tokens for Domain Generalized Semantic Segmentation](https://arxiv.org/pdf/2407.18568v2#page=6) · ACM MM 2024，核 v2 pp.3–4 §3 图 3、pp.6–7 表 4–5。冻结 DINOv2，在各层特征上 FFT，幅度与相位分别接可学习 token，再逆变换回到下一层。GTAV 源域有监督训练，迁到 Cityscapes 的 mIoU，冻结基线 63.30，双支 token 66.78，再优化幅度支注意力 68.06。幅度与相位在模型内部可以各学一种适配。若色差本身有用，学习忽略域风格也可能一起忽略色差。

**W13　幅度本身也能给边界提供证据。** [I-MedSAM: Implicit Medical Image Segmentation with Segment Anything](https://arxiv.org/pdf/2311.17081v3#page=13) · ECCV 2024，核 v3 pp.5–6 §3.3、p.13 表 5–6。输入图 FFT 后，将频谱嵌入送到 SAM 的可学频率适配器，与原图表示融合，另训 LoRA 和隐式解码器。表 6 无频率支、相位支、幅度支 Dice 为 88.83、90.60、91.49。表 5 从仅 LoRA 加频率支，Kvasir-Sessile 从 83.61 到 88.74，跨域到 CVC 仅从 82.57 到 82.61。边界读出方式改变时，频谱提供的收益也会变。

另一项跨医院对照见 [Frequency Adapter with SAM for Generalized Medical Image Segmentation](https://arxiv.org/pdf/2605.09925v1#page=7)（W13 补读，2026 预印本 v1，pp.3–5 图 1、§2.1，pp.6–7 表 1）。FSAM 将幅度图与原图分别嵌入，加入 LoRA、逐层适配和原型模块。RIGA+ 三个目标域平均视杯 Dice，BinRushed 作源域时 DAPSAM 87.77、FSAM 87.53，改用 Magrabia 时 88.15、88.63。这里比较完整系统，换源域就改变了相对顺序。

<a id="group4"></a>

### 2.4　复原与遥感｜先理解退化，再决定保留哪些细节

| 文献与核读范围 | 训练与下游接口 | 原任务的收益与代价 |
|---|---|---|
| **W14** [Learning Dual Transformers for All-In-One Image Restoration from a Frequency Perspective](https://arxiv.org/pdf/2407.01636v2#page=11)，[TNNLS 2026](https://pubmed.ncbi.nlm.nih.gov/42313589/)，核 v2 pp.4–5 图 3、式 1–2，pp.11–12 表 V–VI | DFT 独立取出 DC，其余频带分别还原成图。训练 Swin 在带内、带间做注意力，用退化表示调制另一复原网络 | 去掉分解与双注意力 → 完整，SOTS 去雾 PSNR 28.17 → 29.20 dB，BSD68 σ=50 去噪 28.48 → 28.46。另一个五任务训练设置下 LOL 低光为 23.02，PromptIR 22.68。按退化类型读最清楚 |
| **W15** [Efficient Frequency Domain-based Transformers for High-Quality Image Deblurring](https://arxiv.org/pdf/2211.12250v1#page=9)，CVPR 2023，核 v1 pp.5–6 §3，pp.9–10 表 4–6 | FFTformer 在解码侧通过频域乘法计算相关响应，另学分块频率权重，恢复图像。全网训练 | GoPro 固定 FSAS，普通 FFN → 频域 DFFN，PSNR 33.61 → 33.73 dB。表 6 编解码都用 FSAS 为 33.56，仅解码端用为 33.73。表 4 的 1280×720、RTX 3090、8×8 对照，窗口法 53 ms / 6.3 G，本文 44 ms / 6.5 G。更快时峰值显存仍可能更大 |
| **W16** [FreqFormer: Frequency-aware Transformer for Lightweight Image Super-resolution](https://ijcai.org/proceedings/2024/0081.pdf#page=6)，IJCAI 2024 正式版 pp.2–4、6–7（印 732–734、736–737）§3、表 2a | 双树复小波拆浅层特征，低频卷积、高频分组线性，再逆变换，以残差送入后续层。DIV2K 与 Flickr2K 训练 | 交替使用 SFA 与 CTA 时增添 FDM，Set5 ×2 PSNR 38.27 → 38.29 dB，参数 788 → 870 K，FLOPs 50.8 → 57.4 G。方向分解有代价，微小 PSNR 差没有给出重复训练误差 |
| **W17** [Transformer-Based SAR Image Despeckling](https://arxiv.org/pdf/2201.09355v1#page=3)，IGARSS 2022，核 v1 pp.2–3 §§2.1–2.3、表 1–2 | 用乘性 Gamma 斑点合成训练输入，重叠 patch、分层 Transformer 编码、CNN 解码，训练损失加入总变差。信号模型进入数据与损失 | 合成 Set12，SAR-CNN 24.51 dB / .651，本文 24.56 / .718。实拍缺干净真值，表 2 改测均匀区等效视数和变异系数。平坦区域更干净，细目标保留量仍未知 |

**可以借来的区分**　去雾、超分、雷达去斑都输出更清楚的图。对视觉推理还有两件同样有信息的副产物，即“模型判断这是什么退化”和“模型删掉了什么”。若恢复器把细丝、针孔或暗点当成噪声，恢复图与残差可以分别保存。对需要真实细节的任务，生成或锐化出来的轮廓还要回到原始观测核对。

<a id="group5"></a>

### 2.5　网络内部｜变换的作用可以是通信、收缩、保真或防过平滑

| 文献与核读范围 | 干预位置与真正改变的计算 | 原文对照 |
|---|---|---|
| **W18** [Global Filter Networks for Image Classification](https://arxiv.org/pdf/2107.00645v2#page=9)，NeurIPS 2021，核 v2 pp.4–5 §3.2、p.9 表 6 | 在 ViT 式骨干里用二维 FFT → 逐频点逐通道可学复数权重 → 逆 FFT 替代注意力，训练全网。一个位置可收到远处信息 | ImageNet 同表 FNet 71.2、5×5 局部卷积 78.1、GFNet-XS 78.6 Top-1，均约 2.9 GFLOPs，参数分别 15、15、16 M。仅做混合与学习选择性滤波有明显差异 |
| **W19** [Adaptive Fourier Neural Operators: Efficient Token Mixers for Transformers](https://arxiv.org/pdf/2111.13587v2#page=9)，ICLR 2022，核 v2 pp.5–6 §3.2 及后续算子、p.9 表 6 | AFNO 在频域按通道分块共享非线性变换，对系数做软收缩后返回空间。ViT-XS/4 掩盖补全预训练及少样本分割 | 仅留 35% 低频的硬截断 → AFNO，补全 PSNR 23.58 → 25.69，CelebA-Faces mIoU 34.17 → 49.49。非自适应版本为 25.1 / 44.04。保留哪些系数可随内容改变 |
| **W20** [Anti-Oversmoothing in Deep Vision Transformers via the Fourier Domain Analysis: From Theory to Practice](https://arxiv.org/pdf/2203.05962v1#page=8)，ICLR 2022，核 v1 pp.5–6 §§3.1–3.2、p.8 表 1 | AttnScale 分出均匀注意力，FeatScale 分出 token 均值与偏差，分别学习增益。这里所有非 DC 变化都进偏差，实施时无须显式 FFT | 12 层 DeiT-S 训练后 Top-1 79.8 → 80.7 / 80.9，原表吞吐 1589.4 → 1416.7 / 1509.9，FLOPs 均显示 4.57 G。保住 token 差异也可能付出吞吐代价 |
| **W21** [Wave-ViT: Unifying Wavelet and Transformers for Visual Representation Learning](https://arxiv.org/pdf/2207.04978v1#page=13)，ECCV 2022，核 v1 pp.6–7 §3.2、p.11 表 3、pp.13–14 图 3 | 在自注意力 K/V 降采样时把 Haar 子带收进通道，用逆变换补局部信息。主干预训练后接检测与分割头 | 分类消融，平均池化 82.0、DWT 82.5、加 IDWT 82.7 Top-1，首尾计算量 3.9 → 4.3 G。COCO RetinaNet 1× 的 Wave-ViT-S 为 45.8 AP、PVTv2-B2 为 44.6，后者是完整骨干比较 |

**下采样后还剩什么？**　把一幅图的长宽各缩成一半，可以扔掉三个子带，也可以把它们移到通道里，还可以只把它们拿来预测低频该怎么处理。第二种在保留完整系数、未经过有损投影时支持直接逆变换。W21 的局部可逆步骤没有给整网提供无损保证。

<a id="group6"></a>

### 2.6　高分辨率、语言与生成｜频率可以改变表示，也可以决定何时花计算

**W22　从文件直接读 token。** [RGB no more: Minimally-decoded JPEG Vision Transformers](https://arxiv.org/pdf/2211.16421v2#page=7) · CVPR 2023，核 v2 pp.3–5 图 3–6、p.7 表 1。对 JPEG 做部分解码，保留亮度与色度 DCT 系数，处理不同采样率和子块尺寸，专门训练嵌入及相应增强。ImageNet 上 ViT-S 与 JPEG-S 验证准确率均 76.5%，每 GPU 评估流水线 610.5 → 711.1 帧/秒，纯模型前向 1174.5 → 1139.7。节省主要发生在输入管线。与 W10 合读，同样的 JPEG 系数既可替代解码，也可暴露成像历史。

**W23　用深度方向的变化决定保留哪些位置。** [Spectral Evolution-Guided Token Pruning in Multimodal Large Language Models](https://arxiv.org/pdf/2606.24165v1#page=6) · 2026 预印本 v1，pp.4–5 §3.2 及选点规则、p.6 表 1、p.10 图 5。CLSE 将视觉位置还原成二维网格，FFT 高通、逆变换、按通道汇总幅值。比较相邻层响应的归一化变化，取前 K 个原 token。免训，在语言模型第一层后裁剪。LLaVA-1.5-7B 原 576 个，后续层留 192 / 64 时，TextVQA 58.2 → 57.5 / 55.5，POPE 85.9 → 85.1 / 78.3。始终很强但变化小的结构可能排在后面，第一层已看过全图。

压缩对照见 [Fourier Compressor: Frequency-Domain Visual Token Compression for Vision-Language Models](https://arxiv.org/pdf/2508.06038v3#page=10)（W23 补读，[ECCV 2026 作者入口](https://github.com/whyisverysmart/Fourier-Compressor)，核 v3 pp.6–10 图 4、算法 1、表 2–3）。视觉编码器后、投影前对每通道二维 DCT 裁低频块，在小网格逆变换。算子无参数，Fourier-LLaVA 仍训练投影层并在第二阶段调语言模型。576 → 144 个视觉输入时作者八项均分均为 64.6，TextVQA 58.2 → 54.7。前一篇留下原位置，这一篇新建粗位置，两者在何时丢信息、后续是否学习适配上都不同。

**W24　在系数空间直接生成。** [DCTdiff: Intriguing Properties of Image Generative Modeling in the DCT Space](https://arxiv.org/html/2412.15032v2#S4.SS3) · [ICML 2025](https://proceedings.mlr.press/v267/ning25c.html)，核 v2 HTML §§4.2–4.3 式 6、§§6.1–6.2 表 2–4。把覆盖同一视野的 4 个 Y 块、1 个 Cb、1 个 Cr 块组成 token，用重建分布距离约束可丢弃的系数数目。重新训练扩散 Transformer 预测系数，再解码成图。表 4 同为 DDPM、50 次函数求值，DiT → DCTdiff，CelebA 64 的 FID-50k 8.17 → 6.23，FFHQ 128 为 18.44 → 15.23，越低越好。分布接近可以容纳个别稀有结构的丢失，阅读此文时可把“如何分组”和“用什么判定可删”拆开看。

**W25　决定何时重算。** [SpectralCache: Frequency-Aware Error-Bounded Caching for Accelerating Diffusion Transformers](https://arxiv.org/pdf/2603.05315v1#page=7) · 2026 预印本 v1，p.5 图 3、pp.7–8 算法 1、pp.9–10 表 1–4。作者先在 FLUX.1-schnell 中间层做空间 DCT，看到不同频带的步间变化速度不同。实际免训练缓存判据为调制输入沿**特征维**划两段、分别检查变化，并限制连续跳过次数。表 3 的 512²、20 步设置，已有时间调度和误差预算后再开分段门控，加速比 1.79× → 1.86×，LPIPS 均 .205。表 2 的 2.46× 来自另一工作点，质量比较只用 10 幅图。诊断用的空间频率与运行时的通道分段是两套坐标，后者能否稳定代理前者仍是开放问题。

<a id="group7"></a>

### 2.7　让坐标动起来｜时间、裁剪位置、采样相位、尺度和对应点

| 文献与核读范围 | 哪个轴发生了变化 | 结果给了什么线索 |
|---|---|---|
| **W26** [EulerMormer: Robust Eulerian Motion Magnification via Dynamic Filtering within Transformer](https://arxiv.org/pdf/2312.04152v1#page=6)，AAAI 2024，核 v1 pp.3–5 图 2、§4，p.6 表 1、3 | 两帧进入纹理与形状 Transformer。对形状差动态滤波、放大，与纹理重新合成。需训练，时间差承载微动 | Synthetic-I 第二阶段补上动态运动滤波 DMF，PSNR 24.72 → 25.49 dB。另一组含模糊的 Synthetic-III 完整系统为 21.89。放大位移也会放大抖动和噪声 |
| **W27** [Denoising Vision Transformers](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11504.pdf#page=13)，ECCV 2024 正式版 pp.6–8 图 4、§4，p.10 §5.2、p.13 表 5–6 | 同一图多裁剪，把随物体走的语义场、固定在视窗位置的伪影及剩余项分开，再用伪标签训练一个去噪块 | VOC12 验证集逐图 KNN 的 mIoU，只有语义场 67.81，加位置场 70.82，再加残差 70.94。另一实验 DINOv2 83.60，1×1 卷积后 82.15，单块加位置编码 84.84。用可控移动识别伪影来源 |
| **W28** [Reviving Shift Equivariance in Vision Transformers](https://arxiv.org/pdf/2306.07470v1#page=7)，2023 预印本 v1，pp.5–6 算法 1、pp.7–8 表 1–2 | 依步幅将图像划成多相采样子格，把范数最大的一组循环移到分块起点，另改位置编码。ViT-S 从头训练 | 0–15 像素随机平移，分类一致率 86.61 → 100%，平移准确率 74.98 → 76.37%，仿射准确率 69.85 → 69.54%。稳定地给出同一答案和答对分别衡量。循环平移的边界条件也很重要 |
| **W29** [F2Net: A Frequency-Fused Network for Ultra-High Resolution Remote Sensing Segmentation](https://arxiv.org/pdf/2506.07847v1#page=8)，2025 预印本 v1，pp.4–5 §§3.3–3.5、pp.7–8 表 3–5 | 学习随位置、通道组改变的核分出高低频。高频保留原分辨率，低频交给局部 CNN 和长程 TinyViT，训练融合与平衡损失 | DeepGlobe 表 4 固定两条低频支为 1/4，高频支取原图、1/2、1/4 时 mIoU 78.2、75.1、72.8。前两项显存 2767、2789 MB。表 3 完整行 80.22 属另一组对照，不能拼成分辨率净收益 |
| **W30** [Self-Supervised Contrastive Embedding Adaptation for Endoscopic Image Matching](https://arxiv.org/pdf/2512.10379v1#page=8)，2025 预印本 v1，pp.3–4 图 1、p.6 式 16–17、p.8 表 III | 冻结 DINOv2-B/14 后自监督训练一层适配器。互为最近邻且相似度超过 .95 的内镜图块，才用相位相关修正位移 | SCARED 已有适配层 → 再加局部配准，平均极线误差 11.23 → 8.63 px，误差低于 1 px 的比例 11.45% → 14.22%。强语义匹配只解决“是哪一块”，精确位置还要估计 |

这组工作的共同问题是**怎样知道一个响应属于谁**。图像平移后跟随物体的是场景结构，停在相机坐标的可能是传感器痕迹，停在输入网格的可能是模型伪影。改变裁剪坐标可以区分后两者中的一部分，区分相机与被摄物还需要真实的相对运动。这里的“多相采样”指分块起点，和 FFT 相角、主动投影的相移都不同。

<a id="interfaces"></a>

### 2.8　ViT 干预位点 × 有效信号效应 ↔ 异常检测启发对照表

下表把证据按接口重排。最后一列是可借鉴的观察角度，保留各种训练与采集条件，不作优先级排序。

| 干预位点 | 有效信号效应及原文 | 怎样保留或拓展模型判断 | 对异常视觉的启发与盲区 |
|---|---|---|---|
| 成像与输入之前 | 识别压缩、噪声或退化来源，W10、14、17、22 | 读取原生系数，或提供退化条件 | 采集链本身可成为标签捷径。材料变化和相机变化应分开看 |
| 像素旁路 | 细节、预测误差、频谱统计，W01、08、09、13 | 给分数加权可免训，注入新特征通常要学映射 | 原图留给语义模型。局部证据也可独立展示，避免被很低的语义先验压没 |
| 分块与降采样 | 调整采样相位、折叠子带、分配分辨率，W21、28、29 | 保留可回到原始坐标的细节支路 | 缓解小目标落在分块边界的问题。单纯减小尺度可能先消掉证据 |
| 内部注意力与通道 | 全局混合、软收缩、抑制过平滑，W12、18–20 | 改写网络内部表示，通常需要训练 | 有机会保留远处重复结构的联系。偏差大也可能来自噪声 |
| 编码后与重建头 | 参考相容性、局部重建、位置伪影分离，W03–05、27、30 | 用冻结特征估计异常图、图上位移或配准坐标 | 提供局部复看的理由。错误邻居和错误配准都能制造新残差 |
| 进语言模型之前或初层之后 | 聚合、保留原位置、追踪层间变化，W06、23 | 区分新建的粗 token 和带坐标的原 token | 读数、计数、对象关系可能需要全局视野与原像素并存 |
| 时间或生成迭代 | 放大微动、分配重算、改变生成坐标，W24–26 | 利用相邻观测或状态，输出变化图或控制信号 | 时间稳定性提供另一种证据。多帧、迭代隐变量、单图的可用信息不同 |

**带着四个问题读信号处理文献**　正常背景应由邻域、远处相似块、稳定参考还是物理模型给出？一个亮点的强度要除以什么波动尺度？一串微弱响应如何合成线、区域或运动？如果现有图像根本没有记录所需变化，可以怎样改变观测？下一部分按这些问题回到原始算子。

<a id="signals"></a>

## 3　Wave 2｜信号处理怎样定义有用的变化

S1–S6 依照计划逐族回溯。S7–S9 再从织物、弱目标与主动成像反向补充。每一节的论文结果只对原观测成立，文中的视觉接口和迁移判断属于分析。

<a id="s1"></a>

### S1　幅度、相位和局部结构｜同一幅图的三种“显眼”

设图像频谱为 $A e^{j\phi}$。一条规律很强的纹理会把能量集中在少数位置。下面三个算子分别问，去掉幅度支配后还剩什么、哪些谱成分偏离了平常的谱包络、哪些空间位置在多种尺度上同时形成结构。

| 方法 | 算子实际做什么 | 原文证据与失效边界 |
|---|---|---|
| 仅相位变换 PHOT | 将非零谱系数除以幅值，逆变换得到响应，再估计局部统计并以马氏距离判别。工程上要保护近零幅值 | Aiger & Talbot，[The Phase Only Transform for unsupervised surface defect detection](https://perso.esiee.fr/~aigerd/phot.pdf#page=6)，CVPR 2010，核作者稿 pp.2–5 §3.1 算法 1、§3.4，pp.6–7 图 8、9、12。规则纹理的交界可被压制，直划痕也可能因沿线重复而被压制。正常但罕见的物体会亮。作者还讨论逐行处理 |
| 谱残差 SR | 对 $\log(A+\epsilon)$ 在频谱平面做邻域平滑，减掉平滑项后指数还原，配回原相位，逆变换后取能量并平滑。留下的是相对谱包络的偏离 | Hou & Zhang，[Saliency Detection: A Spectral Residual Approach](https://bcmi.sjtu.edu.cn/home/zhangliqing/Papers/2007CVPR_Houxiaodi_04270292.pdf#page=3)，CVPR 2007 正式版 pp.3–4 §2.2 式 4、8–9，p.6 表 1。自然图显著性，同 FAR .1433 时命中率 .4309，对照 Itti .2482。显著物体、文字和商标都可能满足该目标 |
| 单演信号、Riesz 与相位一致性 | 各尺度带通图配两路 Riesz 正交响应，得到局部方向、振幅和相位。用跨尺度相位一致程度找结构，并扣除噪声影响。比单纯梯度幅值更强调形状对齐 | Felsberg & Sommer，[The Monogenic Signal](https://www.math.ucdavis.edu/~saito/data/phase2/monogenic.pdf#page=4)，IEEE TSP 2001，pp.4–5（印 3139–3140）§IV-A 式 10。[Unified Mathematical Formulation of Monogenic Phase Congruency](https://www.mdpi.com/2227-7390/9/23/3080)，Mathematics 2021 期刊 HTML §§2.1–2.4、图 5、7–8。船缘等正常轮廓也响应，尺度选择改变轮廓 |

**如何拿来读图**　给同一个灰度阶跃乘上正常数，梯度也随之缩放，理想归一化相位结构大致保留。给它叠加一条锋利的反光边，多个尺度会在同一位置对齐，这条边也获得高响应。因而相位一致性适合描绘弱结构，反光来源还需别的观测。PHOT 更依赖全图中哪些结构反复出现，SR 更依赖谱平滑邻域。三者都能输出与原图同坐标的标量图，保留方向时还可向下游提供线走向。

<a id="s2"></a>

### S2　让数据决定尺度｜选一个频带、分出若干模态，或先消去照明

**谱峭度看的是间歇性。** 两个频带总能量相同，一个处处稳定，另一个只在几个窗口突然变强。后者的四阶矩权重更大。Antoni 的 [The Spectral Kurtosis of Nonstationary Signals: Formalisation, Some Properties, and Application](https://eurasip.org/Proceedings/Eusipco/Eusipco2004/defevent/papers/cr1408.pdf#page=2)（EUSIPCO 2004 正式版 pp.2–4，印 1168–1170，式 3、§§4.4–4.5、图 2–3）给出非零频率下的复系数形式。用多个短时窗口的 $Z_t(f)$ 直观写成

$$
K(f)\approx\frac{\mathbb E_t |Z_t(f)|^4}{(\mathbb E_t |Z_t(f)|^2)^2}-2 .
$$

这里忽略有限样本偏差修正。原文的机械振动功率谱难以看出瞬态，谱峭度在 11 与 17.5 kHz 附近给出强峰，模拟中窗口过长又把估计拉回零。Li 等 [A Fast Kurtogram Demodulation Method in Rolling Bearing Fault Diagnosis](https://www.matec-conferences.org/articles/matecconf/pdf/2016/40/matecconf_icmmr2016_01003.pdf#page=2)（MATEC 77, 01003，2016 正式版 pp.2–4 §§3–4 式 9、图 2–4）在轴承外圈故障上选中中心 3375 Hz、带宽 750 Hz，包络才显出 107 Hz 及谐波。**承载变化的频率和变化重复的频率可以不同。**

迁到二维时，统计集合可以是相邻窗口、同类材料的远处窗口或连续帧。在同一频率或子带跨样本估计，保留局部能量图才能回到空间定位。一个 FFT 系数没有提供这样的样本集合。实值带通响应若比较高斯超额峭度，常数是 3。混合两种正常材质、坏点、近零能量带、饱和亮斑都会制造虚假的尖峰。谱峭度回答“哪一带值得看”，缺少对象身份和位置判定。

| 另一种提问 | 具体分解与出处 | 何时值得借鉴 |
|---|---|---|
| 能否把若干个有方向的载波分开？ | Dragomiretskiy & Zosso，[Two-Dimensional Variational Mode Decomposition](https://ww3.math.ucla.edu/camreport/cam14-16.pdf#page=2)，UCLA CAM 14-16，2014 报告版 pp.2–4 §§2.2、3.1–3.3 式 8–9、图 1–2。2D-VMD 交替更新窄带模态与二维中心频率，约束相加重建。合成纹理分出四种图样及 DC，显微图示例为初始化做 200 次试探 | 织物斜纹、加工刀纹的方向和间距有意义时，各模态的包络、相位突变和频率漂移都可读。需选模态数，中心可能落在局部极小。分解成功也可能把目标吸进某个模态 |
| 局部起伏尺度不断变化，能否跟着它走？ | Han 等，[Hilbert-Huang Transform-based Local Regions Descriptors](https://www.dcs.warwick.ac.uk/bmvc2007/proceedings/CD-ROM/papers/paper-61.pdf#page=4)，BMVC 2007 正式版 p.4 表 1。BEMD 从局部极值插值上下包络，反复减包络均值筛出模态，再处理余项。[Fabric defect segmentation by bidimensional empirical mode decomposition](https://journals.sagepub.com/doi/10.1177/0040517513507370)，Textile Research Journal 2014，仅 screened | 可跟随弯曲、疏密可变的条纹。边界插值、稀少极值、模态混叠会改变结果。同样编号的模态在不同图上也可能对应不同尺度 |
| 光照把同一材料变成了多种亮度怎么办？ | [AHF: An Automatic and Universal Image Preprocessing Algorithm for Circular-Coded Targets Identification in Close-Range Photogrammetry under Complex Illumination Conditions](https://www.mdpi.com/2072-4292/15/12/3151)，Remote Sensing 2023 期刊 HTML §§2.1–2.2 式 1–7、§4.2.2 图 5–6。按 $I=L R$ 取对数，将慢变照明和反射率相乘变成相加，抑低频、逆变换、取指数。格点光照下圆标识别改善，完整方法还优化参数 | 暗角、渐变照明可与纹理拆开。大面积淡污也可能属于慢变部分。黑区取对数容易放大噪声，饱和和附加镜面反射违背简单乘性模型 |

<a id="s3"></a>

### S3　杂波和白化｜先决定谁能代表正常波动

**局部 CFAR。** 在待测点周围留出保护区，再向外取一圈背景。CA-CFAR 使用均值，OS-CFAR 用排序后的某个统计量。若中心目标泄漏到背景，门槛随目标一起升高。窗口太宽又会跨越材料边界。[MathWorks 2-D CFAR Detector](https://www.mathworks.com/help/phased/ref/phased.cfardetector2d-system-object.html) 在线文档，核 Training Cells、ThresholdFactor、Detect Targets in Background Noise 的五邻近目标仿真。增大保护区改善检出，示例代码中的检出率变量与末句误警表述有歧义，故只取现象。自动阈值的白高斯、平方律等条件没有随算法名称移植到视觉热图。在相关且非平稳的图上，更准确的名称是**带保护窗的局部背景比较**。

**RX 与通道白化。** 如果输入是多光谱像素或多通道特征 $x$，背景均值为 $\mu$，协方差为 $\Sigma$，常见正则化分数为

$$
d^2=(x-\mu)^\top(\Sigma+\lambda I)^{-1}(x-\mu).
$$

它等于先按背景协方差白化再求平方长度。比如正常纹理沿一个方向标准差为 10，另一方向为 1，暂忽略正则。同样偏离 3 个单位，两方向分别贡献 0.09 和 9（算例）。这给“变化虽小但异常稳定地偏离了正常关系”提供了一种表达。

- [Global and Local Real-Time Anomaly Detectors for Hyperspectral Remote Sensing Imagery](https://www.mdpi.com/2072-4292/7/4/3966)，Remote Sensing 2015 期刊 HTML §§2.1–2.2 式 2、5，§4.3 图 14–15。全局 RX 和双窗局部 RX 改变了背景总体。合成 200² 图、外窗 15，内窗从 1 增至 3、5 时，更多目标列显现。原始 [Reed–Yu 1990](https://doi.org/10.1109/29.60107) 仅 screened，公式和案例据前述全文。
- Defard 等，[PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization](https://arxiv.org/pdf/2011.08785v1#page=4)，2020 v1，pp.3–4 式 1–2、表 I–II。由正常集的**同一位置**估计多层 CNN 特征分布。MVTec AD 全类定位 AUROC / PRO，分层建模再相加 96.0 / 89.0，联合建模 97.1 / 90.8。448 维降至 100 维，随机选维为 96.7 / 90.5，PCA 为 93.5 / 85.7。保留最大方差可能牺牲对偏离有用的弱变化，具体差异也包含估计条件的影响。

三个“正常”各有含义。同图邻域提供局部光照与材质，正常图库同一位置提供工位约束，远处相似块提供同类外观。若背景样本数为 $n$ 而特征维数为 $d$，中心化样本协方差的秩最多为 $n-1$。当 $n\le d$，可用对角尺度、降维或收缩协方差，直接求逆会遇到奇异性。白化后的距离适宜作侧路分数。直接把白化向量送回冻结投影头会改变模型所依赖的通道几何。

<a id="s4"></a>

### S4　低秩、稀疏和形态分离｜先决定哪些东西可以共享一种表示

**RPCA 的关键设计是矩阵的行与列。** [Robust Principal Component Analysis?](https://arxiv.org/pdf/0912.3599v1#page=4)（Candès 等，JACM 2011，核 2009 v1 pp.4–5 式 1.1、定理 1.1）用核范数偏好低秩背景，用逐元素一范数偏好稀疏偏差，在 $X=L+S$ 下联合分解。精确恢复结论有低秩成分非相干、稀疏支撑分布等条件。同一张图按像素行列堆叠，倾斜条纹就可能占许多秩。若列是对齐的重复单元，相同正常结构才可能共享少数方向。连续漏加工、大面积污渍或周期性重复缺陷会改变这个前提。

- **工业实例。** [Double Low-Rank and Sparse Decomposition for Surface Defect Segmentation of Steel Sheet](https://www.mdpi.com/2076-3417/8/9/1628)，Applied Sciences 2018 期刊 HTML §§3.1、4.1–4.4、5.1、5.2.3 图 4。NEU 钢板斑块和划痕使用灰度、Gabor、可转向金字塔等特征，经改型分解、增强和 Otsu 分割。整条流程里已经有人为选择哪些纹理值得表示。
- **如何降低代价。** [Unmixing Incoherent Structures of Big Data by Randomized or Greedy Decomposition](https://arxiv.org/pdf/1309.0302v1#page=6)，Zhou & Tao 2013 预印本 v1，pp.6–8 式 3、5 及 Fast GoDec by Bilateral Random Projection。限定秩和稀疏元素数，交替投影，双边随机投影近似低秩步骤。预先指定稀疏量会把正常图也分出一批相对较大的残差。
- **换成几何假设。** Starck 等 [Morphological Component Analysis](https://www.math.ucdavis.edu/~saito/data/focussing/starck-etal_morph-comp-anal.pdf#page=6)，SPIE 5914，2005 作者稿 pp.5–6 §3 式 12、图 2。Barbara 图中以局部 DCT 描述纹理，以曲波和总变差约束描述分片平滑结构。划痕也能被曲波有效解释，因此除拟合余项外，各成分本身也值得观察。
- **更轻的分解。** [Cartoon+Texture Image Decomposition](https://www.ipol.im/pub/art/2011/blmv_ct/article_lr.pdf#page=2)，Buades 等，IPOL 2011 正式版 pp.2–3（印 201–202）§3 图 1。看低通前后局部总变差的相对降幅，决定原图与平滑图的混合比例，再取差得到纹理。这个近似依赖纹理比轮廓更容易被平滑消去，细线恰好处于两者交界。

<a id="s5"></a>

### S5　有参考图时，差分究竟在比较什么？

**第一层差别来自位置。** 相位相关用两幅图归一化的互功率谱，逆变换的峰给出平移。W30 在语义匹配之后做局部精化。更早的 [Simultaneous Photometric Correction and Defect Detection in Semiconductor Manufacturing](https://www.eee.hku.hk/optima/pub/conference/0601_EIa.pdf#page=2)（Shen & Lam，SPIE 6070，2006，pp.2–3、7–9，印 60700F-2–3、7–9，式 2–4、图 7–8）已经处理芯片偏移和光照。另一种容错方式见 [Defect detection in patterned wafers using anisotropic kernels](https://israelcohen.com/wp-content/uploads/2018/05/MVA_Feb2010.pdf#page=4)（Zontak & Cohen，Machine Vision and Applications 2010，pp.4–5，印 132–133，式 9、图 4）。参考邻域重建允许小范围错位，图中展示直接配准差分留下的误报。重复晶格产生多个相关峰，取最大值可能错移整整一个周期。

**第二层差别来自光学。** 天文学需要从一片固定星空找新亮点。Zackay 等 [Proper Image Subtraction: Optimal Transient Detection, Photometry, and Hypothesis Testing](https://arxiv.org/pdf/1601.02655v2#page=4)（ApJ 830, 27，2016，核 v2 pp.4–6 式 12–14 及校正项、pp.12–15 图 2–7）把新图和参考图分别卷上对方的点扩散函数，考虑光度比例后相减，再用两路噪声在各频率上的合成尺度归一化。保留差图 $D$ 供重读，点源检出则再对形状做匹配滤波。图 4 模拟两幅图高斯模糊宽度 2、3 像素和 0.3 像素 RMS 定位误差，分别展示校正前后的显著响应。关键假设有背景噪声占优和可估计的成像核。近景曲面、强高光和遮挡会让核随位置变化。

**第三层差别来自可预测性。** 用参考 $X$ 线性预测查询 $Y$，最小均方意义下的维纳频响为 $H=S_{YX}/S_{XX}$，未解释部分为 $Y-HX$。依据 [MIT 6.011, Wiener Filtering](https://ocw.mit.edu/courses/6-011-introduction-to-communication-control-and-signal-processing-spring-2010/MIT6_011S10_chap11.pdf#page=3) 2010 讲义 pp.1–3（印 195–197）§11.1 式 11.13，联合广义平稳、非因果线性估计，属教学推导来源。**一个会让残差消失的细节**　直接拿这一对图逐频点拟合 $H=YX^*/|X|^2$，每个非零 $X$ 处都有 $HX=Y$。要留住新变化，传递关系需从独立观测或多个共享统计的区域估计，待解释区域应有独立性。这一推导也适用于过于灵活的局部配准。

**只有背景的统计形状，或者有多路混合观测时**，还能沿两个方向阅读。

| 方法 | 原始做法和证据 | 迁到视觉的前提 |
|---|---|---|
| 幅度谱减法 | Boll，[Suppression of Acoustic Noise in Speech Using Spectral Subtraction](https://course.ece.cmu.edu/~ece491/homework/Boll79.pdf#page=2)，IEEE TASSP 1979，pp.2、5–6（印 114、117–118）C、F、§VI 图 4–5。以无语音区间估噪声平均幅值，观测幅度扣除后截负值，沿用观测相位。直升机噪声语音为例 | 适合有稳定干扰谱、缺少像素对应的背景。单侧相减会删掉缺失、变淡和断纹方向的证据。保留正负两路可以表达“多出”和“少了” |
| BSS / ICA | 上引 Starck 等 pp.8、12–14 §5.1 式 14–15、图 6–8，混合模型 $X=AS+N$，从多通道估计独立源。[Automatic Defect Detection of Patterned Fabric by using RB Method and Independent Component Analysis](https://research.ijcaonline.org/volume39/number18/pxc3877422.pdf#page=3)，IJCA 39(18)，2012，pp.3–4（印 54–55）图 3、7，给出织物流程和示例 | 需要多路观测对共同潜在源有不同混合比例，且源具有可区分统计。两件不同产品的照片通常缺少这项条件。多光照或多谱观测更容易写清混合假设，分离后仍有符号与排列歧义 |

<a id="s6"></a>

### S6　图信号｜让两个相距很远的相似零件互为邻居

在规则图像网格上，相邻像素的差大，往往说明跨过了轮廓。在外观相似图上，两个边缘块即使相隔半张图也能互相解释。于是**同一个正常轮廓，在空间上变化剧烈，在相似图上可以很平缓**。这给出了改变“高频”含义的途径。

对非负对称权重 $W$，令 $D$ 为度矩阵，$L=D-W$。图上总变化为

$$
\operatorname{tr}(F^\top L F)=\tfrac12\sum_{i,j}W_{ij}\|F_i-F_j\|_2^2 .
$$

$L$ 的正交特征向量给出图傅里叶基，特征值高表示沿强连接变化剧烈。只求局部解释残差，可直接算 $F_i-\sum_j W_{ij}F_j/D_{ii}$，跳过孤立点。这是随机游走拉普拉斯的一步作用。原始有向近邻图若未对称化，不能直接套用上述正交分解。理论出处为 Shuman 等 [The Emerging Field of Signal Processing on Graphs](https://arxiv.org/pdf/1211.0053v2#page=3)，IEEE Signal Processing Magazine 2013，核 v2 pp.3–4 式 3–4 和 local variation（综述定义）。

| 背景从哪里来 | 已有路径 | 何时会失灵 |
|---|---|---|
| 同图远处 | Ehret 等 [How to Reduce Anomaly Detection in Images to Anomaly Detection in Noise](https://www.ipol.im/pub/art/2019/263/revisions/2022-01-01/article.pdf#page=6)，IPOL 2019，核 2022-01-01 修订版 pp.6–13、17（印 396–403、407）§3、算法 1、4–5、8。排除局部窗口，用非局部相似块加权重建，重叠平均后取残差，再在多尺度、多通道与多个圆盘半径检验。可处理颜色和 VGG 特征 | 作者指出，混合高低对比纹理时，一套全局方差会掩盖低对比区异常。若同样的瑕疵在多个位置重复出现，它们也能相互重建 |
| 正常参考 | W05 以查询—正常参考二分图限制信息流。若参考保持固定，每个查询点只需平衡自身特征与参考邻居的加权均值。它和整图谱分解的计算路径不同 | 参考里缺少对应表面时，正常但罕见的区域也会有大位移。若邻居完全由待检信号选择，最关键的变化还可能被相似性选择抵消 |
| 更大部件或关系 | W07 的部件计数提醒我们，节点也可代表实例。边可以表示相对位置、配对关系或顺序，随后检查应出现的关系 | 单纯按外观连边会让相同零件的互换很平滑。部件身份、朝向和装配规则需要另外获得 |

<a id="s7"></a>

### S7　周期性也能当作参照｜找同一花纹在下一格应出现的位置

布面每隔若干像素出现一个亮点。把谱峰削弱，目标是消去重复背景。估计周期后对齐各单元，则能问出另一个问题，**本来应该出现亮点的地方是否空了？**

1. Hoseini 等 [Fabric Defect Detection Using Auto-Correlation Function](https://www.ijcte.org/papers/658-W10031.pdf#page=2)，IJCTE 5(1)，2013 正式版 pp.1–3（印 114–116）§§II–III 图 1、2、4。用横纵自相关峰定周期，按相同相位跨单元求均值，以分块绝对差和 Otsu 找偏离。图案与非图案织物都有图例。该做法把二维像素坐标改成了“第几个单元、单元内什么位置”。
2. Chang 等 [Fabric Defect Detection Based on Pattern Template Correction](https://doi.org/10.1155/2018/3709821)，Mathematical Problems in Engineering 2018，[核读版](https://scispace.com/pdf/fabric-defect-detection-based-on-pattern-template-correction-3wwy6ys6zr.pdf#page=4) pp.4–5 式 9、11–14，pp.6–10 §4.3 表 1 图 5。循环移位配准，多正常样本构造模板并校正残差。原始 → 改进 E-V，星纹晶格正确比例 .8559 → .9573，点纹 .9153 → .9254。该比例含正常格，后者有较多大面积人工缺陷，小白点也会误报。

**接口与限制**　自相关峰的间距和方向给出图案坐标，峰的宽度和多峰冲突也可作为匹配可信度线索。局部拉伸、透视或曲面会使周期漂移。错开一格比较可能完全漏掉错装，错开半格则可能让每个单元都显得异常。应保留模板坐标、带符号的差与原图，使后续能区分缺失、增加和错位。

<a id="s8"></a>

### S8　从点到线和区域｜怎样把弱证据积累起来

**点目标怕背景边缘，线目标怕被当成背景边缘。** 这两种形状值得分别读。

- **点的方向一致性。** [Using Double-Layer Patch-Based Contrast for Infrared Small Target Detection](https://www.mdpi.com/2072-4292/15/15/3839)，Remote Sensing 2023 期刊 HTML §2.1 式 1–7 图 2–4、§3 图 9 表 1–2。中心块同内 8、外 16 块作均值差，在每圈取最小值、两圈之间取较大者再截正，结合对向差乘积。直边通常在某一侧有一样亮的邻居，点目标有机会在所有方向上突出。五组红外序列中，序列 2 连续高亮噪点强过目标时，各法都有漏检。原算法偏亮目标，暗针孔需要反向极性。
- **形态学的背景定义。** [Dual-Structure Elements Morphological Filtering and Local Z-Score Normalization for Infrared Small Target Detection against Heavy Clouds](https://www.mdpi.com/2072-4292/16/13/2343)，Remote Sensing 2024 期刊 HTML §§3.1–3.5 式 1–4 图 2–3、§4 表 3 图 17、§5 图 18。用八方向成对结构元素估计背景，正残差连乘、局部标准化、多尺度融合。六条真实云空序列，图 18 中普通顶帽还留有云边。作者也观察到目标边缘损失，增大模板会增加误警。连乘会惩罚有一个方向响应很小的结构，长线恰好符合这一条件。
- **线的方向一致性。** Grompone von Gioi 等 [LSD: a Line Segment Detector](https://www.ipol.im/pub/art/2012/gjmr-lsd/article.pdf#page=2)，IPOL 2012 正式版 pp.2–4、16–17（印 37–39、51–52）定理 1、图 16–20。问一个细长矩形里有多少像素的方向相符。在独立均匀方向的零模型下，用二项尾概率乘检验数得到期望误警数 NFA。缓阴影叠加噪声会漏线，图中同一个小方块在 417² 全图漏检，在 28² 裁剪里却检出。检验范围改变了“偶然出现”的尺度。
- **区域能否靠共同偏离变得显眼。** Tailanian 等 [A Contrario multi-scale anomaly detection method for industrial quality inspection](https://arxiv.org/pdf/2205.11611v1#page=7)，核 2022 v1，[作者列出 2023 书章](https://mtailanian.github.io/nfa_anomaly_detection/)。pp.4–8 §§III.C–E、IV 表 II，pp.9–10 §V 表 IV。对马氏距离分别做像素、方块或四连通区域检验，区域变得更显著才继续生长。MVTec AD 五类纹理平均 ROC AUC，ResNet 像素 → 区域 .90 → .94，Gabor 像素 → 方块 .86 → .82，PCA 像素 → 方块 .83 → .83。不同形状和特征搭配各异。多光照汽车皮革例只有 5 幅图且粗标，另表的排序不宜外推。

如果所有位置都用同一个检验次数 $M$，将尾概率 $p$ 改为 $-\log(Mp)$ 对“越稀有越靠前”的顺序没有影响。能改变排序的是换背景分布、换几何支撑，或者校正不同尺度下不同的检验机会。模型可读的结果可以是中心和半径、线段端点、连通区域或带上下文的原图裁块，未必需要一张彩色热图。

<a id="s9"></a>

### S9　改变观测｜有些信号需要从采集端获得

以下研究将频率、角度或相位变成可控的实验变量。它们提供了不同类型的视觉输入。普通单帧 RGB 没有保留这些额外观测，下面分别标出所需条件。

**偏振有两种不同的用途。** [Defect Detection Method for Large-Curvature and Highly Reflective Surfaces Based on Polarization Imaging and Improved YOLOv11](https://www.mdpi.com/2304-6732/12/4/368)（Photonics 2025 期刊 HTML，§2.1 式 5、§§3.1–3.3 图 6、9）用弧光源与镜头前正交检偏压制眩光。原图与偏振图各 100 张，灰度直方图均匀性指标相对原图、HDRI 高 .31、.16。这个数衡量图像质量，检测系统还改变了网络和视角。

另一种用途是**把反射差异保留下来**。[Accurate Inspection and Super-Resolution Reconstruction for Additive Manufactured Defects Based on Stokes Vector Method and Deep Learning](https://www.mdpi.com/2304-6732/11/9/874)（Photonics 2024 期刊 HTML §§2.1–2.2 式 1–3、§4.2 图 5–7）在 Ti6Al4V 工件上采 0°、45°、90°、135° 四帧。划痕和孔洞的边沿在差分图上显眼，但有细节损失。由线偏观测可得 $S_0=I_0+I_{90}$、$S_1=I_0-I_{90}$、$S_2=I_{45}-I_{135}$，线偏振度为 $\sqrt{S_1^2+S_2^2}/S_0$，偏振角为 $\frac12\operatorname{atan2}(S_2,S_1)$。完整偏振度还涉及圆偏振量 $S_3$。暗处的分母和帧间错位都会放大误差。视觉系统可分别接收亮度、方向与偏振强度，它们和文中后接的超分网络各有贡献。

**相移偏折术利用镜面反射读出表面斜率。** [Phase Deflectometry for Defect Detection of High Reflection Objects](https://www.mdpi.com/1424-8220/23/3/1607)（Sensors 2023 期刊 HTML §§2.1–2.2 式 1–4、§3.2 式 10–12、§§4.1–4.4 图 6–11）。屏幕显示已知条纹，相机看反射。抛光金属例横竖各 4 张相移、各 6 张 Gray 码，共 20 帧。先解周期内相位，再确定所在周期，得到两个方向的梯度。污渍里仍可辨坑和划痕。后视镜双表面反射导致 256、128 显示像素周期出现伪影，案例中调至 32 才见划痕。手机玻璃例又同时显出划痕和贴膜气泡。**关键自由度是照明图案的周期**。颜色证据、表面斜率和反射层次可以交给模型联合解释。

**锁相热成像让时间频率选择深度。** [Experimental Evaluation of Pulsed Thermography, Lock-in Thermography and Vibrothermography on Foreign Object Defect (FOD) in CFRP](https://www.mdpi.com/1424-8220/16/5/743)（Sensors 2016 期刊 HTML §2、§§4.2–4.4 式 1 图 5、§§5.1–5.2 图 7–8、§6 表 4）。用调制光源加热复材，红外相机逐像素记录温度随时间的变化。相对已知激励取相位，半无限均匀体近似下热扩散长 $\mu=\sqrt{\alpha/(\pi f)}$。同一试件，3 Hz 太浅，0.6 Hz 时异物 A 清楚，0.04 Hz 时 A 消失，0.02 Hz 又受到板厚限制。按表 4 计，锁相相位与脉冲加主成分热成像均见 5/7 个层间异物，深层 F、G 都漏掉。

同篇更有启发的变化来自**移动激励位置**。振动热成像让受激缺陷局部发热，左下激励增强后仍漏 G，换右上才见全部 7 个，换右下又漏 A。这里是单试件现象。可以把一组频率、一组视角或一组激励位置视作有明确物理含义的多个视图。模型接到的除了图像，还有“在哪一种观测条件下才出现”的信息。

<a id="operators"></a>

## 4　Wave 2 对照表｜从常用处理回到具体的视觉问题

**读表方法**　先找观测条件，再看算子究竟输出图、位置、距离还是一组互补视图。域偏移指冻结 ViT 或 MLLM 接到的表示偏离预训练输入的风险。下表“低”指原图保留且信号只参与外部评分或定位，“中”指改变视野、选择分布或图像外观，“高”指直接替换 RGB、特征或引入全新模态。旁路即使不改像素，也会让下游少看某些地方。开销为算法级估计，未含视觉模型重编码、内存搬运或标定成本。

| 常用做法 → 另一种信号处理 | 场景与所需观测 | 信号放在哪里、给下游什么 | 域偏移与主要失败条件 | 开销来自哪里 |
|---|---|---|---|---|
| 固定高通 → PHOT（S1） | 单图，重复纹理中的局部异物 | 像素旁路给位置 | 低。长直纹也会被消去 | 低，一对 FFT 与局部统计 |
| 固定高通 → 谱残差（S1） | 单图，弱周期背景上的显著结构 | 像素显著图 | 低。商标、文字可能更显眼 | 低，一对 FFT 与平滑 |
| 梯度幅值 → 单演相位一致性（S1） | 弱边缘、对比度变化 | 像素级结构、方向、局部相位 | 低。正常边线和反光也能同相 | 中，多尺度带通与 Riesz |
| 全图频带能量 → 谱峭度（S2） | 多窗口或多帧，短时冲击、局部突变 | 像素或特征级选带统计，另留位置图 | 低。高光与坏点会主导四阶矩 | 中，多窗变换和矩估计 |
| 固定分带 → 2D-VMD / BEMD（S2） | 非平稳方向纹理、弯曲条纹 | 像素级模态、包络、余项 | 旁路低，模态替换高。分量可能混叠 | 高，多次频域迭代或二维曲面插值 |
| 亮度均衡 → 同态滤波（S2） | 单图，慢变乘性光照 | 照明场与校正后的图分开 | 校正图中。大块淡污与照明混淆，饱和丢失信息 | 低，对数、平滑、指数 |
| 全局阈值 → 保护窗 CFAR（S3） | 点目标、非均匀背景 | 标量响应图再评分 | 低。跨材质窗口、相邻目标污染 | 均值环低，可用积分图。排序统计更贵 |
| 向量范数 → 局部 RX（S3） | 材料通道相关的小偏离 | 特征距离 | 低。小窗高维协方差不稳 | 对角低，逐窗稠密协方差高 |
| 欧氏近邻 → 同位置白化（S3） | 稳定工位，有多张正常图 | 特征侧用背景分布打分 | 距离低，直接替换 token 高。姿态漂移会错配 | 离线拟合，每位置保存统计量 |
| PCA 重建 → RPCA / GoDec（S4） | 重复部件、对齐图栈、稀疏污染 | 像素块或特征矩阵的低秩背景与稀疏偏差 | 旁路低。重复或成片异常可能进入背景 | 高，反复低秩近似。随机投影可降成本 |
| 固定高低通 → MCA / 局部总变差分离（S4） | 非周期轮廓和纹理叠加 | 像素级纹理、主体、拟合误差 | 旁路低。细线归属会变化 | 多字典迭代高，局部混合低 |
| 坐标逐点相减 → 相位相关（S5） | 图对，位移或局部平移 | 像素或特征估位移，输出对应区域 | 叠加定位低，重采样中。注意次峰与遮挡 | 全图 FFT 低，多块多尺度增大开销 |
| 朴素差分 → 维纳预测 / 双 PSF 差分（S5） | 正常图对统计或已知光学响应 | 原图旁路，差图与形状匹配分数 | 低。拟合过强会抵消目标 | 有核时中，估核与空间变化校正更重 |
| 谱幅比 → 谱减（S5） | 有稳定背景谱，位置对应弱 | 正负谱偏差，回到图块 | 旁路低，重建替换高。相位差仍在 | 低到中，需背景统计 |
| RGB 通道拆分 → BSS / ICA（S5） | 多观测、可解释混合模型 | 源分量图和混合系数 | 直接输入高。源顺序不固定 | 中到高，白化和迭代估计 |
| 网格拉普拉斯 → 非局部图残差 / GFT（S6） | 非周期零件、远处有相似块，或有正常参考 | 特征图上输出解释残差与匹配位置 | 旁路低。错误近邻会抹掉异常或制造异常 | 主要花在找邻居。显式全谱分解高 |
| 谱峰陷波 → 同相位晶格预测（S7） | 周期稳定，需要识别缺失或错位 | 像素或特征按单元对应，带符号差 | 坐标与分数低。局部拉伸会失配 | 中，自相关、配准、单元统计 |
| 普通顶帽 → 双环对比 / 方向形态学（S8） | 极小亮点、暗孔、强直边 | 像素提议，带尺度与极性 | 原图叠加低，独立裁剪中。线状目标容易受抑 | 中，多尺度窗口与方向极值滤波 |
| 逐点取峰 → 方向或连通区域 NFA（S8） | 细长划痕、聚集的弱响应 | 线段、区域、显著性 | 低。普通棱边同样显著，零模型依赖尺度 | 中，方向统计、区域生长、多重检验 |
| 图像去眩 → 交叉偏振 / 多角偏振（S9） | 高反金属，受控光源或检偏方向 | 偏振强度图、角度、原图 | 交叉偏振图中，角度图直输高。暗处不稳 | 主要是光路与采集，解调低 |
| 明场边缘 → 相移偏折（S9） | 连续镜面，可控屏幕与相机 | 双向表面梯度、原图坐标 | 梯度图直输高。多表面反射产生伪影 | 采集高，多帧解码、标定与展开 |
| 单帧温差 → 锁相热响应（S9） | 内部缺陷，受控激励与红外序列 | 不同激励频率的幅值和相位 | 新模态高。材料和厚度限制可见深度 | 采集高，低频需更长观测 |
| 局部热图 → 部件计数、关系与位置（W07、S6） | 数量、顺序、缺装与互换 | 保留整图、实例、位置与局部证据 | 整图保留低，只有局部裁块时高。关系约束需另有来源 | 取决于实例提取、匹配和全图模型 |

计算量的尺度可用几个简单量理解。令 $N$ 为像素或 token 数，$d$ 为通道维数，$k$ 为每点邻居数。逐通道 FFT 约为 $O(dN\log N)$，多窗和多模态迭代另乘窗口或迭代因子。一个稠密协方差分解约 $O(d^3)$，每个点重新估计与复用全局分解相差很大。图残差在已有边时约 $O(Nkd)$，穷举构图约 $O(N^2d)$。显式对稠密图求全部特征向量约 $O(N^3)$。这些量解释开销来源，端到端延迟仍由实际设备、数据路径及模型调用次数决定。

### 从不同领域继续读下去

- **同一件东西，可以被消去，也可以被用来测量。** W14 把受损图拆成频带估计退化，W10 借编码痕迹识别篡改，S9 主动制造条纹来测形状。先弄清“干扰”里有没有要读的信息，再决定删去还是保留。
- **最有信息的量有时是两个结果之间的关系。** W27 看响应跟着哪套坐标移动，W30 先找同一块再估细位移，S5 进一步估计光学响应差异。它们分别解决身份、几何与成像三个层次的问题。
- **“低频”和“高频”取决于谁是邻居。** W03 给通道排序，S6 在相似部件之间连边，S7 把周期单元按同相位对齐。换一个坐标系，原来强烈跳变的正常结构也可能变得容易预测。
- **微弱证据可以靠形状、统计或观测条件累积。** S2 跨窗口找偶发冲击，S8 沿方向或区域积累，S9 比较激励条件。各自保留的附加信息是频带、几何支撑与观测条件，后续视觉模型有机会利用这些信息解释原图。

<a id="industrial-routing"></a>

## 附录　工业路由中，哪些计算值得让频域方法分担？

**先保留 ViT 原始中间特征，降低判断该用哪种选格策略的成本。** P61 花了大量时间逐块查正常库，最后只用中间层的检索结果做少数几个分支判断。频域方法值得回答的具体问题是，在相同时间内，方向、尺度或周期结构能否比直接使用原特征更可靠地判断该走哪一支？本节记录讨论中的九条思路，尚无新增实验。

### 耗时集中在哪里，去掉这一步可能损失什么？

**已有实测（local-measurement）。** [工业路由 E006 §2](../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/REPORT.md) 在 RTX 3090、Qwen2.5-VL-7B、672² 单图、576 留 192 行时，P61-160510 路由分段均值 128.6 ms，其中三层 patch 检索 75.3 ms，全部参考库搬运 28.7 ms，选格 13.4 ms。语言侧合计省 68.0 ms。单是三层检索就超过这一收益。

**原特征已有轻量用法。** [高效工业压缩 E001](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/REPORT.md) 在 Real-IAD 上测过下列方案。AP192 直接拿第 16 层特征查同相机的 6–7 张正常图，再结合模板相似度选格。P61 用第 8、16、24 层和 merger 查混合视角的 32 张正常图。merger-only 保留后者的 merger 检索与选格动作，仅靠 merger 决定分支。下表均为该实验的原结果（local-measurement）。

| 保留行数 | 方案 | 路由均值 ms | 短答端到端 P50 ms | 检出 / 96 | 误报 / 96 | 类型答对 / 96 | 位置答对 / 86 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 192 | P61 | 125.2 | 540.4 | 44 | 9 | 16 | 29 |
| 192 | merger-only | 27.0 | 436.4 | 43 | 8 | 16 | 30 |
| 192 | AP192 | 7.2 | 414.4 | 37 | 10 | 15 | 28 |
| 72 | P61 | 118.7 | 510.6 | 60 | 12 | 20 | 34 |
| 72 | merger-only | 19.6 | 402.6 | 57 | 14 | 18 | 31 |
| 72 | AP192 | 7.1 | 390.3 | 47 | 16 | 16 | 34 |

计时取 672²、末位投影、自然短答。[分段均值](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/results/real-time/stage-costs/costs.csv)取 fixed=0，[端到端中位数](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/results/real-time/qa-main/latency.csv)取 48 件实物、142 题正反两轮，每臂各配自己的 Full。质量取 design 组，[二元判分](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/results/real-quality/binary.csv)用统一 Full 阈值（all / common），[类型与位置](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/results/real-quality/quality.csv)看可见缺陷的生成答案（visible / generated）。[正常库与校准](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/REALBANK.md)有差异，P61 用库内整图留一，merger-only 另用独立正常图。表中差距包含校准、参考范围及策略的影响。

**判断（workspace-inference）。** 192 行时，merger-only 与 P61 各项计数相差至多 1，仍需看同一批题上各自救回、丢失了哪些答案。72 行时，merger-only 少检出 3 张、多误报 2 张，类型和位置分别少答对 2、3 题。这一档更适合追问中间层提供了什么信息。AP192 的速度说明直接用原特征也可以很轻，但它同时换了库和选格规则。

### 保留中间层，具体能改哪一步？

[E001 实现版本](https://github.com/Westlife-Engineering/VTC-Research/tree/8be43645613902da13275b6482a7358d49aabaf5/topics/projects/efficient-industrial-vtc/experiments/E001-lightweight-routing/bank) · [router.py 的 capture_blocks、_patches、BankRouter.route](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/router.py) · [policy.py 的 policy](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/policy.py)。以下为静态读码推断（workspace-inference）。

1. 视觉塔照常前向。P61 从原激活取出三层 patch，恢复空间顺序，分别查正常库。每层得到一张异常图。
2. 三张图和 merger 异常图共同判断整图风险、低风险时的选格方式。高风险时，三层图还决定异常证据是集中还是分散。
3. 确定动作后，选格器用 merger 的异常分、相似度和按需计算的残差或局部校准值。固定这些输入、预算、动作及并列处理，改变中间层的打分方式仍会选到相同的行。语言模型收到原 merger 行与原位置。

因此可以先问，用同一批原特征做少量正常原型匹配，能保住多少决策？这仍能识别“局部很平滑，但材质与正常样本不同”的情形。只读高频的方案会漏掉这一类信息。

### 有中间层频域先例，为什么还要保留原特征对照？

**原文证据（primary-paper，partial）。** [W02 FE-CLIP，ICCV 2025 正式版，图 2–4、表 3](https://openaccess.thecvf.com/content/ICCV2025/papers/Gong_FE-CLIP_Frequency_Enhanced_CLIP_Model_for_Zero-Shot_Anomaly_Detection_and_ICCV_2025_paper.pdf#page=6) 在多个视觉块的 patch 网格上做局部 DCT，将学到的分支输出加回原特征。MVTec AD 像素 AUROC 从卷积适配器的 89.0% 到局部频率统计适配器的 91.5%，双适配器为 92.6%。它使用带标注的源域训练，比较的是异常分割。另见 [W23 CLSE](#group6)，它用跨层谱变化选原 token，裁剪发生在语言模型内。两篇分别支持特征分析和谱选点，尚缺直接验证免训练频率统计替代 P61 正常库检索的证据。

**2×2 的等价关系（workspace-inference）。** 令一个 merger 格内的四个原 patch 向量按行排列为 $a,b,c,d$，均值为 $\bar x$。正交归一的二维 2×2 DCT 与单级 Haar 具有相同的基（可差排列与符号）。三个细节系数是 $h_x=(a-b+c-d)/2$、$h_y=(a+b-c-d)/2$、$h_d=(a-b-c+d)/2$。由正交性可得

$$
\|h_x\|^2+\|h_y\|^2+\|h_d\|^2
=\sum_{i=1}^{4}\|x_i-\bar x\|^2,\qquad (x_1,x_2,x_3,x_4)=(a,b,c,d).
$$

若只取总能量，直接算局部离差就能得到同一分数。左右分界和上下分界可以有相同的总能量，分开保留横纵响应才看得出朝向。若四个向量一起发生相同偏移，三个细节系数都不变，原特征与正常原型的距离却可能变大。**有理由单独研究的是方向、跨尺度关系或相对正常纹理的偏离。** 方向差分也能提取其中一部分信息，应与频域实现同预算比较。

### 九条讨论记录

下表保留初议时的分组。效率描述指可能省去的操作，精度栏列出判断依据和失效条件。此前将前三项保精度机会评为“较高”或“中高”，依据来自去掉三层检索后的整体结果。E001 未测这些替代信号，故将保精度判断修订为待验证。全表为 workspace-inference，均未实测新方案。

| 初议顺序 | 方向 | 可能省掉什么 | 最值得查清的问题 |
|---|---|---|---|
| 第一批 | merger-only 加中间层局部频率统计 | 用原激活的方向、尺度统计替代三层逐块全库检索 | 对照原特征原型、局部离差和方向差分。只有总能量时直接算离差即可 |
| 第一批 | 建模正常频率分布 | 用正常样本各方向、尺度响应的中位数与离散度替代高维 patch 库 | 规则纹理的异常方向容易解释。换相机、姿态或反光时，正常分布可能整体移动 |
| 第一批 | 频率粗筛，再做少量精确 patch 检索 | 仅为可疑或不确定区域查原特征库 | 同检索量比较 merger 粗筛。未查区域仍影响全图均值与集中度，填零会改变分支 |
| 第一批 | merger 异常图的频率与形态 | 只分析现成的 24×24 分数图，免取中间层旁路 | 同一组分数排成一条线或散成一片，原集中度相同。比较自相关、连通性与方向谱能否区分有用结构 |
| 并列对照 | 精确检索工程优化 | 常驻参考库、预归一化、减少同步与中间矩阵读写 | 对齐近邻、分支和最终索引，计入常驻显存与切换产品的代价。仅消除搬运仍有检索开销 |
| 并列对照 | 原特征的少量原型、低维投影或近似检索 | 减少参考条目、内积维数或查找次数 | 优先看保留原通道的少量原型。罕见正常外观被合并时可能增加误报 |
| 第二批 | 频域残差替代 merger 残差多样性 | 减少参考近邻方向与残差相似度计算 | 空间高通可能把不同材质的相似边缘当成同一证据。此处占时较小 |
| 暂缓 | 频域方法替代双轨贪心 | 减少高风险且证据集中时的两路前缀比较 | E006 两版 P61 路由均值仅差 4.6 ms，且同时变了门控。可节省量需单独测量 |
| 独立长期方向 | 频域引导的视觉塔前置压缩 | 在更早阶段减少视觉塔本身的计算 | 早期删掉的微小缺陷和上下文难以补回。另与等时缩图、原特征早筛比较 |

**判断是否值得保留频率分支。** 在相同参考权限、校准数据、保留行数和端到端时延下，先看相对原特征方案多救回和多丢失哪些题，再看相同误报水平下的检出、类型和位置。分支一致率用于定位原因。若普通原型或差分能取得相同结果，就沿用更简单的实现。
