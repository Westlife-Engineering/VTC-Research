# 从图像金字塔到视觉语言接口

**同一输出槽数可以对应三种不同的信息来源。** ViTDet 从同一张末层图生成多种预测尺度。Qwen3-VL 在同一个采样格上取不同深度。Fourier Compressor 在同层格上选择频率子空间。只有第一种生成了多种空间步幅，只有第二种直接访问早期视觉状态。判断一种方法时应沿图像到输出追踪每次采样，再看解码器能访问哪张图。[ViTDet](https://arxiv.org/pdf/2203.16527v2#page=5) · [Qwen3-VL](https://arxiv.org/pdf/2511.21631#page=24) · [Fourier](https://arxiv.org/pdf/2508.06038v3#page=7)

## 阅读与计量约定

深读扩展见[逐篇消融与附录](01B-DEEP-ABLATION-DOSSIER.md)。本索引保留 70 篇定位阅读口径。

检索截至 2026-12-02。使用 arXiv 分版本作者稿、CVF、ECCV、ICLR、IEEE/作者托管原刊、官方仓库与已有双库线索。三组独立扩展术语分别为 `Laplacian / feature pyramid / simple feature pyramid / wavelet / small objects`、`multiscale / intermediate layers / connector / DeepStack / frequency / visual token`、`industrial defect / gauge reading / anomaly localization / shallow features`；另沿直接引文和方法名追查。按论文身份合并预印与正式版。以下正文行一律为定位阅读 `partial`，所核范围列在链接前，未另列的附录本轮未读。论文结果标作 `primary-paper`，配置换算的网格、相减所得差值、导师问题的解读为 `workspace-inference`。未列的专项速度或工业切分是本轮所核页无该口径，不能据此断言整篇未报。传统检测/分割的 LLM 槽、工业基准的网络层号和未压缩 VLM 质量差均不适用。H、W 指输入像素，高宽须按实际 padding 取整。

## 一　有重建定义的分解，与有监督的检测尺度

| 原文与核读位置 | 实际深度、网格及融合 | 实证、反例与本题关系 |
|---|---|---|
| Burt & Adelson，《The Laplacian Pyramid as a Compact Image Code》，IEEE TCOM 1983，印 533–540，§§II–III，式 1–4、图 6–10。[原刊](https://cs.nyu.edu/~fergus/teaching/comp_photo/readings/BurtAdelson1983-LaplacianPyramid.pdf#page=2) | 固定 5×5 滤波后隔点取样；原文边界下第 j 级尺寸为 ((H−1)/2ʲ+1) × ((W−1)/2ʲ+1)。本级减去下一层展开值，存差值和最粗图。 | 逐级加回可重建。图 8–9 的两张图估计码率分别为 1.58、0.73 bit/pixel。码率收益包含量化与编码，保全差值本身有冗余。 |
| Mallat，《A Theory for Multiresolution Signal Decomposition》，IEEE TPAMI 1989，印 679–687，§§III–V、式 34–42、图 12–16。[原刊](https://www.di.ens.fr/~mallat/papiers/MallatTheory89.pdf#page=6) | 可分离的正交滤波器组，每级输出四张约 H/2×W/2 的 LL/LH/HL/HH，继续分解 LL。 | 图 14 给出重建。在相容边界下，粗格与三方向带合计原标量数。丢系数和如何组织 LLM 槽要另行指定。 |
| Lin 等，FPN，CVPR 2017，v2 pp.3–7，图 2–3、表 1–3。[全文](https://arxiv.org/pdf/1612.03144v2#page=3) | ResNet C2–C5 为各 stage 最后输出，步幅 4/8/16/32；横向 1×1 加自顶向下最近邻 2×，3×3 输出 P2–P5，RPN 可添 P6。 | COCO RPN 表 1，1k proposals，C4→FPN 小目标 AR 32.0→44.9；表 2 固定完整 FPN 的 RPN proposals，用完整融合的 P2 单层检测 AP 33.4，全层 33.9。提议与最终检测对尺度的依赖不同。 |
| Li 等，ViTDet，ECCV 2022，v2 pp.4–11、15，表 1、附 A.2。[全文](https://arxiv.org/pdf/2203.16527v2#page=5) | 1024 输入、patch16，末层 64²。用转置卷积、原尺度及 maxpool 生成 256²/128²/64²/32²；单层生成细格仍受原采样限制。 | ViT-L Mask R-CNN box/mask AP：末层单尺度 51.2/45.4，跨阶段 FPN 54.4/48.4，末层 Simple Pyramid 54.6/48.6。检测头的按尺度分配有独立价值，精细外观证据来源仍须另测。 |
| Liu 等，Swin Transformer，ICCV 2021，v2 pp.3–9，图 3、表 1–4。[全文](https://arxiv.org/pdf/2103.14030v2#page=3) | Swin-T 四段 2/2/6/2 blocks；224 图由 4×4 patch 得 56²，每次 2×2 拼接再投影，得 28²/14²/7²。窗口移动发生在层内。 | Cascade Mask R-CNN，DeiT-S→Swin-T box/mask AP 48.0/41.4→50.5/43.7，10.4→15.3 FPS。两系统的连接和骨干同时变化；移窗也有单独的消融。 |
| Yao 等，Wave-ViT，ECCV 2022，v1 pp.5–14，式 1–3、图 3、表 1/3/5。[全文](https://arxiv.org/pdf/2207.04978v1#page=6) | 步幅 4/8/16/32。块内先将通道缩至 C/4，每个 Haar 子带为 H/2×W/2×C/4，拼接、卷积生成粗 K/V；保留原格 Q，另用 IDWT 生成局部路径。 | 图 3 Small 的池化/卷积/DWT/DWT+IDWT 为 82.0/82.0/82.5/82.7 ImageNet top-1，3.9/4.0/4.3/4.3 GFLOPs。可逆性限于投影后完整四带，不能推广到整个 block。 |

## 二　直接关联的频域压缩及跨层近邻

| 原文与阅读位置 | 层、空间与预算 | 结果和适用范围 |
|---|---|---|
| Wang 等，Fourier Compressor，ECCV 2026，同身份作者稿 v3，§§3–5、表 3；并核本地会议版 pp.4–7。[v3 表 3](https://arxiv.org/pdf/2508.06038v3#page=10) | 单视觉输出格逐通道 DCT，截矩形低频，在小格做 iDCT。LLaVA-1.5 的 24²→16²/12² 是进 LLM 的 44.4%/25%。LLaVA 特征选取由宿主决定，“末段”指模型给接口的视觉输出。 | 表中 7B 原生 576 与适配 256/144 的八项平均均 64.6，TextVQA 却为 58.2→56.0/54.7。表注基线多数引自原作，属于报告值的对照。此表未测 Qwen 工业误差，也没有隔离适配训练。 |
| Zhong 等，Braco，NeurIPS 2026，同身份 v2 pp.4–8、17–20，式 11–13、表 1/4。[原页](https://arxiv.org/pdf/2609.35232v2#page=6) | 24² 单输出格，固定 C² 低频 + S 个 sparsemax 原格加权和；投影前 K=4/9/16/25。小预算送系数，25 档的 16 个骨架槽做 iDCT。 | 表 1：576→25，归一化平均 100→95.2，TextVQA 58.0→52.3，从视觉塔到单图 prefill 67.25→41.03 ms；同 25 槽 TokenPacker 为 94.2、53.3、38.40 ms。表内已有任务与时延次序反转。 |
| Zeng 等，WaveZip，2026 预印 v2 pp.3–6，式 16、表 1–2。[原页](https://arxiv.org/pdf/2607.23265v2#page=5) | 单帧格做空间 db4 子带处理，时间 Haar 与冻结问帧打分支配逐帧预算，64 帧，B=ρNv。需计问帧评分、空间重建与实际保留数。 | OneVision-7B 三视频集，20% 槽平均 60.6，归一化 102.7%；Qwen2.5-VL 同 20% 为 57.4、96.6%。说明收益依宿主；视频时间分配与图像小波不可合并归因。 |
| Chen 等，CLSE，2026 作者稿 v1 pp.3–8，§§3–4、表 1/3。[原页](https://arxiv.org/pdf/2606.24165v1#page=5) | 用语言解码器状态的频谱变化给原 token 打分，首个语言层已见全长后裁剪；计的是留下的原位置。7B 576→192/128/64；多图块 LLaVA-NeXT 2880→320。 | 后者 OCRBench 51.7→41.4，整体归一化 94.7%。跨层频谱打分已有直接近邻，作为“保原位”的对手。 |
| Ouyang 等，LFM，CVPR 2026，PDF p.4（印 39178）§3.2 式 4–7、图 2 与表 2。[原页](https://openaccess.thecvf.com/content/CVPR2026/papers/Ouyang_Language-guided_Frequency_Modulation_for_Large_Vision-Language_Models_CVPR_2026_paper.pdf#page=4) | ViT-L 多组中间层在 P² 格上做语言引导频谱调制，iFFT 后仍为 h×w；图 2 对照 6/12/18/24 层。 | 原文用语言条件卷积等价式解释调制。表 2 同时有不同分辨率、数据量与语言底座；不能由这张表推出频谱调制会缩短序列。 |
| Chen 等，F2Net，CVPR 2026，印 13277–13282，§3、表 3–6。[原页](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_F2Net_A_Frequency-Fused_Network_for_Ultra-High_Resolution_Remote_Sensing_Segmentation_CVPR_2026_paper.pdf#page=8) | 面向原图分割，全分辨率结构支路与降采样低频局部/全局支路交互，训练含跨频对齐与梯度平衡，输出稠密图。 | 表 6 简单加法 74.6 mIoU、45.2 GFLOPs；融合选择改变结果。遥感密集预测可用于界定双流先例，语言槽数不适用。 |
## 三　其他经典骨干与尺度融合对照

| 原文、实际读页 | 路径、结果及解释 |
|---|---|
| Liu 等，PANet，CVPR 2018，v4 pp.3–7，图 1–2、表 1–4。[PDF](https://arxiv.org/pdf/1803.01534v4#page=3) | P2–P5 步幅 4/8/16/32；从 N2=P2 逐级 stride-2 卷积与同格 P 相加，各尺度 RoIAlign 可再聚合。表 3 增底向上路径 mask AP 35.7→36.4，独立框小目标 AP 24.2→23.3。高分路径的收益取决于任务和头。 |
| Tan 等，EfficientDet，CVPR 2020，v7 pp.3–8，图 2–3、表 4–6。[PDF](https://arxiv.org/pdf/1911.09070v7#page=3) | P3–P7 步幅 8–128，双向传递，以非负归一化权重加和并做可分离卷积。表 5 D3 重复 FPN 42.29 AP，BiFPN 等权 43.94、带权 44.39；后两行隔离学习权重。 |
| Wang 等，HRNet，《Deep High-Resolution Representation Learning》，TPAMI 2021，v2 pp.3–4、10–12，图 2–5、表 13。[PDF](https://arxiv.org/pdf/1908.07919v2#page=3) | 步幅 4/8/16/32 并行至深处，反复交换。V2 对齐到 stride4 后拼接，V2p 由融合图再造多尺度。表 13 HRNetV2p-W48 与 R101 检测 AP 41.8/39.8、V100 每图 0.116/0.087s。深层可持续持有细格。 |
| Wang 等，PVT，ICCV 2021，v2 pp.4–10，图 3–5、表 8/11。[PDF](https://arxiv.org/pdf/2102.12122v2#page=4) | 四级步幅 4/8/16/32，SRA 在层内缩 K/V，Q 保持当前格。RetinaNet 短边 800 时 R50/PVT-S 为 36.3/40.4 AP，V100 55.9/76.9ms；后者短边改 640 为 38.7 AP、51.7ms。需要同像素和等时两种对照。 |
| Liu 等，ConvNeXt，CVPR 2022，v2 pp.5–8、11，图 4、表 3/9。[PDF](https://arxiv.org/pdf/2201.03545v2#page=5) | T 四段 3/3/9/3 块，4×4 patchify，三次 2×2 stride-2 conv；输出宽度 96/192/384/768。级间归一化影响训练。Cascade Mask R-CNN 中 Swin-T 与 ConvNeXt-T 都得 50.4/43.7 box/mask AP，A100 12.2/13.5 FPS，属系统比较。 |
| Vasu 等，FastViT，ICCV 2023，v2 pp.3–5、8、12，图 3、表 2/3/10、附 B.1。[PDF](https://arxiv.org/pdf/2303.14189v2#page=4) | 两次 stride2 stem，之后四段 stride 4–32。浅段 RepMixer，SA/MA 的末段引入注意力；推理折叠部分训练分支。Mask R-CNN R50→SA12 得 38.0→38.9 box AP；512 图仅骨干在 iPhone 12 Pro 8.7→5.6ms。 |
| Chen 等，OctConv，ICCV 2019，v2 pp.3–7、12，式 4、表 2–3。[PDF](https://arxiv.org/pdf/1904.05049v2#page=3) | 同层通道分给 H×W 与 H/2×W/2，四向交换，平均池化和最近邻处理跨格流。ResNet50 α 为 0/.5/.75 时 top-1 77.0/77.3/76.6，CPU TVM 115/74/61ms。频率按表征所用格距解释，训练没有施加带间正交约束。 |
| Li 等，MViTv2，CVPR 2022，v2 pp.3–7、12，表 1/5/9。[PDF](https://arxiv.org/pdf/2112.01526v2#page=3) | Small 四段 1/2/11/2 块，224 图为 56²至7²，Q pooling 决定换尺度，K/V另池化。表 9 同一 MViTv2-S 单用末层→FPN，box AP 47.0→49.9，276→326 GFLOPs；ViT-B 分别 45.1→46.6，725→879。 |

## 四　多模态模型如何把多层或多格交给语言模型

| 原文、实际读页 | 特征来源、格与融合 | 下游证据、预算及反例 |
|---|---|---|
| Qwen Team，Qwen3-VL Technical Report，2025，PDF pp.3–4、24，图 1、表 12。[PDF](https://arxiv.org/pdf/2511.21631#page=24) | 同一 ViT 的三层分别合并 2×2 邻格，按视觉 token 位置加到 LLM 早期三层；主序列等长。各公开尺寸见[源码表](03-QWEN-DEEPSTACK-AND-INDUSTRIAL-DATA.md)。 | 内部 15B-A2B、200B 预训练 token，无后训练，平均 74.7→76.0，OCRBench 81.0→83.6，TVQA 80.6→80.5。不能移作 2B/4B 工业收益。 |
| Cao 等，MMFuser，ICPR 2026；此处核 2024 作者稿 2410.11829v1，pp.4–7，图 3、表 II/IV–VI。[PDF](https://arxiv.org/pdf/2410.11829#page=7) | CLIP-L/14@336，第 23 层作 Q，第 3/8/13/18 层作 K/V，跨注意与可变形注意整合于同 24² 格，576→576。 | 7B 区域描述 CIDEr 37.2→39.7，指代定位 P@.5 51.7→57.4；13B TextVQA 61.3→59.9。同网格取层是独立变量。 |
| Xu 等，LLaVA-UHD，作者稿 v1（ECCV 2024 正式版第一作者 Guo，同一工作），pp.5–9，图 4、表 1–4。[PDF](https://arxiv.org/pdf/2403.11703v1#page=8) | 不等长切片共享 CLIP-L/14，Perceiver 为各片生成固定查询槽，按原布局排列并配全局图。v1 为 64×(片数+1) 槽；ECCV 正式版 §3.2 每片 144 槽，正式表 1 的 TextVQA 为 67.0。 | v1 表 2，LLaVA1.5→UHD TextVQA 61.3→67.7；报告 15.50→14.63 TFLOPs；UHD 换 MLP 为 113.65 TFLOPs、66.9。最大尺寸表 1 与正文写作 672×1008/1088，引用以各自位置为准。 |
| Pan 等，FMVR，CVPR 2026 Findings，v1 pp.3–6、15–16，表 1–3、附表 11。[PDF](https://arxiv.org/pdf/2603.11220v1#page=5) | 对池化与输入减池化的分量学习调制，配合多预算训练；24² 格输出 12²/6²/3²/1²。 | 同一 FMVR 的 576→144，平均 64.7→63.8，TextVQA 57.8→55.5；同 144 槽 M³ 62.5，FMVR 63.8。真实空间池化+训练是直接对手。 |
| Interpreting DeepStack-Style Vision-Language Models，2026 预印 v1 pp.2–4、37，图 2、表 1、附 J。[PDF](https://arxiv.org/pdf/2611.25713v1#page=2) | 分别替换主路和后注入支路的图像，保持原接口与位置。 | Qwen 8B/32B 颜色冲突实验中替换主路有 65%–74% 目标翻转，替换 later 为 0。模糊主路可改变对细纹的依赖，短文本/文档恢复有限。不能外推一般识字结果。 |
| Li 等，TokenPacker，IJCV 2025，v2 pp.4–9、14，表 1–3/A1–2。[PDF](https://arxiv.org/pdf/2407.02392v2#page=5) | 336 图 stride14 的第 23 层插值得粗 Q，第 12/16/22/23 层同格局部邻域作 K/V。24²→12²/8²/6²。 | 7B 576→144，六项均值 62.0→62.8，GQA 表 1 为 62.0→61.9，表 3 同预算作者行记 61.8。表 A1 TextVQA 单 23 层 56.5，常用四层 57.2，另一四层 56.3。文中 TPS 为 LLM 吞吐，训练式局部聚合须列为主对照。 |
| Meng 等，原始 DeepStack，NeurIPS 2024，作者稿 pp.4–9、17，图 2、算法 1、表 1–4。[PDF](https://arxiv.org/pdf/2406.04334#page=4) | 336 主图，672 高分图切成四张 336，每路 24²；DeepStack-L 把高分邻点按偏移送入早期 LLM 层，DeepStack-V 在视觉侧融合。输入源共 2880 个视觉向量，语言上下文 576。 | 7B DeepStack-V vs LLaVA-1.5 同规模训练数据，DocVQA 28.1→41.0。表 4 过浅的高分特征亦可较差。Qwen3 同深度注入思路使用不同输入拓扑。 |
| Tong 等，Cambrian-1，NeurIPS 2024，v2 pp.12–15、46–47，图 8、表 4–6。[PDF](https://arxiv.org/pdf/2406.16860v2#page=14) | CLIP、SigLIP、DINOv2 与 ConvNeXt 各自编码；SVA 粗查询按位置访问多塔邻域。ConvNeXt 四段对齐至 96² 通道拼接，典型 24² 个查询。 | 表 5 同 36 槽，SVA/插值+MLP 的 OCR&Chart 31.4/28.1。跨塔及头共同影响结果，评估区域可寻址融合时要保留此对照。 |
| Xing 等，PyramidDrop，CVPR 2025，v2 pp.4–8，表 1–4/7。[PDF](https://arxiv.org/pdf/2410.17247v2#page=5) | 视觉普通编码，四段语言层递减原 token。举例 576→288→144→72；应以表内的分层位置/平均值报告预算。 | 表 2 跨层平均 192，平均 69.4→67.2，TextVQA 58.2→56.5。此处“金字塔”描述 LLM 的计算深度。 |
| Shi 等，Eagle，ICLR 2025，作者稿 v2 pp.3–6，图 2、表 2–5。[PDF](https://arxiv.org/pdf/2408.15998v2#page=5) | 多塔不同输入，对齐到 32² 后按通道拼，也可沿 token 拼接。CLIP-L/14@448 本身就是 32²。 | 表 4 双塔通道/序列拼接 1024/2048 槽，OCRBench 681.5/690.5，吞吐 47.3/46.1 TPS。增加槽数和增加来源可分别作用。 |
| Tong 等，Eyes Wide Shut / MMVP，CVPR 2024，v2 pp.2、6–7，图 7、表 1–3。[PDF](https://arxiv.org/pdf/2401.06209v2#page=7) | 按 CLIP/DINO 表示的可分性选择图像对；两塔同 stride14，224/336 图分别 16²/24²，交错或特征混合。 | LLaVA-1.5 336/576 槽对 I-MoF 224/512 槽，MMVP 24.7→28.0，另一 LLaVA 评测 84.7→82.7。模型、输入与训练改变，只作视觉错误诊断。 |
| Cai 等，Matryoshka Multimodal Models，ICLR 2025 正式 pp.4–9，表 1–5。[PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/722fcbc1a6667f2075d75ea79a1b3552-Paper-Conference.pdf#page=6) | 同一末段图逐级平均池化 24²→12²→6²→3²→1，多预算联合训练，推理只用一个尺度。 | 表 1 同一 M³ 的 576→144 槽，MMBench 65.9→66.4、TextVQA 60.6→59.7。表 4 的直接池化缺少同样的训练经历。 |
| Vasu 等，FastVLM，CVPR 2025，印 19770–19776，§3、图 2/5、表 4–6。[PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Vasu_FastVLM_Efficient_Vision_Encoding_for_Vision_Language_Models_CVPR_2025_paper.pdf#page=7) | FastViTHD 末段 stride64，512/768/1024 输入产生 8²/12²/16² 原生槽，末图接 MLP。 | 表 6 0.5B 系统比较，OneVision 最高 7290 槽与 FastVLM 256 槽，DocVQA 70.0/61.0，视觉塔参数 430M/125M；正式补充表 9 的视觉编码为 2721.4/116.3 ms，LLM prefill 为 11402.4/50.5 ms。TTFT 14124/166ms 为 MacBook Pro M1 Max 上分测编码与 prefill 加总的估计。 |

## 五　工业条件下，哪类细节会影响决策

数据集的任务标注、模型输入和按件切分分列于[静态资产表](03-QWEN-DEEPSTACK-AND-INDUSTRIAL-DATA.md)。以下测量来自各论文。像素 AUROC、区域重叠、是否检出一个零件缺陷和数值读数是不同终点。

| 论文与实际读段 | 特征、实证与限制 |
|---|---|
| Roth 等，PatchCore，CVPR 2022 pp.3–7，§§3.1、4.3–4.4，图 4、表 4–5。[PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf#page=3) | 常用 WideResNet stage 2/3，224 图约 28²/14²，局部均池、粗图插值到细格。表 4 的 WRN101、280 输入，2+3 与 1+2+3 的图 AUROC 为 99.4/99.2，像素 98.2/98.4。表 5 压到 1% 的是正常记忆库，含骨干单图 0.60→0.17s；查询图空间格不变。 |
| Jeong 等，WinCLIP，CVPR 2023 pp.4–8、补充 pp.1–2，表 4/6/8。[PDF](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf#page=8) | ViT-B/16+，240 图为 15²；2²、3² patch 窗口逐 patch 滑动，聚合窗口 CLS 及整图得分。表 8 MVTec 像素 AUROC/PRO，末层 patch 22.4/2.3，tiling 77.9/57.5，WinCLIP 85.1/64.6；G4dn 单图 95.5/1442.1/389.4ms。窗口覆盖、CLS 对齐与聚合都有变化。 |
| Zhou 等，AnomalyCLIP，ICLR 2024，§§3–4.3、图 2、表 4，附 A/D。[PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/d7b50b8ac2c781a12f26155f48310d8d-Paper-Conference.pdf#page=7) | ViT-L/14 以 518² 输入抽 6/12/18/24 层，均 37²；DPAM、多层概率图相加。表 4 T4 在 MVTec 上像素 AUROC 90.0→91.1、PRO 81.1→81.4。作者 2025-04-13 修复多层输出相同的问题，论文、修复代码与旧权重对应仍待核。[修复公告](https://github.com/zqhang/AnomalyCLIP) |
| Tang 等，DeepPCB，2019 预印 v1 pp.2–4，图 3、表 1–2。[PDF](https://arxiv.org/pdf/1902.06197v1#page=4) | 配准的 640² 模板与待测图用共享 VGG-tiny，末图差分再做多尺度池化。表中 GPP max/avg mAP 98.6/97.1，完整 F1 98.2、SSD-FPN 95.8。模板自带先验且数据含人工缺陷。 |
| Yan 等，HTA-Det，Complex & Intelligent Systems 2026，图 1/4、表 3–6。[出版正文](https://link.springer.com/article/10.1007/s40747-026-02326-z) | 不同尺度以动态上采样、3D 跨尺度卷积和门控融合。其 DeepPCB 划分 1200/150/150 与原稿 1000/500 有别，不能把两篇报告的检测增益直接相减。 |
| Bergmann 等，MVTec AD，CVPR 2019 pp.2–6，§§3–4。[PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf#page=3) | 5354 图，10 个对象类、5 个纹理类；正常训练与正常/异常测试，同类缺陷掩码。可以测定位，跨类泛化需要重划。 |
| Bergmann 等，MVTec LOCO AD，IJCV 2022，数据及饱和 PRO 协议。[正文](https://link.springer.com/article/10.1007/s11263-022-01578-9) | 5 类 3644 图，包含结构缺陷与数量/相对位置错误。后者检验过度强调局部纹理是否损伤全局关系。 |
| Zou 等，VisA，ECCV 2022，§§3、5。[PDF](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136900389.pdf) | 12 对象含 4 类 PCB，9621 正常、1200 异常，图级与像素标注。1-class 与 2-class 训练监督不同，不能混排。 |
| Wang 等，Real-IAD，CVPR 2024 pp.4–7，图 3、表 2。[PDF](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_Real-IAD_A_Real-World_Multi-View_Dataset_for_Benchmarking_Versatile_Industrial_Anomaly_CVPR_2024_paper.pdf#page=6) | 30 类、约 15 万张、多件各五视角，缺陷面积约占 0.01%–6.75%。受测模型常用 224/256 输入，表 2 跨方法平均图 AUROC 从 MVTec 97.9 至本库约 85。需把同件各视角绑组。 |
| Heckler-Kram 等，MVTec AD 2，IJCV 2026，§§3–6、图 5–6、表 7/11–12。[正文](https://link.springer.com/article/10.1007/s11263-026-02743-0) | 八场景高分图，含光源变化与极小缺陷，私测部分保密。PatchCore 从 256² 改为原宽高各半，私测 AU-PRO@0.05 28.8→62.3；该指标为曲线部分面积。输入采样足以大幅改变结论。 |
| MMAD，ICLR 2025，正式版图 1、表 1。[PDF](https://openreview.net/pdf/8aa3adee6094aea85a72cb545bacff4023e6af1f.pdf) | MVTec AD/LOCO、VisA、GoodsAD 的 8366 图，39672 道选择题，7 子任务。GPT-4o 平均 74.9%。同图多题与母库重叠，系统答题指标须与工业阈值召回分开。 |
| Lin 等，MeasureBench，CVPR 2026，§§2–4、图 5、表 1–3。[PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Lin_Do_Vision-Language_Models_Measure_Up_Benchmarking_Visual_Measurement_Reading_with_CVPR_2026_paper.pdf#page=4) | 1272 真实+1170 合成，含模拟盘、数字屏及线性量具。真图盘面 Qwen3-VL-8B 14.5、Qwen2.5-VL-7B 13.8；前者单位准确率 94.0 而总体 15.3。可定位读数失败，尚无隔离视觉层的消融。 |
| Howells 等，CVPR Workshops 2021 pp.3–8，表 1/4。[PDF](https://openaccess.thecvf.com/content/CVPR2021W/MAI/papers/Howells_Real-Time_Analogue_Gauge_Transcription_on_Mobile_Phone_CVPRW_2021_paper.pdf#page=7) | 两个 192² MobileNetV2 分别看整图与从原图重裁的表盘，后者像素采样更密。iPhone 11 端到端约 25 FPS，成功返回 88%，返回帧平均满量程误差 3.0%。同尺寸输入也能包含不同细节。 |
| Leon-Alcazar 等，WACV 2024 pp.3–7，表 1–2。[PDF](https://openaccess.thecvf.com/content/WACV2024/papers/Leon-Alcazar_Learning_to_Read_Analog_Gauges_from_Synthetic_Data_WACV_2024_paper.pdf#page=6) | 12K 合成图训练分割与三角度头；Howells 原标 6 表均值角 MAE 7.30° 对既有 9.49°。作者修订两段视频标签后大骨干 4.94°；旧方法缺少相同修订下重测。 |
| Reitsma 等，ICRA 2024，作者稿 v1 pp.2–6，图 2–3、表 I–VI。[PDF](https://arxiv.org/pdf/2404.08785v1#page=5) | 找盘后以 448² 输入 DINOv2 关键点头，结合针分割、椭圆拟合、刻度 OCR 与数值回归；正面/倾斜 OCR 失败比例 40%/57.5%。只报成功样本误差会掩盖覆盖率。 |
| Wang 等，DialBench，2025 预印 v1 §§3–5、式 1–9、表 2/4–7。[正文](https://arxiv.org/html/2511.21982v1#S4) | 224² 图，早中晚同格 16²×1408，拼接后用模板注意力与 MoE。表 5 基线/KFM-only/完整模型 1% 容差准确率 51.2/58.3/62.4，归一化平均误差 0.114/0.056/0.063。表 7 A800 单图 605.6/580.1/688.0ms。层号、最终槽数所核段未报，多部件增益不可拆。 |
| SyncG，Scientific Data 2026，数据记录及表 3–4。[PDF](https://www.nature.com/articles/s41597-026-07308-x_reference.pdf#page=10) | 2 万可控合成图，标盘框、针 mask/角、刻度与文字。跨到实表 A/B 误差 0.54/0.63%，C/F 为 0.95/2.53%，均非所有表最优。合成干预和真实泛化应分别报告。 |
| Qwen 工业读表适配，2026 预印 v1 §§3–6、表 3/6/7。[全文](https://arxiv.org/html/2608.17723v1#S5) | Qwen2.5-VL-7B、20 epoch QLoRA。私有 SE with range 子集，清洁/三级 Gaussian blur 满量程归一误差 4.43%/19.92%。证明成像条件能改变结果，同协议 VTC 和层消融未做。 |
| Wu 等，WDAM，Neural Networks 2026，作者稿 pp.5–10，图 4、表 6–7。[PDF](https://arxiv.org/pdf/2603.02964#page=9) | DWT 四带加权、iDWT 返回原格。表 6 PatchCore ensemble 加 WDAM，图 AUROC 99.5→99.0、像素 98.2→98.3。可把原格增强作为小波支路的控制。 |
| Gardner 等，WE-PaDiM，IEEE Access 2026，作者稿 pp.4–11，式 2–5、表 1–3。[初稿 v1](https://arxiv.org/pdf/2508.16034v1#page=5) · [正式版](https://doi.org/10.1109/ACCESS.2026.3669882) | 对 CNN 多层分别 DWT、选子带、插值对齐并通道拼接，做逐位高斯异常检测。作者初稿 v1 分别优化所得图/像素 AUROC 最优均值为 99.32/92.10；正式版分别为 99.32/96.65，对应不同配置。工业“跨层×子带”已有先例，短语言接口仍是另一个问题。 |
| Zhao 等，FO-PaDiM，Biomimetics 2026，§§3–6。[正文](https://www.mdpi.com/2313-7673/11/11/776) | 224 图、ResNet18 约 56²/28²/14²，七种取层组合、两档通道；类内合成 dev 选层。八类中六类选单层，两类选多层，图 AUROC/F1 为 .8676/.8079。选择方法及类别限制外推。 |
## 六　用于区分因果的补充正文

| 一手出处 | 结构、关键消融与边界 |
|---|---|
| Zhang，ICML 2019，v2 pp.3–7，图 4–6、表 2。[PDF](https://arxiv.org/pdf/1904.11486v2#page=3) | 在 stride-2 前做 stride1 运算与 BlurPool，同样输出 H/2×W/2。ResNet50 的 ImageNet-P raw mFR 7.92，矩形2/三角3/二项式5依次 7.71/7.05/6.90。分类稳定性支持测试平移，细缺陷召回需另测。 |
| Fujieda 等，Wavelet CNN，2018 预印 v1 pp.3–6，图 1、表 1–3。[PDF](https://arxiv.org/pdf/1805.08620v1#page=3) | 逐级 stride2 将图像 DWT 接入同格卷积层。DTD 分类用 2/3/4/5 级为 34.0/35.2/35.6/35.6%。更多级可饱和。 |
| Rippel 等，Spectral Representations，NeurIPS 2015，pp.4–7，算法 1–2、图 2/4。[PDF](https://proceedings.neurips.cc/paper_files/paper/2015/file/536a76f94cf7535158f66cfbd4b113b6-Paper.pdf#page=4) | 同层 M×N 做 DFT、矩形频截、共轭修正与小格 iDFT。图 4 在等自由度下对自然图，归一化重建误差优于 maxpool。已有同层谱池化先例；重建误差并非下游定位误差。 |
| Do & Vetterli，Framing Pyramids，IEEE TSP 2003，印 2329–31、2334 定理 3、2335–38，图 1/3/6/8。[PDF](https://minhdo.ece.illinois.edu/publications/pyramid.pdf#page=1) | LP 保全格残差与下采样近似，2D 每轴对半、深链的总系数趋 4HW/3。可精确合成；一般预测算子可以不是投影；双正交条件可给斜投影，正交情形要求自伴幂等。图 6 的 Barbara 例中，开环量化的重建 SNR 依合成方式，闭环相同。 |
| Wang 等，CARAFE，ICCV 2019 pp.3–6，图 2–3、表 2。[PDF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Wang_CARAFE_Content-Aware_ReAssembly_of_FEatures_ICCV_2019_paper.pdf#page=3) | 内容生成归一化邻域核，同层上采样 ×2。Faster R-CNN 最近邻/双线性/CARAFE 的 APs 21.3/21.0/23.1。学习式空间对手能明显强于固定插值。 |
| Yang 等，QueryDet，CVPR 2022，v2 pp.3–8，图 3、表 1/3/4。[PDF](https://arxiv.org/pdf/2103.09136v2#page=4) | P2–P7 粗 QueryHead 指向下层四个格点，在真实细格稀疏计算检测头。表 3 高分稠密→CSQ 的 APs 24.64→24.33、整检测 4.85→14.88 FPS。仅加 P2 可使 APs 22.64→21.94。 |
| Chen 等，YOLOF，CVPR 2021 pp.2、4–8，图 1/3/5、表 1/3/4。[PDF](https://openaccess.thecvf.com/content/CVPR2021/papers/Chen_You_Only_Look_One-Level_Feature_CVPR_2021_paper.pdf#page=6) | 图 1 改来源 C3/4/5→C5，保留 P3–P7 输出时 35.9→35.0 AP，输出只用 P5 时 23.9→23.7。完整 YOLOF 仅 stride32 C5 配空洞卷积与匹配；与 RetinaNet+ 总 AP 同为 37.7，APs 22.2→19.1。 |
| Yao 等，Dense Connector，NeurIPS 2024 正式 pp.3–8、16–18，图 2、表 1–3/6–7。[PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/3a10c46572628d58cb44fb705f25cbbf-Paper-Conference.pdf#page=7) | 同一 24² 格，SCI 拼 8/16/24 层通道；STI 池化前两路再沿序列拼，576→720；DCI 对 1–12/13–24 分组均值再按通道拼，576 不变。表 1 DCI 对基线 GQA 62.0→63.8，TextVQA 58.2→59.2。表 3 再池化成 144 槽后 TextVQA 58.1。 |
| Shi 等，S²，ECCV 2024，v2 pp.3–6、图 3、表 1。[PDF](https://arxiv.org/pdf/2403.13043v2#page=6) | 同一视觉塔编码多种图像尺度，将高分图切片再拼成整图特征；下采样到共同格并按通道拼。LLaVA 表 1 由 336 到最大 1008，语言格仍 24²。7B V* 属性 43.5→51.3、相对位置 56.6→61.8，TextVQA 58.2→61.0。§3.1 另有从低分图上采样的模型容量实验，不能将其当作取得新像素证据。 |
| Zhang 等，LLaVA-UHD v2，AAAI 2026，作者稿 v2 pp.3–9、图 2–4、表 1–3。[PDF](https://arxiv.org/pdf/2412.13871v2#page=5) | CLIP-L/14@336 的末层 24² 与独立 RGB 纹理输入，经 VDIM 生成 48²/96²，再由 Hiwin 分层窗口压为每片 144 个查询。表 2 基线→VDIM→Hiwin→组织，DocVQA 56.7→60.2→65.0→66.0，HRBench 45.6→43.9→48.9→49.0。需分别识别原图侧路与插值产生的格。 |
| LLaVA-UHD v3，ECCV 2026，v1 pp.4–9、14，表 4、附 A.1.1。[PDF](https://arxiv.org/pdf/2511.21150v1#page=9) | 1024²，基线 p16，4096→1024 槽，233ms；同 p16 在 #4/18 两次平均池化至 256 槽，82ms、OCR&Chart 61.8→53.4；细化 patch 嵌入（RPE，p8）配 #4/18/27 三段 WTC，16384→4096→1024→256，160ms，OCR&Chart 64.6。单 A100-80G、BF16、FA2、100 次，TTFT 包括视觉与 prefill。改变 patch 和插点产生明显不同结果。 |
| Li 等，LLaVA-OneVision，TMLR 2025，作者稿 v3 pp.3–5、11，图 1–3、表 3、附 A。[PDF](https://arxiv.org/pdf/2408.03326v3#page=4) | SigLIP /14@384 各片 27²，加全局 729；AnyResMax-9 将局部总量限制在 9×729，最高 7290 视觉槽。表 3 的 7B SI/mixed DocVQA 86.9/90.7 同时变更训练混合。 |
| FreqFusion，2024 作者全文 §IV、表 XII。[全文](https://arxiv.org/html/2408.12879#S5.SS5) | 在深粗层动态低通上采样，同时增强浅细层高频、学习偏移。SegNeXt-T、ADE20K 基线 41.1，加低通 42.0，再加高通 42.9，再加偏移 43.5 mIoU。已有跨深度频率融合先例；分割未给 LLM 槽。 |
| Lin 等，Multi-Layer Visual Feature Fusion，CVPR 2025，pp.2–7，图 1–3、表 1–5。[PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Lin_Multi-Layer_Visual_Feature_Fusion_in_Multimodal_LLMs_Methods_Analysis_and_CVPR_2025_paper.pdf#page=6) | 同图同格，24 块视觉塔/24 层 MobileLLaMA；表 1 Triple 取 3/18/24。表 2 加 Pre-Cross 后 OCRBench 239→261，TextVQA 35.47→34.42；表 3 全层内加，平均 48.51→48.06。层多与效果无单调关系。 |
| Shen 等，Multimodal Language Models See Better When They Look Shallower，EMNLP 2025 pp.2–7，图 1–4、表 1–2。[PDF](https://aclanthology.org/2025.emnlp-main.339.pdf#page=7) | 同格按 1–12、13–20、21–24 分组，各自单独训练轻量投影头。表 2 第一训练规模 #3/#18/#23/#24 的 OCRBench 28/200/233/197；另两种规模 #18 与 #23 的次序反转。浅层几何与语言可读性要分别测量。 |
| Mixture of Layers，2026 预印 2610.09440，pp.3–7，图 1、表 1。[PDF](https://arxiv.org/pdf/2610.09440#page=6) | 按文本为同位 patch 在不同层上做 top-k 路由，每 patch 仍出一槽。MoLpatch 在 Vicuna13B 的 V* 从 71.43 到 84.87，在 Llama3-8B-V 从 54.62 到 52.52。应设等槽路由对手。 |
## 七　浅录视野池

下表为正文矩阵以外的检索入口。标记 `screened` 的工作只用于辨别邻近课题，未用其摘要支撑结果数值。另有工业标题索引供复查。覆盖截至检索日可见记录；未系统纳入非英语工业会议、私有产线、2026 年 12 月 2 日以后的预印本。

| 子题 | 题名与原始入口 |
|---|---|
| 经典尺度与稠密预测 | [U-Net](https://arxiv.org/abs/1505.04597) · [SSD](https://arxiv.org/abs/1512.02325) · [PSPNet](https://arxiv.org/abs/1612.01105) · [DeepLabv3](https://arxiv.org/abs/1706.05587) · [Dilated Convolutions](https://arxiv.org/abs/1511.07122) · [SNIP](https://arxiv.org/abs/1711.08189) · [SNIPER](https://arxiv.org/abs/1805.09300) · [AutoFocus](https://arxiv.org/abs/2102.05646) · [Learn To Downsample](https://arxiv.org/abs/2109.11071) · [TridentNet](https://arxiv.org/abs/1901.01892) · [LapSRN](https://arxiv.org/abs/1704.03915) |
| 检测头与层次骨干 | [NAS-FPN](https://arxiv.org/abs/1904.07392) · [Feature Pyramid Transformer](https://arxiv.org/abs/2007.09451) · [RetinaNet](https://arxiv.org/abs/1708.02002) · [SEPC](https://arxiv.org/abs/2005.03101) · [PVTv2](https://arxiv.org/abs/2106.13797) · [SwinV2](https://arxiv.org/abs/2111.09883) · [MViT](https://arxiv.org/abs/2104.11227) · [Focal Transformer](https://arxiv.org/abs/2107.00641) · [EfficientFormer](https://arxiv.org/abs/2206.01191) · [Hiera](https://arxiv.org/abs/2306.00989) |
| 频率与采样 | [Scattering](https://arxiv.org/abs/1203.1513) · [Adaptive Polyphase Sampling](https://arxiv.org/abs/2011.14214) · [WTConv](https://arxiv.org/abs/2407.05848) · [WaveCLIP](https://arxiv.org/abs/2509.21153) |
| 图像和分块接口 | [LLaVA-HR](https://arxiv.org/abs/2403.03003) · [PIIP](https://arxiv.org/abs/2501.07783) · [MG-LLaVA](https://arxiv.org/abs/2406.17770) · [Monkey](https://arxiv.org/abs/2311.06607) · [TextMonkey](https://arxiv.org/abs/2403.04473) · [Zoom-Refine](https://arxiv.org/abs/2506.01663) · [OneVision-1.5](https://arxiv.org/abs/2509.23661) · [PTP](https://arxiv.org/abs/2509.15704) · [OneVision-2](https://arxiv.org/abs/2605.25979) |
| 前沿检索 | [Where to Connect?](https://arxiv.org/abs/2611.06844) · [Seeing Before Answering](https://arxiv.org/abs/2608.16263) · [Mema](https://arxiv.org/abs/2603.00655) · [ResVision](https://arxiv.org/abs/2611.26318) · [DeepStack transport](https://arxiv.org/abs/2609.01200) · [Middle-Layer Attention](https://arxiv.org/abs/2608.06411) · [CAR](https://arxiv.org/abs/2611.29489) · [Glance then Select](https://arxiv.org/abs/2611.20006) · [InSituMeasure](https://arxiv.org/abs/2609.04014) · [What Does a Zoom Actually Add?](https://arxiv.org/abs/2611.26904) |
| 空间重建与检测头 | [PointRend](https://openaccess.thecvf.com/content_CVPR_2020/html/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.html) · [DetectoRS](https://openaccess.thecvf.com/content/CVPR2021/html/Qiao_DetectoRS_Detecting_Objects_With_Recursive_Feature_Pyramid_and_Switchable_Atrous_CVPR_2021_paper.html) · [Dynamic Head](https://openaccess.thecvf.com/content/CVPR2021/html/Dai_Dynamic_Head_Unifying_Object_Detection_Heads_With_Attentions_CVPR_2021_paper.html) · [Adaptive Wavelet Pooling](https://proceedings.mlr.press/v130/wolter21a.html) · [WaveCNet](https://openaccess.thecvf.com/content_CVPR_2020/html/Li_Wavelet_Integrated_CNNs_for_Noise-Robust_Image_Classification_CVPR_2020_paper.html) · [DySample](https://openaccess.thecvf.com/content/ICCV2023/html/Liu_Learning_to_Upsample_by_Learning_to_Sample_ICCV_2023_paper.html) |
| MLLM 高分与动态获取 | [AnyRes / LLaVA-NeXT](https://llava-vl.github.io/blog/2024-01-30-llava-next/) · [HiRes-LLaVA](https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_HiRes-LLaVA_Restoring_Fragmentation_Input_in_High-Resolution_Large_Vision-Language_Models_CVPR_2025_paper.pdf) · [ConvLLaVA](https://github.com/alibaba/conv-llava) · [MobileVLM V2](https://github.com/Meituan-AutoML/MobileVLM) · [Granulon](https://openaccess.thecvf.com/content/CVPR2026/papers/Mao_Granulon_Awakening_Pixel-Level_Visual_Encoders_with_Adaptive_Multi-Granularity_Semantics_for_MLLM_CVPR_2026_paper.pdf) · [ApET](https://openaccess.thecvf.com/content/CVPR2026/html/Ma_ApET_Approximation-Error_Guided_Token_Compression_for_Efficient_VLMs_CVPR_2026_paper.html) · [AdaptVision](https://openaccess.thecvf.com/content/CVPR2026/html/Lin_AdaptVision_Efficient_Vision-Language_Models_via_Adaptive_Visual_Acquisition_CVPR_2026_paper.html) · [TransPrune](https://openaccess.thecvf.com/content/CVPR2026/html/Li_TransPrune_Token_Transition_Pruning_for_Efficient_Large_Vision-Language_Model_CVPR_2026_paper.html) |
| 工业补检标题（题录线索，机制待核） | PaDiM、MSFlow、UniAD、RD4AD、DeSTSeg、AnomalyDINO、Dinomaly、PromptAD、AdaCLIP、GCAD、IM-IAD、GAUREAD、MeterFL、Gauge Reconstruction Network。公开性和测试划分以资产表逐项核对为准。 |

本矩阵中已能直接对比同格取层、生成多尺度、真实细像素与同层变换。**截至本次检索，未取得同一个小 Qwen、同工业划分、同中度预算和训练暴露下这四路的质量与实测时间。** 胜负记为“无法判定”。
## 核读定位与数量

正文六组分别为 6、6、8、13、21、16 篇，按独立工作计 **70 篇**；另有 **58 个带原始入口的浅录条目**和 14 个待核的工业检索题名。频率调制与跨层融合横跨组别，计数按台账出现的一行计一次。表格中的句子最后说明它对导师问题的作用；数据集本身没有模型层深、步幅与推理槽数，工业检测器通常没有语言槽。

独立回核每个正文行至少一个方法或结果原页，核心 20/20，其余按组 50/50。以下补录较难从 HTML 或图表入口定位的 PDF 页。期刊印刷页另标“印”。逐字段未知处沿用首节证据约定，速度在所核结果表没有同边界数字时不可补算。

| 核查组 | 可直接回读的位置与比较边界 |
|---|---|
| 经典对照 | Burt pp.3、7–8；Mallat 印 685–687 图 12–15；FPN p.6 表 1/2；ViTDet p.8 表 1；Swin p.7；Wave-ViT pp.5、7、13–14；Do 印 2334 定理 3、2337 图 6。 |
| 频域 | Fourier v3 p.10 表 3；Braco v2 pp.5–7 及 pp.22–23 计时协议；WaveZip pp.4–6；CLSE pp.7–8；LFM 正式 p.4；F2Net 正式 p.8 表 6；FreqFusion pp.13–14。 |
| MLLM | Qwen3 v1 p.24；MMFuser pp.5–7；UHD 初代 p.8；Dense Connector pp.4、6–8、16；S² pp.3–4、6；UHD v2 pp.4–6、8；UHD v3 pp.4–5、9；TokenPacker v2 pp.4–5、7、14；M³ 会议版 p.6。 |
| 工业 | [VisA 作者稿](https://arxiv.org/pdf/2207.14315#page=3) pp.3、8；[MMAD 正式版](https://proceedings.iclr.cc/paper_files/paper/2025/file/d91ffbe9c126765755ff52d36b715683-Paper-Conference.pdf#page=7) pp.2、7；WinCLIP p.8；PatchCore p.7；AnomalyCLIP pp.8、14；HTA-Det p.9；MVTec AD 2 pp.12、15–16（TESTpriv 与 TESTpriv,mix 是两列）；MeasureBench pp.3–6；DialBench pp.5、8；SyncG pp.10–11；WE-PaDiM pp.7–10。 |

书目补注：Wave-ViT 的 ECCV 正式题名是 *Wave-ViT: Unifying Wavelet and Transformers for Visual Representation Learning*；PyramidDrop 正式题名是 *Conical Visual Concentration for Efficient Large Vision-Language Models*；初代 UHD 作者稿及正式版的署名关系见[版本排重表](05-MLLM-CLASSIC-INGEST-CANDIDATES.md)。
