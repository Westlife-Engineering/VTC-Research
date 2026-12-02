# MLLM 经典论文 · 选文与正式入库

2026-12-02，用户授权本路直接入库。14 个学术身份中，10 个由本路负责原件及唯一页，另 4 个已由同日平行路线优先认领。下表记录选文决定；完成状态在本文顶部和[权威状态](STATUS.md)同步，以 MLLM 实时登记为准。正式版本、作者、归属与经典性理由见后表。

| 归属 | 来源 ID 与论文 |
|---|---|
| 本路独占 | S084 Perceiver、S085 RoFormer、S086 Matryoshka Representation Learning、S087 FlexiViT、S088 RoPE-ViT、S089 ElasticTok、S090 Discrete Cosine Transform、S091 BERT、S092 Fourier Features、S093 ToMe |
| 复用方向 2 身份 | S061 DynamicViT、S062 TokenLearner |
| 复用方向 3 身份 | S077 Cambrian-1、S082 LLaVA-UHD |
| 本来已登记的研究种子 | S035 Braco、S036 Fourier Compressor、S037 QueCC、S038 MQT-LLaVA、S039 HTC-VLM、S048 PPE、S054 Matryoshka Multimodal Models 等，沿用原来源页 |

**最终验收：S084–S093 均已完成原件、精读、主题整合及独立复核，状态为 read / complete。** 复用项的本路验收快照为 DynamicViT (S061，complete)、TokenLearner (S062，complete)、Cambrian-1 (S077，complete)、LLaVA-UHD (S082，complete)。

## 实际归档与复用的唯一来源页

Perceiver、RoFormer、RoPE-ViT 和 ToMe 使用核对过版本号的作者预印本。DCT 保存 TU Berlin 课程镜像所留的四页期刊原件。其余五篇采用正式论文集 PDF。每个链接指向该学术身份的唯一来源页，页内可跳转原始 PDF 核对图表和版本。表中区分本路归档和复用他路已有分工。

| 来源 | 责任 | 归档版本或复用关系 |
|---|---|---|
| [S084 Perceiver](../../../MLLM/wiki/papers/architecture/multimodal-backbones/Perceiver.md) | 本路正式摄入 | arXiv:2103.03206v2, 2021-06-23 |
| [S085 RoFormer](../../../MLLM/wiki/papers/architecture/language-backbones/RoFormer.md) | 本路正式摄入 | arXiv:2104.09864v5, 2023-11-08 |
| [S086 Matryoshka-Representation-Learning](../../../MLLM/wiki/papers/vision/representation/Matryoshka-Representation-Learning.md) | 本路正式摄入 | NeurIPS 2022 official proceedings |
| [S087 FlexiViT](../../../MLLM/wiki/papers/vision/representation/FlexiViT.md) | 本路正式摄入 | CVPR 2023 CVF accepted-version PDF |
| [S088 RoPE-ViT](../../../MLLM/wiki/papers/vision/representation/RoPE-ViT.md) | 本路正式摄入 | arXiv:2403.13298v2, 2024-07-16 |
| [S089 ElasticTok](../../../MLLM/wiki/papers/efficiency/context-compression/ElasticTok.md) | 本路正式摄入 | ICLR 2025 official proceedings |
| [S090 Discrete-Cosine-Transform](../../../MLLM/wiki/papers/vision/representation/Discrete-Cosine-Transform.md) | 本路正式摄入 | IEEE Transactions on Computers 1974 journal PDF, Internet Archive capture of TU Berlin course mirror (2016-12-08) |
| [S091 BERT](../../../MLLM/wiki/papers/architecture/language-backbones/BERT.md) | 本路正式摄入 | NAACL 2019 ACL Anthology proceedings |
| [S092 Fourier-Features](../../../MLLM/wiki/papers/vision/representation/Fourier-Features.md) | 本路正式摄入 | NeurIPS 2020 official proceedings |
| [S093 ToMe](../../../MLLM/wiki/papers/efficiency/context-compression/ToMe.md) | 本路正式摄入 | arXiv:2210.09461v2, author-designated ICLR 2023 final version |
| [S061 DynamicViT](../../../MLLM/wiki/papers/vision/representation/DynamicViT.md) | 复用方向 2 | 沿用另一方向已登记的工作身份 |
| [S062 TokenLearner](../../../MLLM/wiki/papers/vision/representation/TokenLearner.md) | 复用方向 2 | 沿用另一方向已登记的工作身份 |
| [S077 Cambrian-1](../../../MLLM/wiki/papers/architecture/multimodal-backbones/Cambrian-1.md) | 复用方向 3 | arXiv:2406.16860v2 |
| [S082 LLaVA-UHD](../../../MLLM/wiki/papers/architecture/visual-interfaces/LLaVA-UHD.md) | 复用方向 3 | ECCV 2024 proceedings（ECVA PDF） |

## 选文时的查重快照

| MLLM 只读文件 | 2026-12-02 实查 SHA-256 |
| --- | --- |
| `maintenance/source-registry.json` | `65523a264f9d47658441995482d7c65d15944d5849b7268686bf0ec017ce7ce7` |
| `wiki/index.md` | `f517760a7cea2879785c9c19d264f73de468a9ab3e428eafc581afbb8def7350` |
| `workflows/taxonomy.yaml` | `b1fd4bc4997754ee312a57dd002e9e840f775d3171b78c2b5ae1dad13790cbb9` |

登记 55 个不同标题、身份键及唯一来源页路径，S001–S055 均为 `read / complete`，页面都存在。类型为论文或报告 50、综述 2、讲义 1、官方文档 2。Wiki 索引有 55 个来源条目，另有 21 个知识主题或总览，共 76 页。登记的主题整合关系 203 条，Raw 文件树 381 个文件。源文件与知识页均通过只读查询核查。

对候选的正式标题、预印本题名或常用简称，执行 Unicode 规范化、小写和去标点匹配，再对照登记身份键、全文中的 DOI/arXiv（忽略版本后缀并另记精确版本）、Wiki 索引显示名、来源页 slug/路径和 frontmatter aliases。登记 v1 无独立作者字段，作者使用正式 PDF/出版页与预印本身份页交叉核对，并回读同名家族已有来源页。在原 S001–S055 快照中，14 项均无命中的登记标题、工作标识或唯一页别名。表中“引用/提及”记录正文中另行定位的证据。表内 PDF 页码从第一页计，期刊印刷页码另注；链接给出实际核读版本。目录以 MLLM Vault 根为准，按 `raw/papers/<方向>/<简称>.pdf` 与 `wiki/papers/<方向>/<简称>.md` 镜像保存，主题采用已存在的入口。

## 身份、版本和选文依据

| 论文身份、版本及参考文献 | 原页证据与入选理由 | 查重及建议落点 |
| --- | --- | --- |
| **Perceiver: General Perception with Iterative Attention**。Andrew Jaegle、Felix Gimeno、Andy Brock、Oriol Vinyals、Andrew Zisserman、Joao Carreira。ICML 2021，PMLR 139:4651–4664。arXiv:2103.03206v2 的 Brock 写作 Andrew，Vinyals 与 Zisserman 排序互换，同一工作。 | 正式版 pp.2–3，Fig.1、§3。位置、模态特征随每个输入单元携带，cross-attention 把大输入压到固定潜变量组。能建立「有类型的异构输入 → 潜变量同构汇总」原理。S016 的 Perceiver Resampler 是 Flamingo 针对视觉接入的实例。 [PMLR](https://proceedings.mlr.press/v139/jaegle21a.html) · [正式 PDF](https://proceedings.mlr.press/v139/jaegle21a/jaegle21a.pdf) · [arXiv](https://arxiv.org/abs/2103.03206) | S016 Wiki 正文描述 Perceiver Resampler，Perceiver 本篇在选文时尚无独立页。Perceiver IO（arXiv:2107.14795）是另一篇。建议 `architecture/multimodal-backbones`，实质整合到 `wiki/architecture/Visibility-and-Connections.md`，区分潜变量视觉骨干与既有语言骨干的桥接。 |
| **RoFormer: Enhanced Transformer with Rotary Position Embedding**。Jianlin Su 等六人，arXiv:2104.09864v5；Neurocomputing 568:127063，2024，DOI `10.1016/j.neucom.2023.127063`。出版页 Murtadha Ahmed 排在第二，预印本 Ahmed Murtadha 排在第四，另有 Bo Wen/Wen Bo 书写变化。 | arXiv v5 pp.4–5，§3.2、Fig.1。旋转作用在 Q、K，点积表达相对位置差。提供 Qwen M-RoPE 与频率坐标编码比较的语言端参照，实验域是长文本分类。 [期刊](https://www.sciencedirect.com/science/article/abs/pii/S0925231223011864) · [arXiv](https://arxiv.org/abs/2104.09864) · [v5 PDF](https://arxiv.org/pdf/2104.09864v5) | S003 讲义页明确提及。S027/S028 的 M-RoPE 与交错分配是模型报告所述扩展。建议 `architecture/language-backbones`，整合 `wiki/architecture/Visibility-and-Connections.md` 与 `wiki/foundations/Formalization.md` 的位置和可见性接口。 |
| **Matryoshka Representation Learning**。Aditya Kusupati、Gantavya Bhatt、Aniket Rege 等 11 人，NeurIPS 2022，DOI `10.52202/068431-2192`，arXiv:2205.13147v4。 | 正式版 pp.3–4，§3、Eq.(1)。前缀截断沿同一 embedding 的**特征维度**，用多个嵌套维度共同训练。与单权重多预算视觉接口共享的是训练结构，可供区分 feature dimension、token length 与分支配比三个轴。ElasticTok 正式版 p.9 §5 直接引用。 [论文集](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract-Conference.html) · [正式 PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/c32319f4868da7613d78af9993100e42-Paper-Conference.pdf) · [arXiv](https://arxiv.org/abs/2205.13147) | 区别于 S038 MQT-LLaVA（Hu 等，2405.19315）和 S054 M³（Cai 等，2405.17430）。建议 `vision/representation`，整合 `wiki/efficiency/Compression-Information-and-Utilization.md` 的多预算监督比较及 `wiki/vision/Objectives-and-Transfer.md`。 |
| **FlexiViT: One Model for All Patch Sizes**。Lucas Beyer、Pavel Izmailov、Alexander Kolesnikov 等 10 人，CVPR 2023:14496–14506，arXiv:2212.08013v2（2022 首发）。 | CVF 版 pp.1–4（印刷 pp.14496–14499），Fig.1、§§2–3。训练随机抽 patch size，给不同空间网格调整位置参数与 patch embedding；PI-resize 提供共享权重下的输入离散化范例。 [CVF 论文集](https://openaccess.thecvf.com/content/CVPR2023/html/Beyer_FlexiViT_One_Model_for_All_Patch_Sizes_CVPR_2023_paper.html) · [正式 PDF](https://openaccess.thecvf.com/content/CVPR2023/papers/Beyer_FlexiViT_One_Model_for_All_Patch_Sizes_CVPR_2023_paper.pdf#page=2) · [arXiv](https://arxiv.org/abs/2212.08013) | S004 ViT 是底座，S005 SoViT、S006 NaViT 各研究不同的模型形状或 packing。建议 `vision/representation`，整合 `wiki/vision/Resolution-and-Token-Budget.md` 的「固定输入分辨率，改变 patch size」轴。 |
| **LLaVA-UHD: An LMM Perceiving Any Aspect Ratio and High-Resolution Images**。正式版 Zonghao Guo、Ruyi Xu、Yuan Yao 等 9 人，ECCV 2024，DOI `10.1007/978-3-031-73010-8_23`。arXiv:2403.11703v1 为 Ruyi Xu、Yuan Yao、Zonghao Guo 等 10 人，包含正式版未列的 Maosong Sun；同一工作的两个版本。 | ECCV 版 pp.6–9，Fig.4、§§3.1–3.3。全局低分辨率视图、随比例切片及共享 resampler，并用逗号分同行视图、换行分视图行，是异质视图组织送 LLM 的可核参照。结果使用 Vicuna-13B。 [ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/11080_ECCV_2024_paper.php) · [正式 PDF](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11080.pdf) · [arXiv](https://arxiv.org/abs/2403.11703) | S001 综述 Wiki 第 65 行转述。S023 LLaVA-1.5 和 S024 LLaVA-NeXT 说明各有独立身份。建议 `architecture/visual-interfaces`，整合 `wiki/vision/Resolution-and-Token-Budget.md` 和 `wiki/architecture/Visibility-and-Connections.md`，从全局/切片视觉预算追到布局序列。 |
| **Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs**。Shengbang Tong、Ellis Brown、Penghao Wu 等 14 人，NeurIPS 2024，DOI `10.52202/079017-2771`，arXiv:2406.16860v2。第 11 作者在会场页为 Austin Wang、arXiv 为 Ziteng Wang，核对版本时保留双写法。 | 正式版 pp.7–8，§3、Fig.7。SVA 以带空间组织的 latent queries cross-attend 多编码器网格，可在 LLM 不同层注入。适合与 DeepSeek-VL 的双通道视觉融合对照，定位对齐到底发生在视觉输入、连接器还是语言层。 [论文集](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html) · [正式 PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/9ee3a664ccfeabc0da16ac6f1f1cfe59-Paper-Conference.pdf) · [arXiv](https://arxiv.org/abs/2406.16860) | S031 DeepSeek-VL、S025 InternVL 的来源身份独立。实际沿用 S077 的 `architecture/multimodal-backbones`，整合 `wiki/architecture/Visibility-and-Connections.md`，与 S031 详细比较融合后的地址与注入。 |
| **Rotary Position Embedding for Vision Transformer**。Byeongho Heo、Song Park、Dongyoon Han、Sangdoo Yun，ECCV 2024，DOI `10.1007/978-3-031-72684-2_17`，arXiv:2403.13298v2，常用名 RoPE-ViT。 | ECCV 版 §3、Fig.2，以及多分辨率对照 §4.1，PDF pp.9–11；按空间轴分配旋转与混合 2D 方向构成可比较实现。原验证是分类、检测、分割的视觉骨干实验。 [Springer](https://link.springer.com/chapter/10.1007/978-3-031-72684-2_17) · [正式 PDF](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01584.pdf) · [arXiv](https://arxiv.org/abs/2403.13298) | Qwen 报告、PPE、RoFormer 与该项各有独立身份。建议 `vision/representation`，整合 `wiki/vision/Resolution-and-Token-Budget.md`，关联 `wiki/architecture/Visibility-and-Connections.md` 的语言入口位置。 |
| **ElasticTok: Adaptive Tokenization for Image and Video**。Wilson Yan、Volodymyr Mnih、Aleksandra Faust、Matei Zaharia、Pieter Abbeel、Hao Liu。ICLR 2025，arXiv:2410.08368v2（2024 首发）。 | 正式版 pp.3–5，§§3.1–3.2、Fig.2。训练时截尾 mask 令不同长度前缀可用，推理从重建阈值搜索所需长度。用它区分单权重适配、预算目标和部署求值开销，评测对象包括图像/视频重建。 [论文集](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5e6cec2a9520708381fe520246018e8b-Abstract-Conference.html) · [正式 PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/5e6cec2a9520708381fe520246018e8b-Paper-Conference.pdf) · [arXiv](https://arxiv.org/abs/2410.08368) | S038、S054 的预算适配是各自不同工作。建议 `efficiency/context-compression`，整合 `wiki/efficiency/Compression-Information-and-Utilization.md` 区分重建阈值和下游答题损失，关联 `wiki/efficiency/Resource-Ledger.md` 比较预算搜索开销。 |

## 可配读摄入

| 论文身份、版本及参考文献 | 原页证据与入选理由 | 查重及建议落点 |
| --- | --- | --- |
| **Discrete Cosine Transform**。Nasir Ahmed、T. Natarajan、K. R. Rao，IEEE Transactions on Computers C-23(1):90–93，1974，DOI `10.1109/T-C.1974.223784`，无 arXiv。 | IEEE 原文印刷 pp.90–91 的变换定义与快速计算构造。为 S035/S036 所用余弦基建立一手数学出处；原论文比较正交变换与识别、Wiener 滤波，MLLM 证据见两篇后续论文。IEEE PDF 端点无法直接核读，使用大学课程收录的 IEEE 原件影印。 [IEEE 身份及引用页](https://ieeexplore.ieee.org/abstract/document/1672377/citations?tabFilter=papers) · [原件影印 PDF](https://wwwusers.ts.infn.it/~milotti/Didattica/Segnali/FFT.pdf#page=27) | S035/S036 大量使用 DCT 算子简称，无该论文独立登记。建议 `vision/representation` 作为视觉频域表示的邻接来源，整合 `wiki/efficiency/Compression-Information-and-Utilization.md` 的子空间和坐标段。 |
| **BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding**。Jacob Devlin、Ming-Wei Chang、Kenton Lee、Kristina Toutanova，NAACL 2019:4171–4186，DOI `10.18653/v1/N19-1423`，arXiv:1810.04805v2。 | ACL 版 pp.3–5（印刷 pp.4173–4175），§3、Fig.2。正文确立可学习 segment embedding、位置 embedding 与特殊 `[SEP]` 的不同职责，为类型相加与序列边界提供术语和设计参照。实验为双向文本 encoder。 [ACL 论文集](https://aclanthology.org/N19-1423/) · [正式 PDF](https://aclanthology.org/N19-1423.pdf) · [arXiv](https://arxiv.org/abs/1810.04805) | 现有 Wiki 多篇使用 BERT 名称，BEiT-v3、ALBEF、BLIP 等自有身份。建议 `architecture/language-backbones`，整合 `wiki/foundations/Formalization.md` 和 `wiki/architecture/Visibility-and-Connections.md` 的类型、边界和可见性职责。 |
| **Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains**。Matthew Tancik、Pratul P. Srinivasan、Ben Mildenhall 等九人，NeurIPS 2020，arXiv:2006.10739v1。 | 正式版 pp.4–5，§4、Eq.(5)、Fig.2；正弦/余弦映射作用于输入坐标，原文用 NTK 分析与低维回归验证频带性质。Perceiver 正式版 p.2 直接引用，用来标记输入位置和模态。 [论文集](https://papers.nips.cc/paper/2020/hash/55053683268957697aa39fba6f231c68-Abstract.html) · [正式 PDF](https://papers.nips.cc/paper/2020/file/55053683268957697aa39fba6f231c68-Paper.pdf) · [arXiv](https://arxiv.org/abs/2006.10739) | S036 Fourier Compressor 是视觉特征网格的 DCT 与截断，与此文坐标映射属于不同操作。建议 `vision/representation`，整合 `wiki/vision/Resolution-and-Token-Budget.md` 和 `wiki/efficiency/Compression-Information-and-Utilization.md` 的坐标说明。 |
| **DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification**。Yongming Rao、Wenliang Zhao、Benlin Liu、Jiwen Lu、Jie Zhou、Cho-Jui Hsieh，NeurIPS 2021，arXiv:2106.02034v2。 | 正式版 pp.3–6，§3、Fig.2。轻量预测器根据图像控制各层保留哪些 token，训练用可微 attention mask；推理按设定保留率选位置。适合作为固定名额、输入相关位置选择的先例。ToMe v3 p.7 Table 4 引为剪枝对照。 [论文集](https://proceedings.neurips.cc/paper_files/paper/2021/hash/747d3443e319a22747fbb873e8b2f9f2-Abstract.html) · [正式 PDF](https://proceedings.neurips.cc/paper_files/paper/2021/file/747d3443e319a22747fbb873e8b2f9f2-Paper.pdf) · [arXiv](https://arxiv.org/abs/2106.02034) | FastV S040、DivPrune S042 是不同论文。实际沿用 S061 的 `vision/representation`，整合 `wiki/efficiency/Visual-Token-Compression.md` 剪枝线与 `wiki/efficiency/Resource-Ledger.md` 的编码端成本。 |
| **TokenLearner: Adaptive Space-Time Tokenization for Videos**。Michael S. Ryoo、AJ Piergiovanni、Anurag Arnab、Mostafa Dehghani、Anelia Angelova，NeurIPS 2021；arXiv:2106.11297v4 的题名为 *TokenLearner: What Can 8 Learned Tokens Do for Images and Videos?*，作者集相同。 | 正式版 pp.2–4，§3、Figs.1–3。学习输入相关空间权重并做池化，输出配置固定数量的槽，区分「改变内容权重」与「改变槽数量」。ToMe v3 参考文献直接引用。 [论文集](https://proceedings.neurips.cc/paper/2021/hash/6a30e32e56fce5cf381895dfe6ca7b6f-Abstract.html) · [正式 PDF](https://proceedings.neurips.cc/paper_files/paper/2021/file/6a30e32e56fce5cf381895dfe6ca7b6f-Paper.pdf) · [arXiv](https://arxiv.org/abs/2106.11297) | S001–S055 尚无同名身份，实际沿用 S062 的 `vision/representation`，整合 `wiki/efficiency/Visual-Token-Compression.md` 的池化/聚合线，串接全局/局部槽分配的常规基线。 |
| **Token Merging: Your ViT But Faster**。Daniel Bolya、Cheng-Yang Fu、Xiaoliang Dai、Peizhao Zhang、Christoph Feichtenhofer、Judy Hoffman，ICLR 2023，arXiv:2210.09461v2 是作者标注会议定稿，v2 的附录 F 已含 Stable Diffusion 实验；v3 是后续版本。 | 实际归档 arXiv v2 pp.3–4，§3、Fig.1、Eq.(1)。轻量二分图匹配逐层归并相似 token，保留合并尺寸信息供 proportional attention；是保留位置信息与合并算子对照的重要参照。S051 已描述 ToMe 用于编码器的再训练对照。 [会议 PDF](https://openreview.net/pdf/ef10c4387f0309b8f942d720fdb3ed5bc6ec5b30.pdf#page=1) · [arXiv](https://arxiv.org/abs/2210.09461) · [v3 PDF](https://arxiv.org/pdf/2210.09461v3) | S051 正文方法采用，ToMe 原论文在选文时尚无独立页。建议 `efficiency/context-compression`，整合 `wiki/efficiency/Visual-Token-Compression.md` 的合并线及 `wiki/efficiency/Resource-Ledger.md` 的视觉编码吞吐口径。 |

## 合并时要保留的身份关系

- 已登记的核心四项仍引用原唯一页。Braco 是 S035，arXiv:2609.35232；Fourier Compressor 是 S036，原题 *Fourier-VLM* 和 ECCV 2026 正式标题同属 arXiv:2508.06038；MQT-LLaVA 是 S038，NeurIPS 2024，arXiv:2405.19315；Matryoshka Multimodal Models 是 S054，ICLR 2025，arXiv:2405.17430。MRL 的会议 DOI 和 arXiv 与后二者均独立。另已有 HTC-VLM S039、PE 相关 PPE S048、视觉接口 Flamingo S016／BLIP-2 S017，Qwen2-VL S027 与 Qwen3-VL S028。
- “出现过”有三种常见形式。S003 对 RoFormer 是讲义背景引用，S001 对 LLaVA-UHD 是综述转述，S051 使用 ToMe 是后续论文的实验机制。在 S001–S055 快照中三者均欠对应候选的原文唯一来源页。S016 已有 Flamingo 的 Resampler 阅读，Perceiver 的通用骨干论文另有身份。
- 横向优先读三个对照。LLaVA-UHD 与 Cambrian-1 解决视觉接入的组织方式；FlexiViT、MRL 与 ElasticTok 改变不同预算轴；RoFormer、RoPE-ViT 与 Fourier Features 对照坐标进入网络的方式。固定总预算频空配比及中小 Qwen 的多配比效果仍需在本研究指定协议中验证。



