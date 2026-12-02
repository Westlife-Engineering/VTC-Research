# Extra Idea 血统：哪一步有前作，哪一步只是相似

查询截至 2026-11-30，Tier 1。Braco 的空间评分器有两条独立、可回读的技术来源：TokenLearner 学习每个输出槽的空间权重图，sparsemax 使归一化权重能严格取零。FreshMem 的局部补偿采用特征范数选取与事件质心合并。即使它们都概括为“保全局、补局部”，可归因的算子仍有明显区别。[Braco v2 pp.6、17–18](https://arxiv.org/pdf/2609.35232v2#page=6) · [FreshMem v2 pp.5–6](https://arxiv.org/pdf/2602.01683v2#page=5)

## 取样、计数和证据含义

六会核心有 Fourier Compressor、Braco、FreshMem 共 3 个身份。Fourier Compressor 实现本专题的 V0；有额外机制可溯源的核心为 2。另列变换 KV 存储方法 2 篇，六会近邻 11 篇（10 篇可核正文，SWIFT 仅初筛），窗内预警或实质扩展 7 个身份。下表对 21 个全文可核的非 V0 身份计数。RDTok 的单位是 bit，WFS-SB 的单位是帧，S²Prune 的主信号是空间域高通，均保留身份标签。SWIFT 的公开摘要指出矩阵分解和空间窗口，付款预览不足以给方法页、书目或借鉴关系，故不从其他论文替它建边。[SWIFT 出版章](https://link.springer.com/chapter/10.1007/978-3-032-37553-7_3)

每行代表一个可分辨的机制或相互依赖的步骤，列至多 3 个最接近对象。有实作关系的排在同一行的背景材料之前。D 和 C 均属任务书的 **cited-direct**，D 指作者采用、借鉴或主动引作设计动机，C 指作者对特定机制作了明确对照。B 为 **cited-background**，包括出现在相关工作或基线表的旁证。U 为 **uncited-mechanistic-neighbor**，来自全文/书目检索和前作机制对照，属 workspace-inference。星号表示频域来源、同族、专著、会议报告或仅点名的定理，仅供追踪，不进“非 Fourier 邻居论文”榜。X 表示已引的直接频域对照。D 可能只对应一句动机，按行解释确定其技术边界。

榜中“次数”按目标×机制×邻居计，每行同一邻居至多一次；“覆盖”按去重目标论文计。分母按核/邻/KV/窗分别为 2/10/2/7。未给三项的行直接记录证据缺口；缺项不进入任一项分母。形式和引用来自目标论文，标 primary-paper；将其收进哪一行以及排行均为 workspace-inference。首次公开日期能落实 arXiv v1 时精确到日。如 OpenReview 的匿名评审更早、缺明确首个可见日，则另注明。对同族扩展按新增版的机制归证，日期可核晚于目标的文献不作历史源头。

## Braco 逐式回查

1. **频率通道的坐标。** 原空间格为 \(N\times N\)，保留下来的 \(C\times C\) 基系数位于频率格。附录 G Eqs.26–28 在原基格计算归一化半径 \(r=\sqrt{u^2+v^2}/[\sqrt2(N-1)]\) 和角度 \(\theta=\mathrm{atan2}(v,u)\)。多个频段的正余弦特征经共享线性层与标量门控，\(\widetilde{Y}_{uv}=Y_{uv}+\alpha W_{\mathrm{pe}}\phi(r,\theta)\)。位置向量对图像内容固定。原文的极坐标输入和门控是辨别实际接口的依据。正弦位置编码、NeRF 的倍频坐标和 Fourier Features 均属于更早的函数构造近邻。[Braco v2 p.16 App. G](https://arxiv.org/pdf/2609.35232v2#page=16) · [Transformer §3.5](https://arxiv.org/pdf/1706.03762#page=6) · [NeRF §5.1](https://arxiv.org/pdf/2003.08934#page=6) · [Fourier Features §4](https://arxiv.org/pdf/2006.10739#page=4)
2. **同子空间的坐标组织。** 固定 \(K_b=C^2\) 个低频方向，在单位变换 \(I\)、小格 iDCT \(U_C\) 与随机正交旋转之间比较。三者覆盖同一子空间，坐标会改变优化条件和几何先验。App. H 的两臂评分差为 \(\Delta_\mathrm{st}/K_b^2-\beta\rho_C\)，只有文中规定的正值条件下才有正阈值。Weight Normalization 被用来支撑“参数化会影响优化”的判断，具体 token 轴代理准则和随预算切换的阈值来自 Braco。主配置四档的组织分别为 vanilla、vanilla、vanilla、iDCT，不能把系数直送描述成每一档的固定步骤。[Braco v2 p.5、pp.16–17 App. H、p.20 Table 4](https://arxiv.org/pdf/2609.35232v2#page=17) · [Weight Normalization §2](https://arxiv.org/pdf/1602.07868#page=2)
3. **残差在两个公式中指不同量。** 附录 I.1 的分析量 \(R(X)=X-P(X)\)（Eq.34）描述被子空间截掉的内容。实际第 \(s\) 个空间槽在 Eq.13 为 \(z_r^{(s)}=\sum_i w_i^{(s)}X_i\)，Eq.36 给出权重 \(w^{(s)}=\mathrm{sparsemax}(\ell^{(s)}/\tau)\)。可选归一化梯度先加到 logits，训练中再调温度；求和取原空间特征 \(X_i\)。Eq.37 将主槽与空间槽拼成 \(Z=[Z_b;Z_r]\)，再以 \(H_{\mathrm{vis}}=p_{\mathrm{proj}}(\mathrm{Norm}(Z))\) 映射至语言模型的隐层宽度。TokenLearner v1 Eq.1/Fig.1 的卷积权重图、sigmoid 和全局池化给出了评分加池化先例，sparsemax v1 Eq.2 给出了欧氏单纯形投影。Braco 原文把这两处作用分别写为 “TokenLearner-style scorer” 与 “sparsemax weight maps”。固定实现直接执行权重与输入 tokens 的乘积。[Braco v2 p.6 Eq.13](https://arxiv.org/pdf/2609.35232v2#page=6) · [App. I pp.17–18](https://arxiv.org/pdf/2609.35232v2#page=18) · [TokenLearner pp.2–3](https://arxiv.org/pdf/2106.11297v1#page=2) · [sparsemax p.2](https://arxiv.org/pdf/1602.02068v1#page=2) · [固定实现 _spatial_residuals，L301–315](https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/src/braco/compressor.py#L301-L315)
4. **同预算证据。** 主表四档 \(K=4,9,16,25\) 给 \((C^2,S)=(1,3),(4,5),(9,7),(16,9)\)。Fig.5a/Table 6 的同 K=9 比较中，4 主槽+5 空间槽为 93.2，9 主槽+0 空间槽为 89.8，指标是相对 dense 的聚合 Acc.。这支持此协议下把部分预算交给第二支，无法拆出 sparsemax、梯度偏置或温度各自贡献。VisionZip（2024-12-05）和 VisionTrim（至迟在 2026-01-30 公开）都有双支路，但 Braco v2 书目无这两个题名；LLaVA-PruMerge 列在相关工作和基线表。把这三个名字统一标成直接借鉴会误导后续基线排序。[Braco v2 p.20](https://arxiv.org/pdf/2609.35232v2#page=20) · [VisionZip 正式版 §3](https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.pdf#page=4) · [VisionTrim 会议版 §3](https://openreview.net/pdf/b15b6e6193abb09f5f10224fabb3b4612c676eaf.pdf#page=4)

## 时间线核验边界

- TokenLearner（2021）、sparsemax（2016）、Weight Normalization（2016）、Transformer（2017）、NeRF 与 Tancik 的 Fourier Features（2020）均早于 Braco 2026-09-28。Sobel–Feldman 的梯度算子在 1968 年报告中提出。Braco 的归一化梯度能量项仅支持边缘先验层面的类比，梯度核和 MedSTP 固定 Sobel 实现须分别追踪。[Braco 版本史](https://arxiv.org/abs/2609.35232) · [TokenLearner 版本史](https://arxiv.org/abs/2106.11297) · [sparsemax 版本史](https://arxiv.org/abs/1602.02068) · [MedSTP v1 §3](https://arxiv.org/pdf/2610.22751v1#page=5)
- 2024-12-05 的 VisionZip 和 2026-01-30 的 VisionTrim 均有早于 Braco 的可核作者稿；两者与 Braco 的机制对照只记 U。2024 年 3 月的 PruMerge 也早于 2026-02-02 的 FreshMem。[VisionZip 版本史](https://arxiv.org/abs/2412.04467) · [VisionTrim 版本史](https://arxiv.org/abs/2601.22674) · [PruMerge 版本史](https://arxiv.org/abs/2403.15388) · [FreshMem 版本史](https://arxiv.org/abs/2602.01683)
- WFS-SB 的 arXiv 编号以 2603 开头，v1 实际提交日为 2026-02-28。WaveZip 2026-07-25 首发，参考文献中未见 WFS-SB 题名，共同作者与小波 ITM 时序信号均不建立直接继承。SVD-Prune 早稿 2026-04-13 先于 MedSTP 2026-10-15，扩展稿 2026-11-01 晚于 MedSTP，只将早稿登记为 MedSTP 的引用对象。[WFS-SB](https://arxiv.org/abs/2603.00512) · [WaveZip](https://arxiv.org/abs/2607.23265) · [SVD-Prune 早稿](https://arxiv.org/abs/2604.11530) · [MedSTP](https://arxiv.org/abs/2610.22751) · [SVD-Prune 扩展](https://arxiv.org/abs/2611.02284)
- ICLR 审稿稿与署名 arXiv 日期有不同含义。PruneSID 有匿名稿；OpenReview 首次对外公开日期 未从当前可用元数据稳定取得。QViD 同题匿名稿也单独登记。两者的匿名时间线不用于建立与相邻 2026 年新作的未引血统。[PruneSID 匿名稿](https://openreview.net/pdf/5e00212d02ad731f0ccd9fe5def9d7d6853d6126.pdf) · [QViD 审稿入口](https://openreview.net/forum?id=UgbjqumIWe)


## 非 Fourier 邻居命中总榜

同一名字在同一方法的不同机制中可以多次命中。例如把 FastV 同时列在打分与插点两行会增加次数，覆盖论文仍只加一。直接次数 = D + C；借鉴/采用只看 D。各列的核、邻、KV、窗是覆盖的论文数；例如核列 1 对应 1/2，即 50%。同次数先按直接次数、再按覆盖论文数排序。

本台账的 53 个机制行中，87 个非 Fourier 邻居有 121 次命中，其中 D=42、C=25、B=50、U=4。以下覆盖率分母只包含可供核查的 21 个目标。

| 邻居论文 | 次数 | 直接（其中 D） | 覆盖率 | 核/邻/KV/窗 | 全部目标 |
|---|---:|---:|---:|---|---|
| FastV | 8 | 2（1） | 6/21 | 0/4/0/2 | CLSE、QViD、SparseVLM、METEOR、SVD-Prune 扩展、E-AdaPrune 扩展 |
| VisionZip | 7 | 2（2） | 6/21 | 1/2/0/3 | Braco、PruneSID、SpecFlow、ST-Pruner、S²Prune、E-AdaPrune 扩展 |
| LLaVA-PruMerge | 7 | 1（1） | 6/21 | 2/4/0/0 | Braco、FreshMem、PruneSID、SpecFlow、CLSE、SparseVLM |
| PyramidDrop | 4 | 2（1） | 4/21 | 0/2/0/2 | QViD、METEOR、SVD-Prune 扩展、E-AdaPrune 扩展 |
| SparseVLM | 4 | 2（1） | 4/21 | 0/4/0/0 | FlashCache、CLSE、QViD、METEOR |
| V²Drop | 3 | 3（0） | 2/21 | 0/2/0/0 | CLSE、QViD |
| DivPrune | 3 | 0（0） | 3/21 | 0/2/0/1 | AgilePruner、PruneSID、ST-Pruner |
| Finding Structure with Randomness | 2 | 2（2） | 2/21 | 0/0/0/2 | ST-Pruner、E-AdaPrune 扩展 |
| GridPrune | 2 | 2（0） | 1/21 | 0/0/0/1 | S²Prune |
| VisPruner | 2 | 1（0） | 2/21 | 0/1/0/1 | AgilePruner、S²Prune |
| InfiniPot-V | 2 | 1（0） | 1/21 | 0/1/0/0 | MuKV |
| HiRED | 2 | 0（0） | 2/21 | 0/2/0/0 | PruneSID、SpecFlow |
| A Unified Framework for Approximating and Clustering Data | 1 | 1（1） | 1/21 | 0/1/0/0 | SpecFlow |
| Adaptive-VoCo | 1 | 1（0） | 1/21 | 0/0/0/1 | RDTok |
| BAT | 1 | 1（0） | 1/21 | 0/1/0/0 | AgilePruner |
| BERT Rediscovers the Classical NLP Pipeline | 1 | 1（1） | 1/21 | 1/0/0/0 | FreshMem |
| BLIP | 1 | 1（1） | 1/21 | 0/0/0/1 | WaveZip |
| BLIP-2 | 1 | 1（1） | 1/21 | 0/1/0/0 | WFS-SB |
| BRAVE | 1 | 1（0） | 1/21 | 0/1/0/0 | METEOR |
| CLIP Tricks You | 1 | 1（0） | 1/21 | 0/0/0/1 | ST-Pruner |
| CUR Matrix Decompositions | 1 | 1（1） | 1/21 | 0/0/0/1 | SVD-Prune 扩展 |
| Cambrian-1 | 1 | 1（0） | 1/21 | 0/1/0/0 | METEOR |
| Clustering by Fast Search and Find of Density Peaks | 1 | 1（1） | 1/21 | 0/1/0/0 | SparseVLM |
| EAGLE | 1 | 1（0） | 1/21 | 0/1/0/0 | METEOR |
| Effective Rank（Roy–Vetterli） | 1 | 1（1） | 1/21 | 0/1/0/0 | AgilePruner |
| Efficient Bit Allocation for an Arbitrary Set of Quantizers | 1 | 1（1） | 1/21 | 0/0/0/1 | RDTok |
| Efficient Non-Maximum Suppression | 1 | 1（1） | 1/21 | 0/1/0/0 | PruneSID |
| Exploring Visual Interpretability for CLIP | 1 | 1（1） | 1/21 | 0/0/0/1 | ST-Pruner |
| FlashAttention | 1 | 1（1） | 1/21 | 0/0/1/0 | TACT-KV |
| GEAR | 1 | 1（0） | 1/21 | 0/0/1/0 | AttentionPack |
| GPTQ | 1 | 1（1） | 1/21 | 0/1/0/0 | FlashCache |
| Gaussian Fields and Harmonic Functions | 1 | 1（1） | 1/21 | 0/1/0/0 | SpecFlow |
| HRank | 1 | 1（1） | 1/21 | 0/1/0/0 | METEOR |
| Hybrid Token Compression | 1 | 1（0） | 1/21 | 0/0/0/1 | RDTok |
| L2 Norm-Based KV Caching | 1 | 1（1） | 1/21 | 1/0/0/0 | FreshMem |
| LLM.int8 | 1 | 1（1） | 1/21 | 0/1/0/0 | FlashCache |
| Least Squares Quantization in PCM | 1 | 1（1） | 1/21 | 0/0/1/0 | TACT-KV |
| MEDA | 1 | 1（0） | 1/21 | 0/1/0/0 | FlashCache |
| MMR | 1 | 1（1） | 1/21 | 0/1/0/0 | WFS-SB |
| PageRank | 1 | 1（1） | 1/21 | 0/1/0/0 | SpecFlow |
| PyramidKV | 1 | 1（1） | 1/21 | 0/1/0/0 | FlashCache |
| QLoRA（NormalFloat） | 1 | 1（0） | 1/21 | 0/0/1/0 | TACT-KV |
| QuIP | 1 | 1（1） | 1/21 | 0/0/1/0 | TACT-KV |
| Quadtree and Related Hierarchical Data Structures | 1 | 1（1） | 1/21 | 0/1/0/0 | SpecFlow |
| RUTA | 1 | 1（0） | 1/21 | 0/0/0/1 | RDTok |
| Randomized Algorithms for Matrices and Data | 1 | 1（1） | 1/21 | 0/0/0/1 | E-AdaPrune 扩展 |
| Rate Control for Communication Networks | 1 | 1（1） | 1/21 | 0/1/0/0 | SpecFlow |
| ReKV | 1 | 1（1） | 1/21 | 0/1/0/0 | MuKV |
| ResPrune | 1 | 1（0） | 1/21 | 0/0/0/1 | MedSTP |
| SPARE | 1 | 1（0） | 1/21 | 0/0/0/1 | MedSTP |
| SVD-Prune 早稿 | 1 | 1（0） | 1/21 | 0/0/0/1 | MedSTP |
| Scaling Personalized Web Search | 1 | 1（1） | 1/21 | 0/1/0/0 | SpecFlow |
| Scheler | 1 | 1（1） | 1/21 | 1/0/0/0 | FreshMem |
| SmoothQuant | 1 | 1（1） | 1/21 | 0/1/0/0 | FlashCache |
| StreamingVLM | 1 | 1（1） | 1/21 | 1/0/0/0 | FreshMem |
| Tensor Decompositions and Applications | 1 | 1（1） | 1/21 | 0/0/1/0 | TACT-KV |
| Theory of Edge Detection | 1 | 1（1） | 1/21 | 0/0/0/1 | S²Prune |
| TokenLearner | 1 | 1（1） | 1/21 | 1/0/0/0 | Braco |
| VideoTree | 1 | 1（0） | 1/21 | 0/1/0/0 | MuKV |
| Weight Normalization | 1 | 1（1） | 1/21 | 1/0/0/0 | Braco |
| sparsemax | 1 | 1（1） | 1/21 | 1/0/0/0 | Braco |
| AKS | 1 | 0（0） | 1/21 | 0/1/0/0 | WFS-SB |
| AKVQ-VL | 1 | 0（0） | 1/21 | 0/0/1/0 | TACT-KV |
| DART | 1 | 0（0） | 1/21 | 0/1/0/0 | PruneSID |
| DyCoke | 1 | 0（0） | 1/21 | 0/0/0/1 | WaveZip |
| Early History of the SVD | 1 | 0（0） | 1/21 | 0/1/0/0 | SparseVLM |
| Edge-Aware Token Halting | 1 | 0（0） | 1/21 | 0/0/0/1 | MedSTP |
| FastKV | 1 | 0（0） | 1/21 | 0/1/0/0 | MuKV |
| FastVID | 1 | 0（0） | 1/21 | 0/0/0/1 | WaveZip |
| Flash-VStream | 1 | 0（0） | 1/21 | 1/0/0/0 | FreshMem |
| H2O | 1 | 0（0） | 1/21 | 0/0/1/0 | AttentionPack |
| HoloV | 1 | 0（0） | 1/21 | 0/0/0/1 | S²Prune |
| IVTP | 1 | 0（0） | 1/21 | 0/0/0/1 | SVD-Prune 扩展 |
| KVQuant | 1 | 0（0） | 1/21 | 0/0/1/0 | AttentionPack |
| KVTC | 1 | 0（0） | 1/21 | 0/0/1/0 | TACT-KV |
| LOOK-M | 1 | 0（0） | 1/21 | 0/0/1/0 | AttentionPack |
| MDP3 | 1 | 0（0） | 1/21 | 0/1/0/0 | WFS-SB |
| MovieChat | 1 | 0（0） | 1/21 | 1/0/0/0 | FreshMem |
| NeRF | 1 | 0（0） | 1/21 | 1/0/0/0 | Braco |
| PACT | 1 | 0（0） | 1/21 | 1/0/0/0 | FreshMem |
| PruneSID | 1 | 0（0） | 1/21 | 0/0/0/1 | MedSTP |
| Scissorhands | 1 | 0（0） | 1/21 | 0/0/1/0 | AttentionPack |
| TRIM | 1 | 0（0） | 1/21 | 0/0/0/1 | ST-Pruner |
| ToMe | 1 | 0（0） | 1/21 | 0/1/0/0 | CLSE |
| Transformer | 1 | 0（0） | 1/21 | 1/0/0/0 | Braco |
| VL-Cache | 1 | 0（0） | 1/21 | 0/0/1/0 | TACT-KV |
| VisionTrim | 1 | 0（0） | 1/21 | 1/0/0/0 | Braco |

## 各目标的机制与上游证据

表中同类候选按机制贴近程度与引用位置排序。每个目标标题后的链接通往所引 PDF 或正式会议入口。

### Braco

核 · NeurIPS 2026；2026-09-28 v1，实读 v2。[原始来源](https://arxiv.org/pdf/2609.35232v2)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 截断后直接输出系数，与粗格坐标切换 | X Fourier Compressor；B* JPEG域神经网络（dos Santos 2020）；B* DocPedia | v2 p.3 §2、p.5 §§3.2–3.3、pp.16–17 App. H。第一项明确对照低频裁剪后 iDCT；后二者提供 JPEG 系数/文档频域表示先例，未声明预算切换源自这些工作。 |
| 内 · 同一子空间的正交重参数化及预算判据 | D Weight Normalization；X Fourier Compressor | v2 pp.2、5 和 pp.16–17 Eqs.29–33。作者以 Salimans & Kingma 2016 说明重参数化影响优化；原文训练的是权重尺度和方向，Braco 在 token 轴换坐标。预算阈值是两候选代理目标相减的推导，第三项未见同目标的前作。 |
| 内 · 极坐标基位置编码 | U* Fourier Features（Tancik 2020）；U NeRF；U Transformer | v2 p.16 App. G Eqs.26–28、p.9 Fig.5b。三个较早的坐标正弦特征/加性位置编码近邻；Braco 全文与书目查作者和题名未列三者。原作位置分别是连续点、场景空间点和序列索引；此处是保留基格的半径与角度。 |
| 跨 · 多个空间评分图，稀疏归一后池化原格 | D TokenLearner；D sparsemax；B LLaVA-PruMerge | v2 p.6 §3.4 Eq.13 加权原 X，p.18 App. I.2 Eq.36 定义权重，Eq.37 拼接、归一并投影；p.3 §2、p.7 Table 1 与 p.8 对 PruMerge 仅作剪合基线。前二者分别对应空间加权池化和稀疏单纯形映射。 |
| 跨 · 固定总槽内低频主支与局部补充支并联 | U VisionZip；U VisionTrim；B LLaVA-PruMerge | v2 pp.5–6 §3.4、p.9 Fig.5a、p.20 Table 6。两本先行 PDF 分别用 dominant/contextual 和显著选槽/文本补充；查 Braco 正文与书目未列二者。PruMerge 只作为原位路线背景。上述都没有推出 Braco 的预算拆法。 |
| 跨 · 可选梯度能量偏置及温度退火 | U* Sobel–Feldman | v2 p.18 App. I.2，sparsemax 本身记在上一行；Sobel 1968 仅解释边缘能量思路，核与 Braco 代码一致性未证。该段未为预偏置或具体退火曲线指名其他来源。 |

### FreshMem

核 · NeurIPS 2026；2026-02-02 v1，实读 v2。[原始来源](https://arxiv.org/pdf/2602.01683v2)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 滑窗溢出时更新多尺度时间频率记忆，逆变换重建 | D StreamingVLM；D* Fechner；D Scheler | v2 pp.2、4–5 §§3.1、3.2.1 Eqs.1–3,5。三个来源分别对应短窗接口、对数感知、分层尺度动机；后二者是心理物理/神经科学论文或专著，均不提供 MFM 的可运行递推。实际 DFT 是频域技术，不列非 Fourier 榜。 |
| 跨 · 特征范数选取稀疏旁路 | D BERT Rediscovers the Classical NLP Pipeline；D L2 Norm-Based KV Caching；B PACT | v2 p.5 §3.2.1 Eq.4。作者明写受 [48] 的特征幅值观察启发，并以 [11] 的 L2 缓存先例等支持这个代理。[48] 原题是 BERT 语言层分析，引用证明作者动机，对视频帧选优的证明力有限。[12] PACT 属作者罗列的视觉旁证。 |
| 跨 · 相邻帧划事件、事件内依时长抽样、相邻事件质心合并 | D LLaVA-PruMerge；B MovieChat；B Flash-VStream | v2 p.6 §3.2.2 Eqs.6–8，仅在 semantic centroid 处明确引 [43]；p.3 §2 的后两者对应历史摘要和分层存储。由相邻事件比较、阈值和密度规则构成的整套 STM 未署名给这三者。 |

### TACT-KV

KV · NeurIPS 2026；2026-11-05 v1。[原始来源](https://arxiv.org/pdf/2611.07593v1)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 视觉 KV 的三轴正交 DCT | D Tensor Decompositions and Applications；X Fourier Compressor；B* JPEG（Wallace 1991） | v1 pp.2、4 §2.2 Eqs.1–3。[23] 用于 mode product，Fourier 作为二维视觉变换的跨位置对照，JPEG 引在块式 DCT 渊源处。 |
| 内 · 频率方差水位分配 | D* Gersho–Gray；D* Cover–Thomas；B KVTC | v1 p.2 §1，pp.4–5 §§2.3–2.4 Eqs.5–6。前两者支撑高率失真模型；KVTC 以特征 PCA 配比作为同类背景。整数水位与经验码本是分开的步骤。 |
| 跨 · 视觉/文本缓存分流，瓦片反变换融合注意力 | D FlashAttention；B AKVQ-VL；B VL-Cache | v1 p.2 §1、pp.5、8 §4、App. H。作者把反量化与逆 DCT 融入 [8] 内核；后二者 [35,38] 为视觉/文本不同配额的已述背景。 |
| 内 · gain–shape 标量量化、正交旋转与分档码本 | D QuIP；D Least Squares Quantization in PCM；C QLoRA（NormalFloat） | v1 p.5 §2.4 的固定正交旋转明确引 QuIP [6]，Lloyd–Max 边界表明确引 Lloyd [30] 1982；pp.7–8 Table 3 以 NormalFloat [10] 作量化器替换。三者均不推出每层配水位的公式。 |

### AttentionPack

KV · CVPR 2026；2026-03-25 v1，实读 CVPR 版。[原始来源](https://openaccess.thecvf.com/content/CVPR2026/papers/Ilhan_Attention-aware_Inference_Optimizations_for_Large_Vision-Language_Models_with_Memory-efficient_Decoding_CVPR_2026_paper.pdf)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 跨 heads 的视觉 KV 截断 SVD，分别存低秩因子 | C GEAR；B KVQuant | CVPR PDF pp.2–3 §§2–3。GEAR 对量化残差作分解，其对象与直接压缩 KV 的主子空间不同；KVQuant 为缓存特征维压缩背景。该版本未给相同跨头布局的第三来源。 |
| 跨 · 历史注意力移动平均决定每个 token 的解压秩 | B H2O；B Scissorhands；B LOOK-M | CVPR PDF pp.2–4 §§2、3。三者在相关工作以累计注意力/持续重要性等决定淘汰；AttentionPack 将同类信号用于重建的宽度，本文未见直接复用声明。 |

### FlashCache

邻 · CVPR 2026；2025-11-20 v1，实读 CVPR 版。[原始来源](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Revisiting_Multimodal_KV_Cache_Compression_A_Frequency-Domain-Guided_Outlier-KV-Aware_Approach_CVPR_2026_paper.pdf)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内/跨 · 低通重建残差判异常，保留原 K/V | D LLM.int8；D GPTQ；D SmoothQuant | CVPR PDF p.2 §1 明引 [9,10,40] 的量化异常值观察作假设来源；pp.4–5 §3.2 实际逐视觉槽对 K 和 V 的重建误差求和。这三者没有给出视觉 KV 的 DCT 剪枝算法。 |
| 跨 · 用各层高频能量比分配缓存 | D PyramidKV；C MEDA；B SparseVLM | CVPR PDF p.5 动态预算段以 [5,19,48] 支撑层间冗余；pp.2–3 直接对照 MEDA 的跨模态注意力熵配额。SparseVLM [48] 属层间冗余旁证，执行对象不同。 |

### MuKV

邻 · CVPR 2026；2026-05-21 v1，实读 CVPR 版。[原始来源](https://openaccess.thecvf.com/content/CVPR2026/papers/Xiao_MuKV_Multi-Grained_KV_Cache_Compression_for_Long_Streaming_Video_Question-Answering_CVPR_2026_paper.pdf)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内/跨 · 各粒度 KV 的 FFT 幅值与注意力归一后混合 | X FreqKV；B InfiniPot-V；B FastKV | CVPR PDF pp.3–4 §§2、3.2。作者称 FreqKV 为频率指标的最近工作，原作压文本；[19] 的 Value Norm 与 [16] 的注意力分别提供替代重要性指标，均未给 FFT 与注意力的混合式。 |
| 跨 · 离线 patch/frame/segment 缓存，在线并行检索再由粗重排细 | D ReKV；C VideoTree；C InfiniPot-V | CVPR PDF pp.2–5 §§2–3.3，p.5 按 ReKV 设检索块数；p.3 对照 VideoTree 自顶向下的错误传播、InfiniPot-V 的局部覆盖。三粒度组合和半层级重排是此文设计。 |

### AgilePruner

邻 · ICLR 2026；arXiv v1 2026-03-01，实读 OpenReview 会议 PDF。匿名审稿公开日待核。[原始来源](https://openreview.net/pdf?id=2NLkhPex1M)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 用全奇异值熵的有效秩估计图像复杂度 | D Effective Rank（Roy–Vetterli） | ICLR PDF p.4 §3 明确 adopt，p.7 §4.3 归一到校准均值。所查方法段唯一署名是 2007 有效秩论文；未见另外两篇将同量测用于该在线阈值的来源。 |
| 跨 · 按复杂度调节注意力和多样性选点的阈值/比例 | C VisPruner；C BAT；B DivPrune | ICLR PDF p.3 §2、pp.6–7 §4.3。作者把固定混合配比的 VisPruner、BAT 与 erank 配比对照；DivPrune 作为纯多样性端点。同文的混合配比例子与作者最终相似门槛算法分开。 |

### PruneSID

邻 · ICLR 2026；arXiv v1 2026-03-10，另有较早公开评审稿，实读 ICLR 会议 PDF。[原始来源](https://openreview.net/pdf/c9a8450eea240488a1daaaa3b6a1d5eee9e02742.pdf)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 谱主方向分组，按贡献排序与组大小给配额 | B HiRED；B VisionZip；B LLaVA-PruMerge | ICLR PDF pp.3–5 §§2、3.2–3.4。三者为分区域配额、支路互补和自适应筛选旁证，主方向分配用 SVD 定义；未见三者发明或被采作 PSCA 的证明。 |
| 跨 · 组内相似 NMS，按冗余改阈值 | D Efficient Non-Maximum Suppression；B DART；B DivPrune | ICLR PDF p.2 §1 直接称受 Neubeck & Van Gool 2006 启发，pp.4–5 §§3.2–3.4 给组内规则；p.2 §1、p.3 §2 的另外两者为特征距离去重前作。 |
| 跨 · 按每图信息量改变总预算，基准集约束平均 K | D VisionZip | ICLR PDF pp.5–7 §3.4、Table 1，作者把同一分配机制也装到 VisionZip 上，作为可迁移性对照；这不表示动态配额取自 VisionZip。未找到另外两个同式跨图归一预算的上游。 |

### SpecFlow

邻 · ICML 2026，PMLR 306 的会议期 07-06 至 07-11；arXiv v1 07-12。实读正式版，作者初稿日期不能替代会议公开日。[原始来源](https://proceedings.mlr.press/v306/li26ce.html)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 由 CLS 先验在特征图上做带重启热扩散 | D PageRank；D Scaling Personalized Web Search；D Gaussian Fields and Harmonic Functions | ICML 作者稿/正式 PDF p.3 §§3、4.1，Eq.2 和 Proposition 3.1。分别对应 Page et al. 1999、Jeh & Widom 2003 的重启扩散和 Zhu et al. 2003 的图正则解释。 |
| 跨 · 用四叉树分区和扩散质量给区域分额 | D Quadtree and Related Hierarchical Data Structures；D Rate Control for Communication Networks；B HiRED | PDF pp.4–5 §4.2 Alg.2、Prop.4.1。Samet 1984 对应四叉树，Kelly et al. 1998 对应比例公平优化；HiRED 是区域预算对照（p.6 Table 1），没有将四叉树署名给 HiRED。 |
| 跨 · 丢弃集的均值槽与距均值最远的锚槽 | D A Unified Framework for Approximating and Clustering Data；B VisionZip；B LLaVA-PruMerge | PDF p.5 §4.3 Eqs.14–16 将两槽称作 coreset-style 并引 Feldman & Langberg 2011；p.2 §2 与 p.6 Table 1 提供上下文保留/合并参照；没有直接继承后二者的证据。 |

### CLSE

邻 · ECCV 2026；2026-06-23 v1。[原始来源](https://arxiv.org/pdf/2606.24165v1)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 跨层 FFT 高频变化分，逆回原位置排名 | C V²Drop；X Fourier Compressor；B FastV | v1 p.3 §2、pp.3–5 §3。V²Drop 比较跨层特征变化，作者称 concurrent；Fourier 对照低通重建输入表示；FastV 用早层注意力。三者均未给 CLSE 频谱变化式。 |
| 跨 · 可选文字加权、层内秩预算与回收聚类 | D SparseVLM；B ToMe；B LLaVA-PruMerge | v1 p.8 明说与 SparseVLM 同 recycling；附录算法 p.18–19 以 text→vision 注意力秩设 K 并可并 discarded tokens；p.1 以 ToMe/PruMerge 作合并背景。直接标记仅适用于回收策略，具体秩公式并非同式。 |

### QViD

邻 · NeurIPS 2026；2026-10-23 arXiv v1，另有早期同题 ICML 审稿，匿名系统实际对外开放日待核。[原始来源](https://arxiv.org/pdf/2610.33215v1)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · pre-RoPE QK 的头内 SVD 衡量问句与视觉的交互 | C SparseVLM；C V²Drop；B FastV | v1 pp.2–5 Fig.1、§§2–3。前两者是原作者主动比较的 query-aware 与 query-agnostic 两种评分，FastV 是依靠 attention 的方法前史；自身谱分解施于 pre-softmax 的跨模态矩阵。 |
| 跨 · 在 LLM 指定层按谱分数保留原槽 | C V²Drop；B PyramidDrop；B FastV | v1 p.3 §2、p.6 §4.1、p.16 App. F 的逐层 token schedule。V²Drop 为作者复现的主要逐层参照；多层降长是 PyramidDrop 的机制背景。三者不提供 QViD 的每头打分。 |

### WFS-SB

邻 · CVPR 2026；2026-02-28 v1，实读 CVPR 版。预算单位为帧。[原始来源](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Wavelet-based_Frame_Selection_by_Detecting_Semantic_Boundary_for_Long_Video_CVPR_2026_paper.pdf)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内/跨 · 在逐帧图文匹配分上做多层小波并以粗尺度边界分段 | D BLIP-2；B* Wavelet Transform（Zhang） | CVPR PDF pp.2–4 §§2–3。BLIP-2 [13] 为明确采用的 ITM 模块；[42] 为小波综述背景。未见第三个相同语义边界检测器的直接作者来源。 |
| 跨 · 段间定额，段内相关度与多样性重排 | D MMR；B AKS；B MDP3 | CVPR PDF p.5 §3 具体 MMR 直接引 Carbonell & Goldstein 1998 [4]；p.3 §2 列 AKS、MDP3 作先行取帧路线。段间多因素打分无相同前作的署名。 |

### SparseVLM

邻 · ICML 2025；2024-10-06 v1，实读 2025-06-03 v4。[原始来源](https://arxiv.org/pdf/2410.04417v4)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 以注意力秩缺口决定每层删除数量 | B Early History of the SVD；B FastV | v4 pp.3–4 §3.2 Eq.7、p.10 References。Stewart 1993 是 SVD 史来源，FastV 为早层剪枝对照；自适应删除式在 Eq.7 邻段未另署明确同机制来源。 |
| 跨 · 用图像相关文本作为 raters，只汇集对应行 | B FastV | v4 pp.2–4 §§2–3 Eqs.3–6。FastV 的注意力剪枝为先行比较；局部公式无另外两项已核文本 rater 的前作。 |
| 跨 · 将被删高分子集用密度峰聚类后回收 | D Clustering by Fast Search and Find of Density Peaks；B LLaVA-PruMerge | v4 p.4 §3.3 Eqs.8–10 明确引 Rodriguez 2014；PruMerge 作为视觉相似 token 的合并参照。缺另一项同样从被删子集聚合的已核来源。 |

### METEOR

邻 · ICCV 2025；2025-07-28 v1。[原始来源](https://arxiv.org/pdf/2507.20842v1)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 校准小批图像估计编码器×层期望秩，并据比例分配保留数 | D HRank | v1 p.4 §3.2 直接写将 [37] 的 CNN 特征图秩发现扩展到 ViT。原文用 CNN 过滤器秩；多视觉编码器间按层拨槽是本文扩展。未见另两篇有同样离线拨槽公式的源文。 |
| 跨 · 每个编码器独立 projector 后跨编码器相似度排冗余 | C EAGLE；C Cambrian-1；C BRAVE | v1 p.4 §3.3 对照共享投影的 EAGLE [58] 和 BRAVE [27]；p.7 §4.2/Table 3 则在相同视觉编码器和数据下对照 Cambrian-1 [61]。p.5 Eq.4 定义跨源冗余。METEOR 实际保留的是跨源冗余最低的 token。 |
| 跨 · 文本最后一槽评价头，引导各实例动态减槽 | C FastV；C PyramidDrop；B SparseVLM | v1 pp.3、5–6 §§2、3.4 Eqs.5–7。原文点名静态减槽率与跨头平均的差别；SparseVLM 亦调整某些预算，其控制量为秩，区别于 METEOR 的选头。 |

### WaveZip

窗 · 预印本；2026-07-25 v1，实读 v2。[原始来源](https://arxiv.org/pdf/2607.23265v2)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 时间小波分解问帧序列并作配额，空间小波加权后逆变换并插值 | X Fourier Compressor；B* Wave-ViT；U* WFS-SB | v2 pp.2–5 §§2.2–3.2。原作者直接对照均匀低频 DCT，Wave-ViT 为多尺度纹理背景。WFS-SB 的小波也处理图文相关时序但选整帧；核全文无该题名。WFS 2026-02-28 公开早于 WaveZip 07-25。两者不能推为传承。 |
| 跨 · 冻结图文评分、帧差门控及固定总量的帧间分配 | D BLIP；B FastVID；B DyCoke | v2 pp.2–5 §§2、3.2、4.1。作者明确使用 BLIP 图文匹配并从其注意力产生空间信号；相关工作对后两者只说明时空删合，未将帧差门控、帧间分配公式归因给它们。 |

### RDTok

窗 · 预印本；2026-09-20 v1。[原始来源](https://arxiv.org/pdf/2610.00204v1)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 校准 PCA，按频宽为每个原位置量化，码率可变 | C Hybrid Token Compression；C Adaptive-VoCo；X Fourier Compressor | v1 pp.1–2 §§1、2.1。原文直接对照统一码长的码本、逐图离散菜单预算及低频减槽。三者都未提供本法保留全体位置、逐个 token 选位数的量化器。 |
| 跨 · 源侧失真整数 DP 在固定总 bits 下分配 | D Efficient Bit Allocation for an Arbitrary Set of Quantizers；D* Cover–Thomas；C RUTA | v1 pp.1–3 §§1、2.2–2.3 Eqs.3–5。Shoham–Gersho [11] 直接对应有限量化器的 DP；Cover–Thomas [10] 对应连续水位参照；RUTA 配置 whole-token 效用而本文配置每槽 bit。 |

### ST-Pruner

窗 · WACV 2027 录用；2026-10-28 v1。[原始来源](https://arxiv.org/pdf/2610.38303v1)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 随机低秩分解与奇异值加权的重要度 | D Finding Structure with Randomness；B DivPrune；B VisionZip | v1 p.3 §2.2、p.4 §3.2 [8] 明确用 Halko et al. 随机 SVD。后二者为原文列举的特征多样性与视觉显著性参照，作用于原 patch 而无低秩求解。 |
| 跨 · 反向 patch–text 相似度，与结构分相乘 | D Exploring Visual Interpretability for CLIP；C CLIP Tricks You；B TRIM | v1 pp.3–5 §§2.2、3.3–3.4。Li et al. [15] 的局部语义偏移用于动机；Lee & Choi [12] 直接对照反向相似作 pixel grounding，TRIM 用图文相似。负倒向与谱积分的组合由本文给出。 |

### SVD-Prune 扩展

窗 · WACV 2027 录用；家族 v1 2026-04-13，本行实读扩展 v1 2026-11-01。[原始来源](https://arxiv.org/pdf/2611.02284v1)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 能量阈值选秩，行 leverage 排原槽 | D CUR Matrix Decompositions；D* Eckart–Young；B* SVD-Prune 早稿 | 2611.02284v1 pp.2–3 §§3.1–3.4，统计杠杆引 Mahoney–Drineas [20]，p.2 用 Eckart–Young 定理解释截断 SVD 的 Frobenius 最优性，书目未列原论文，星号只计历史技术来源；作者早稿 2604.11530v1 已有谱选择，同族排除排行。同一稿内从能量阈值选秩与从杠杆得分选槽是不同操作。 |
| 跨 · 比较 encoder/decoder/hybrid 三级插点 | B IVTP；B FastV；B PyramidDrop | 扩展稿 p.2 §2 对 IVTP 两阶段、FastV 早层和 PyramidDrop 渐进策略定位，pp.4–6 §4.2 比较同种谱选择规则；无直接借用具体排程的声明。 |

### MedSTP

窗 · WACV 2027 录用；2026-10-15 v1。[原始来源](https://arxiv.org/pdf/2610.22751v1)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 主子空间支持度和增量选槽 | C SVD-Prune 早稿；C ResPrune；C SPARE | v1 p.2 §§1–2 明确将本文定位在子空间保真路线，pp.3–5 §3 以主成分证据和扰动界设计本法。文献 [5] 是 4 月初稿；11 月扩展公开晚于本文 10-15，不能反向算祖先。 |
| 跨 · Sobel 边界作有界乘子 | D* Sobel–Feldman；B Edge-Aware Token Halting；B PruneSID | v1 p.2 §1、p.5 §3.3 的固定网格 Sobel [44]。Edge-Aware Token Halting 属有监督医学分割，PruneSID 为兼顾覆盖的背景。后二者没有 Sobel 有界乘子。 |

### S²Prune

窗 · WACV 2027 录用；2026-09-01 v1，空间域高通边界。[原始来源](https://arxiv.org/pdf/2609.01224v1)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 跨 · 网格预留覆盖，以像素离散 Laplacian 局部方差分配余额 | D Theory of Edge Detection；C GridPrune；B HoloV | v1 pp.3、5 §§2、4.1，p.7 §5。Marr & Hildreth [25] 支撑高通响应；GridPrune 明确对照文本条件区域预算，HoloV 是跨裁块分配。FFT 是替换信号。 |
| 跨 · 预算落到 cell，以首层表示变化挑一个代表 | B VisionZip；C GridPrune；B VisPruner | v1 pp.2–3 Fig.2/§2、pp.5–7 §4.2/§5。三者各提供显著排序、区域后选槽、显著与多样性的对照；作者并未将首层 ERC 公式归予它们。 |

### E-AdaPrune 扩展

窗 · 预印本；2026-03-06 v1，实读 2026-07-30 v2，扩展 Qwen2.5-VL。[原始来源](https://arxiv.org/pdf/2603.05950v2)

| 额外机制 | 最接近的来源及等级 | 证据与适用边界 |
|---|---|---|
| 内 · 奇异值平方累计能量达阈值决定逐图总槽数，rSVD 加速估秩 | D Finding Structure with Randomness；D Randomized Algorithms for Matrices and Data | v2 pp.3–4 Method、p.7 Improving Efficiency via rSVD、p.10 App. Alg.2。Halko 等、Mahoney 2011 是文中明确采用的随机矩阵计算先例；能量阈值和固定平均 K 下的映射由本文指定，缺第三个同式分配来源。 |
| 跨 · 把动态预算直接传给现有删槽或合并选择器 | D FastV；D PyramidDrop；D VisionZip | v2 p.5 Token Selectors、p.6 RQ2/Table 1、p.10 Appendix 配置。三者都是实际接入模块。VisionZip 保留 contextual tokens；PDrop 多层使用预算，FastV 在早层剪，三条证据指向不同接口。 |

## 反复出现的机制簇与低命中机制

按主干与近邻的输出对象拆开看，有四组接近关系，各组可以重叠。下列数量都是本台账的去重论文数。

| 机制簇 | 可对照的具体实现 | 能从引用中读出的结论 |
|---|---|---|
| 主表示加局部补充 | Braco 的低频主槽＋稀疏空间池化，FreshMem 的多尺度频率记忆＋高范数残留，SpecFlow 的原位选槽＋丢弃集合两摘要；前两项覆盖核心 2/2。 | 两篇核心都保留了局部补偿通道。仅 Braco 直接署名 TokenLearner/sparsemax；FreshMem 从范数和事件设计出发。SpecFlow 的均值、远端锚点和真实 K+2 又是第三种构造。 |
| 何处分配预算 | SparseVLM 按每次输入、当前语言层的注意力秩分配；METEOR 用离线估计、特定编码器×层的平均秩；AgilePruner 调相似阈值；PruneSID 按原特征相似性设图像级预算；E-AdaPrune 根据能量阈值改每图总数；SpecFlow 按区域分配；WFS-SB 按段分帧；TACT-KV 分配 bits。 | 相同术语“自适应”的约束量、决策层与更新频率各异。E-AdaPrune 实际把预算交给三个命名基线，是直接复用的证据。不能据此认为频域主干已普遍做到按图问动态路由。 |
| 选择、回收与保位 | SparseVLM 的密度峰回收、CLSE 的可选同策略、SpecFlow 的两摘要、Braco 的学习池化都能把多个 patch 的信息压进少量槽。 | 明示的跨文回收关系为 SparseVLM → CLSE；PruMerge → FreshMem 的明确归因只到“质心”。需要把合并对象、权重、原位置和附加槽分别写出。 |
| 低秩保留的对象 | ST-Pruner 从视觉矩阵导出奇异值加权支撑分；SVD-Prune 用统计杠杆；QViD 对 query–vision 交互取主方向；AttentionPack 存因子并对 token 选择解压秩。 | 前三者产生原位子集，第四者恢复逻辑 KV。相同 SVD 分解不足以标记相同上游或相同单位。 |

**在两篇额外机制核心中，LLaVA-PruMerge 是唯一同时出现在两者机制邻接行的视觉压缩论文。** Braco 的相关工作和基线表列它，FreshMem 的事件质心位置直接引它；后者的来源标注只落在具体子操作。FastV 在全表高频，核心两篇均未将它列为实际接入组件。把“曾作明确对照”“用于某个子操作”和“作为基线被评测”混计，会把这几种不同关系变成错误的影响叙述。[Braco v2 §2 与 Table 1](https://arxiv.org/pdf/2609.35232v2#page=3) · [FreshMem v2 p.6](https://arxiv.org/pdf/2602.01683v2#page=6) · [E-AdaPrune v2 的外挂选择器](https://arxiv.org/pdf/2603.05950#page=5)

### 有明确原型、核心方法中未见实现的组合

以下“0/2”仅表示两篇六会非 V0 核心均无该实际组件。全文的背景引用和 baseline 仍可能出现其名字。原论文证明各自场景内的实现，这些结合摩擦属于 workspace-inference。

| 原型 | 已核机制与时间次序 | 移到 Fourier 主干时需要解决的问题 |
|---|---|---|
| 条件 DPP，CDPruner，0/2 | 2025-06-12 首发。以问句相关性对各候选的特征相似核加权，贪心近似选择高条件多样性的原 patch 子集。该日期早于 Braco、FreshMem。 [NeurIPS 正式版 pp.4–6 §3](https://proceedings.neurips.cc/paper_files/paper/2025/file/2433fec2144ccf5fea1c9c5ebdbc3924-Paper-Conference.pdf#page=4) | 待选集合若是有正负系数的频率槽，原 patch 的文本相关性及空间语义需重新定义。对原格局部补槽应用 DPP 则须把选择耗时、问题依赖、与低频主槽的冗余放进同一总 K。 |
| 按 RoPE 维段保存多个来源位置，PPE，0/2 | 2025-10-27 arXiv 首发；ICLR 2026 正式版。不同旋转维段分配同一聚类的多个原时空位置；合并特征可因此携带多组位置线索。 [ICLR 正式版 pp.4–6 §§3.2–3.3](https://proceedings.iclr.cc/paper_files/paper/2026/file/6e73c39cc428c7d264d9820319f31e79-Paper-Conference.pdf#page=4) | 原 patch 聚类有有限成员列表，全图 DCT 基在整格有支撑并有符号。如何为一个频率槽挑多个原锚点、如何与 2D 基坐标及动态网格 M-RoPE 共存，会改变该位置编码的含义。 |
| 生成时按需恢复视觉集合，DSTP，0/2 | 2026-04-14 首发；FreshMem 已在 02-02 公开，故 DSTP 只作当下机制对照，时间上不能成为 FreshMem 的历史来源。DSTP 在生成阶段从被删候选中重新查取，与初始上下文集求并；论文给出瞬时预算 $k \leq k^* \leq 2k$。 [DSTP v2 pp.8–10](https://arxiv.org/pdf/2604.12358v2#page=9) | 只保存截断系数时，已丢频带没有可查取的原局部 KV。保留额外特征或重新视觉编码会改变内存和时延，应对齐峰值和随步变化的长度，并报告实际回答长度。 |
| 极值抑制与稀疏学习池化的交接，0/2 的分支内 NMS | PruneSID 在语义组内按相似性抑制，Braco 在每个输出槽独立对空间 logits 作 sparsemax。前者约束已选代表的两两近似，后者控制每个槽内的非零权值。 [PruneSID §§3.2–3.4](https://arxiv.org/pdf/2603.09480v2#page=4) · [Braco App. I.2](https://arxiv.org/pdf/2609.35232v2#page=18) | 即便每个池化槽本身很稀疏，不同槽仍可重复抓取同一区域。增加槽间排斥会改变训练目标与候选顺序，需保持相同总槽数和训练数据才能判定由何产生差异。 |

**来源自述的边界。** FreshMem v2 p.5 的 [48] 原题为 *BERT Rediscovers the Classical NLP Pipeline*，p.6 的 [43] 原题为 *LLaVA-PruMerge*；文中的确用它们解释特征幅值和语义质心。这只能证明 FreshMem 作者如何表述动机。[48] 的研究对象是语言表征层，[43] 的 token 合并也未验证流式视频事件合并阈值。[FreshMem v2 pp.5–6、Refs.43/48](https://arxiv.org/pdf/2602.01683v2#page=5) · [Tenney 等原论文](https://aclanthology.org/P19-1452/) · [PruMerge §3](https://arxiv.org/pdf/2403.15388#page=4)

已核的引用或主表出现次数无法给设计排序带来独立的精度证据。复用者把某基线当作具体组件时，后续对比至少要把“原选择器＋同一预算器”作为独立对照，才能分辨优势来自改分配、改选择还是两者合用。[E-AdaPrune v2 p.6 RQ2/Table 1](https://arxiv.org/pdf/2603.05950#page=6)


### 直接引述的原文定位索引

下列短语对应最容易被误读为“整套方法继承”的位置。编号沿用各论文的参考文献序号。

| 目标 | 方法原文短语 | 能落实到的关系 |
|---|---|---|
| FreshMem | “leveraging observations in [48]” / “semantic centroid [43]” | v2 p.5 Eq.4 是特征范数动机，p.6 Eq.8 前是质心；不能把事件分段和合并阈值一并归给 PruMerge。 |
| TACT-KV | “fixed orthogonal rotation shared across all bins [6]” / “Lloyd–Max boundary table [30]” | v1 p.5 §2.4，一条指 QuIP 的旋转，一条指 Lloyd 的量化码表。 |
| MuKV | “following ReKV [9]” | CVPR PDF p.5 §4.1 具体到检索块数 64；半层级重排没有相同出处。 |
| AgilePruner | “adopt the notion of erank” | ICLR PDF p.4 §3 直接采用 Roy–Vetterli 的度量；相似阈值见 p.7。 |
| PruneSID | “inspired by object detection NMS” | ICLR PDF p.2 §1 对 Neubeck & Van Gool 的明确归因，组内 PSCA 配额另见 pp.4–5。 |
| SpecFlow | “two coreset-style sinks” | ICML PDF p.5 §4.3 在两个汇总槽处引 Feldman & Langberg；两槽构造没有通用 coreset 误差保证。 |
| CLSE | “adopts the same token recycling strategy” | v1 p.8 实验分析直接指向 SparseVLM；跨层频谱打分是 CLSE 自身实现。 |
| QViD | “primary baseline throughout our experiments” | v1 p.6 §4.1 明述 V²Drop 的对照身份，对应 C。 |
| WFS-SB | “localized Maximal Marginal Relevance (MMR) approach [4]” | CVPR PDF p.5 §3 明确给予段内取帧规则的来源；段间配额另算。 |
| SparseVLM | “density peak aggregation algorithm (Rodriguez, 2014)” | v4 p.4 §3.3 Eqs.8–10，被删子集的聚类。 |
| METEOR | “extend the findings in [37] from CNNs to Vision Transformers” | v1 p.4 §3.2，HRank 的期望秩观察被明确推广到视觉编码器。 |
| WaveZip | “BLIP-ITM-LARGE-COCO [9]” | v2 p.5 §4.1 确认使用冻结评分器；小波门控不在 BLIP 来源的边界内。 |
| RDTok | “dynamic programming over the spent budget [11]” | v1 p.2 §2.2，离散位率动态规划。 |
| ST-Pruner | “randomized rank-R SVD approximation [8]” | v1 p.4 §3.2 的 Halko 随机 SVD；反向图文符号逻辑有单独作者来源。 |
| SVD-Prune 扩展 | “statistical leverage scores [20]” | v1 p.3 §3.3 的 CUR/杠杆分；候选能量阈值与输入插点分开。 |
| MedSTP | “fixed Sobel kernels [44] are applied channel-wise” | v1 p.5 §3，核以及施加位置都给出；有界乘子为 MedSTP 的组合。 |
| E-AdaPrune 扩展 | “We integrate E-AdaPrune with diverse” | v2 p.5 Token Selectors 后逐项列出三种选择器，p.6 RQ2 和 p.10 配置再次确认。 |

## 窗外补查的两项机制短卡

这两篇的首稿均早于 2026-05-30。下列边单独呈现，21 个目标、机制行计数与非 Fourier 论文榜均据上文母集复算。D、C、B、U 沿用前文定义。

### Fre-Res，视频残差时间频率编码

2026-05-10 v1，2026-07-15 v2；预印本。旧稿 Table 4 已有双支路和融合消融，7 月修订沿同一研究身份。以下页码来自 v2。[版本史](https://arxiv.org/abs/2605.16366) · [v2 正文](https://arxiv.org/pdf/2605.16366v2#page=4)

| 增量 | 最接近对象 | 证据位置与边界 |
|---|---|---|
| 稀疏 I 帧作空间锚，密集帧相对锚的潜变量残差作一维时间 DCT，并截低频 | D 经典视频编码的参考帧／残差原则（作者未署具体论文）；C Fourier Compressor；B FreqKV | p.4 §2.3 明示受视频 codec 启发，并将自身与逐图空间低通对照。pp.5–6 §3.3 规定潜特征 GoP 内的时间变换；FreqKV 的对象是 KV 序列。作者没有点名某一历史标准为其原型。 |
| 原始锚帧在每个 3×3 区块删除最低能量 patch，保留原位覆盖 | B *Learning to Inference Adaptively for Multimodal Large Language Models* [29]；B LLaVA-PruMerge；B FrameFusion | p.5 §3.2 的 [29] 贴在位置敏感推理动机处，后两者来自 p.3 §2.2 的选择/合并前史。三者均未被作者指定为每块保留 8/9 的实现来源。 |
| 用空间锚作 query，在局部掩码内吸收残差频率；保留动态锚、静态背景和全局频率摘要 | B Mäkitalo [16]；U Flamingo（2022） | p.6 §3.4 在动态锚句后引 [16]，查 p.15 References 为无线电频率–语言建模，未见该来源提出该局部吸收式。Flamingo 的跨注意力/视觉潜查询是较早的算子近邻，其查询和源内容均不同，目标全文未检得该题名。三种输出并存的已核同构前作不足三篇。[Flamingo §2](https://proceedings.neurips.cc/paper_files/paper/2022/file/960a172bc7fbf0177ccccbb411a7d800-Paper-Conference.pdf#page=4) |
| 混合接口以 RawAdapter 对齐特征，类型嵌入区分支路，训练 gate 平衡量级 | U BERT（2018，segment embedding）；U Flamingo（2022，门控视觉交互） | p.6 §3.5 给出三步顺序，未署第三篇直接模块来源；两项 U 分别解释来源标签与学习门控。BERT 用于标示序列 A/B，Flamingo 的门控在视觉跨注意力层，均未提出此处的双支平衡器。 [BERT v1 p.4 Fig.2](https://arxiv.org/pdf/1810.04805v1#page=4) · [Flamingo §2](https://proceedings.neurips.cc/paper_files/paper/2022/file/960a172bc7fbf0177ccccbb411a7d800-Paper-Conference.pdf#page=4) |

### PromPrune，固定总槽内的显著与覆盖分额

2026-03-16 arXiv v1，预印本。谱信号给每张图分配两种选槽的额度，实际输出是原位视觉 token。这里的 DPP 使用视觉余弦相似度，待选集合排除先挑出的显著 token；没有 CDPruner 的文字条件权重。[v1 pp.6–9 §§3.2–3.4](https://arxiv.org/pdf/2603.14892v1#page=6)

| 增量 | 最接近对象 | 证据位置与边界 |
|---|---|---|
| 视觉矩阵的奇异值平方谱熵作语义集中度代理，固定总 K 下设置两路预算 | D RankMe [10]；D *Tracing the Representation Geometry of Language Models from Pretraining to Post-training* [20]；C VisPruner [40] | p.6 §3.2 Eq.3 明示 “Inspired by prior work on effective rank analysis”，pp.7–8 §3.3 Eqs.4–6 将归一熵映射为分额。两个来源解释谱度量，VisPruner 在 p.4 §2 是固定混合策略的代表性对照。 |
| 先按视觉编码器倒数第二层的 CLS→patch 多头注意力取显著子集 | B VisPruner；B FastV；B SparseVLM | pp.8–9 §3.4 Eq.7 明确 CLS 的位置；p.4 §2 区分多种注意力方案。FastV 用早期语言层、SparseVLM 用文本引导，两者只作信号家族背景。 |
| 在剩余候选中按视觉余弦核行列式选覆盖集，并入第一阶段 | D Kulesza & Taskar 2012 的 DPP [17]；D Chen、Zhang 与 Zhou 2018 的快速贪心 MAP [4]；U CDPruner | v1 p.9 §3.4 Eqs.8–10 直接引 [17] 和 [4]。全文与书目未检得 CDPruner 题名；后者 2025-06-12 已公开，原文 pp.4–6 以问句相关性重加权核。两者共享行列式目标，条件信息及预算边界不同。[CDPruner 正式版 §3](https://proceedings.neurips.cc/paper_files/paper/2025/file/2433fec2144ccf5fea1c9c5ebdbc3924-Paper-Conference.pdf#page=4) |

两张短卡补出了真正使用 DPP 的谱信号近邻。前文“条件 DPP 在两篇六会核心中为 0/2”仍以这两篇核心与带问题权重的实施条件为限。
