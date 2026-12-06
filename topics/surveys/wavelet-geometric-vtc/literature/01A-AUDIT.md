# Phase 1 独立核查

2026-12-02，Tier 1。经典清单 14 项明确标为重点候选（C02、03、05、06、08–13、16、17、19、20），现代清单推荐 28 项（M01–13、21–27、38–44、54），另荐撤稿作品 WaveAttNet。抽样总体 43 项。以下 22 项读到原论文相关页段，覆盖 51.2%。其余 21 项留到 Phase 2 按选定范围核读。题名筛选索引、平台记录和工程文档单独计。

| 受查材料 | 原页和独立核对结果 |
| --- | --- |
| C06、C08 | [双树教程](https://www.math.ucdavis.edu/~saito/data/summer08/selesnick-baraniuk-kinsbury-cwt.pdf#page=1) p.1 与二维段确认近似移位不变和二维 4 倍实数系数；[Steerable Pyramid](https://www.cns.nyu.edu/pub/eero/simoncelli95b.pdf#page=2) 表 1 明列 4k/3。二者倍率针对不同表示。 |
| C09、C11 | [Contourlet](https://minhdo.ece.illinois.edu/publications/contourlet_txform.pdf#page=12) 式 45 的近似率依赖正则性与边缘假设，实验需单列。[FDCT](https://curvelet.org/papers/FDCT.pdf#page=34) 表 2、3 各自计 wrapping、USFFT 的运算时间和反演误差。 |
| C12、C13 | [Shearlet 理论](https://www.math.uh.edu/~dlabate/shear_GL.pdf#page=6) 定理 1.2 为特定函数类与 N 项近似的平方误差界。[ShearLab v1](https://arxiv.org/pdf/1402.5670v1#page=32) 的总结回指图 13 的 CUDA 时间，实测对应其自身重构任务。 |
| C19、C20 | [散射理论 v3](https://arxiv.org/pdf/1101.2286v3#page=3) 区分有限窗口稳定性与随窗口增大得到的平移不变极限。[散射网络](https://www.math.ucdavis.edu/~saito/data/DeepNets/bruna-mallat_inv-scat-convnet.pdf#page=9) 表 2 给出能量衰减诊断；分类效果需另读分类表。 |
| M01、M02、M03、M04 | [TREWA 匿名稿](https://openreview.net/pdf?id=jdu24QufJY#page=8) 表 7 具有多基和 FPS 对照；[WaveZip v2](https://arxiv.org/pdf/2607.23265v2#page=5) 表 1 的 100% 行三任务均分 59.0，为视频接口；[Tokenizer v1](https://arxiv.org/pdf/2405.18616v1#page=8) §5 区分输入图尺寸、隐藏宽度与模型训练；[WAVECLIP v1](https://arxiv.org/pdf/2509.21153v1#page=3) §3.2 的分级因果掩码允许复用旧层级 KV。 |
| M09、M13 | [Adaptive Wavelet Pooling](https://proceedings.mlr.press/v130/wolter21a/wolter21a.pdf#page=6) 表 1 比较 MNIST pooling；[WTConv](https://arxiv.org/pdf/2407.05848#page=14) 表 8 在相同各层分解数、5×5 配置下给出 Haar/db2/db3 的 81.75/81.68/81.56 Top-1。两者任务均属视觉骨干。 |
| M21、M22、M25、M26 | [WaLLoC v1](https://arxiv.org/html/2412.09405v1) §3.4 在小波包与逆变换之间实施可学有损变换；[Li 等](https://arxiv.org/pdf/2402.18761#page=8) 表 I 是分阶段预训练配置；[Sahin 等](https://arxiv.org/pdf/2212.03616#page=2) 解释 CDF 9/7 提升与熵模型；[Li](https://arxiv.org/pdf/2101.11306#page=3) 的广义 lifting 与 coupling layer 对应。压缩码率和下游视觉槽分别记。 |
| M38、M41、M42、M54 | [CrackLIFT](https://link.springer.com/article/10.1007/s44443-026-01379-x) §§4.4.1–2，表 9 是组件累加，表 10 在固定 BFIM/WFAL 后切换编码器基底；[混合裂纹分类](https://www.mdpi.com/2313-433X/10/9/215) 表 3–4 的 99.69% 来自 ResNet-50、curvelet 和 LDA；[铸坯分类](https://www.mdpi.com/2076-3417/9/21/4668) §5.5 相同 KLPP 下三种变换为 93.55/94.35/95.16%；[WE-PaDiM v1](https://arxiv.org/pdf/2508.16034v1#page=8) §4.4 支持按骨干与像素/图级指标分别择基。 |

## 出版、撤稿与工程来源

- 已核对 WaveAttNet 的 OpenReview 作者索引完整记录，精确题名后依次是 Long Chen 等作者、2025-09-17、2025-11-12 修改和 ICLR 2026 Conference Withdrawn Submission。Re2IC 和 TREWA 匿名 PDF 封面可核投稿身份；此次未取到官方决定全文与审稿意见。社区聚合站分类和 PDF 上的投稿字样都不能用于引述评审批评。[WaveAttNet 作者索引](https://openreview.net/search?content=authors&group=all&sort=cdate%3Adesc&source=forum&term=~Jiangrong_Shen1) · [Re2IC 原稿](https://openreview.net/pdf?id=6KeQR225Hw#page=18)
- G01 当前官方 API 明示 `dwt_max_level` 的判据为至少存在一个系数免受延拓污染。G09 固定 commit 的 README 明示 RTX A6000、FP32、卷积核 5，相对原始 WTConv 约 2.9×，同文列有不同后端和精度限制。G31 与 G09 属同团队一条实现链，E4 讨论不计为独立验证。[PyWavelets Notes](https://pywavelets.readthedocs.io/en/latest/ref/dwt-discrete-wavelet-transform.html) · [固定版本 Fast WTConv](https://github.com/BGU-CS-VIL/WTConv/blob/4a84da2218924b3973de2235d641f2ecf969c346/fast_wtconv/README.md)
- Phase 1 的 E1/E2 反映具体版本和载体。E3/E4 的 API 行为、维护者测量、个案反馈各有使用范围。期刊题名筛选可引导后续查阅。当前没有同协议证据支持“高阶小波在 MLLM 工业读数任务普遍胜过 Haar 或 DCT”。

## 纠错与结论

| 旧判断或定位 | 原证据、修订与复核 |
| --- | --- |
| C11 只给 p.31 的 §8 入口 | 实表标题位于 PDF p.34。现有 C11 含章节和实表页。verified。 |
| 经典段曾写“正文无 GPU/下游任务实测” | ShearLab 原稿 p.32 讨论 CUDA。旧泛指已移除，C13 已加原页与图号。verified。 |
| 把 Waving Goodbye to Low-Res 计为 ICLR 2026 撤稿 | OpenReview 作者页中，紧随该题名的是 CoRR 2023，同页的其他论文标 withdrawn。现代分支已删除该项撤稿标签。verified。[作者索引](https://openreview.net/profile?id=~Federico_Raue1) |
| 拟抽取“审稿人反复批评” | 现有记录有投稿 PDF、单篇撤稿字段和部分评审索引；审稿正文仍缺。该方向保留为材料缺口，研究对照及对失败风险的解释归 workspace-inference。pending-check，仅影响以评语为依据的结论。 |

A1 抽查和上述修订已复核，支持进入 Phase 2。独立审查覆盖抽样原页和声明的版本边界；现代分支若在后续取得审稿正文，需按论坛、帖号及时间单独核实。
