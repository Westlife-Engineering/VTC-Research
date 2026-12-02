# 经典小波与多尺度几何分析入库候选

**2026-12-02 动态排重结果**。筛出 12 篇具备可读原件和独立知识增量的学术来源，覆盖正交、双正交、双树复小波、Contourlet/Curvelet/Shearlet、Lifting 和 Scattering。以下 DOI 指正式发表身份，原件另标实际可读版本。候选选择属于 Phase 3，实际来源 ID、归档和 Wiki 状态由 Phase 5 按 MLLM 当时规则统一维护。

## 排重依据

- 执行时 `maintenance/source-registry.json` 为 schema v1，登记 93 项。基于正规化题名及别名、作者/论文年、DOI/arXiv、下载版本和官方 URL，对照 registry、`wiki/index.md`、来源页和 Raw 文件名。12 篇的 DOI、arXiv 主编号或正文题名均无现有登记或唯一来源页命中。对 `raw/` 139 份 PDF 还以同大小文件计算 SHA-256，12 个实际入选原件均无字节重复。此证据界定的是原件和独立来源页增量。
- 已有 S072（Mallat 1989 的 *A Theory for Multiresolution Signal Decomposition*，DOI `10.1109/34.192463`）、S070（Burt–Adelson，Laplacian Pyramid）、S090（Ahmed 等，DCT）、S065（WaveCNet，arXiv:2005.03337）、S078（Wave-ViT，arXiv:2207.04978）、S035（Braco，arXiv:2609.35232）、S036（Fourier Compressor，arXiv:2508.06038），均实查了 `read / complete` 及登记里的原件和唯一页存在性。S035 参考文献还引 Mallat 1989 的 *Multiresolution Approximations and Wavelet Orthonormal Bases of L²(R)*（DOI `10.1090/S0002-9947-1989-1008470-5`）。后者是独立作品，已有参考引用，本批由 S072 承担多分辨率入门，保留其引用关系。C19 的 *Group Invariant Scattering* 属 2012 独立来源。
- 现行分类表提供 `vision/representation`，与已有 Mallat DWT、Laplacian Pyramid、DCT 的主归属一致。11 篇研究论文使用该主目录，Wiki 计划落 `wiki/papers/vision/representation/<简称>.md`，原件落 `raw/papers/vision/representation/<简称>.pdf`。建议使用的主题路径缩写只用于此表。**金字塔**是 `wiki/vision/Feature-Pyramids-and-Visual-Interfaces.md`，**信息利用**是 `wiki/efficiency/Compression-Information-and-Utilization.md`，**视觉预算**是 `wiki/vision/Resolution-and-Token-Budget.md`，**视觉目标**是 `wiki/vision/Objectives-and-Transfer.md`。登记 `integrated_topics` 时以正文实际承担的定义、对照、限制或纠错为准。

C06 原件第一页明确为 tutorial，按 MLLM 的 survey 类型归档，唯一页与原件分别落在 `wiki/surveys/Dual-Tree-Complex-Wavelet-Transform.md` 与 `raw/surveys/Dual-Tree-Complex-Wavelet-Transform.pdf`。原图示及作者阐释可直接核对，被综述论文的实验和首创主张仍需回到各自来源。

## 12 项待入库来源

| 候选与计划简称 | 发表身份及可用原件 | 建议纳入的独立知识 |
| --- | --- | --- |
| C02 · `Daubechies-Compactly-Supported-Wavelets` | Ingrid Daubechies，*Orthonormal Bases of Compactly Supported Wavelets*，CPAM 41(7), 1988。期刊排版 88 页。 [Duke 原 PDF](https://sites.math.duke.edu/~ingrid/publications/cpam41-1988.pdf) · [正式 DOI](https://doi.org/10.1002/cpa.3160410705) | **金字塔**。接到 S072 的滤波器组出处，把正交、消失矩、平滑度和 tap 支撑拉到同一条构造链。§4、Tables 1–2 将长期依赖的支撑长度和正则性之间的参数约束落到原表。 |
| C03 · `CDF-Biorthogonal-Wavelets` | Albert Cohen、Ingrid Daubechies、Jean-Christophe Feauveau，*Biorthogonal Bases of Compactly Supported Wavelets*，CPAM 45(5), 1992。期刊排版 76 页。 [Duke 原 PDF](https://sites.math.duke.edu/~ingrid/publications/CPAM_1992_p485.pdf) · [正式 DOI](https://doi.org/10.1002/cpa.3160450502) | **金字塔、信息利用**。由同一组分析/合成对偶滤波器定义可逆性，再用 §6 Tables 6.1/6.2 分清对称线性相位、小图延拓与有限抽样中心。标准 5/3 与 9/7 的确切实施参数另指 T.800 Annex F/J。 |
| C06 · `Dual-Tree-Complex-Wavelet-Transform` | Ivan W. Selesnick、Richard G. Baraniuk、Nick G. Kingsbury，*The Dual-Tree Complex Wavelet Transform*，IEEE Signal Processing Magazine 22(6), 2005。期刊排版 29 页。 [出版原页镜像](https://www.math.ucdavis.edu/~saito/data/summer08/selesnick-baraniuk-kinsbury-cwt.pdf) · [正式 DOI](https://doi.org/10.1109/MSP.2005.1550194) | **金字塔、视觉预算**。Figs. 11、14–17 连接近半采样延迟、复相位、六方向与四倍实标量。区分抽样基向移的定义和幅值近稳定，说明方向通道与 LLM 序列槽数需要分账。 |
| C09 · `Contourlet-Transform` | Minh N. Do、Martin Vetterli，*The Contourlet Transform: An Efficient Directional Multiresolution Image Representation*，IEEE TIP 14(12), 2005。作者排版 16 页。 [Illinois 作者原 PDF](https://minhdo.ece.illinois.edu/publications/contourlet_txform.pdf) · [正式 DOI](https://doi.org/10.1109/TIP.2005.859376) | **金字塔**。把已有 S070 LP 串到非可分离的方向滤波器组，§III 给方向与冗余，§VI 的 9/7 LP、23/45 DFB 和 Fig. 17 给实现边界。长支撑会产生更多边缘显著系数，是小网格的重要反例。 |
| C10 · `Curvelet-Tight-Frames` | Emmanuel J. Candès、David L. Donoho，*New Tight Frames of Curvelets and Optimal Representations of Objects with Piecewise C² Singularities*，CPAM 57(2), 2004，在线发表于 2003-11-14。2002-11 Stanford 作者稿 39 页，首页题名写作 “…Objects with C² Singularities”，正式 DOI 题名多出 Piecewise。 [Stanford 作者原 PDF](https://candes.su.domains/publications/downloads/CurveEdges.pdf) · [正式 DOI](https://doi.org/10.1002/cpa.10116) | **信息利用**。§1.5–1.6、Theorems 1.2–1.3 定义分段光滑的曲边类、阈值和平方 $L^2$ 近似率。条件用来限定“细线更稀疏”，向 C11 引出数字实现和计时。 |
| C11 · `Fast-Discrete-Curvelet-Transforms` | Emmanuel J. Candès、Laurent Demanet、David L. Donoho、Lexing Ying，*Fast Discrete Curvelet Transforms*，Multiscale Modeling & Simulation 5(3), 2006。作者稿 44 页。 [Curvelet 项目原 PDF](https://curvelet.org/papers/FDCT.pdf) · [正式 DOI](https://doi.org/10.1137/05064182X) | **信息利用、视觉预算**。§§3–5 比较 wrapping 与 USFFT，§7 限定边界周期化，§8 Tables 2–3 保留不同网格的操作含义、重建误差和历史耗时。为“理论稀疏与实际部署成本”的判断提供实证边界。 |
| C12 · `Shearlet-Sparse-Approximation` | Kanghui Guo、Demetrio Labate，*Optimally Sparse Multidimensional Representation Using Shearlets*，SIAM J. Math. Anal. 39(1), 2007。作者稿 20 页。 [Houston 作者原 PDF](https://www.math.uh.edu/~dlabate/shear_GL.pdf) · [正式 DOI](https://doi.org/10.1137/060649781) | **信息利用**。按 Theorems 1.1–1.2、附 A 分开剪切方向、各向异性伸缩和逼近假设。正文保留作者对有限角点及更低边缘光滑性的适用范围，以便讨论真实裂纹。 |
| C13 · `ShearLab-3D` | Gitta Kutyniok、Wang-Q Lim、Rafael Reisenhofer，*ShearLab 3D: Faithful Digital Shearlet Transforms Based on Compactly Supported Shearlets*，ACM TOMS 42(1), 2016。所读 arXiv:1402.5670v1 39 页。 [固定 v1 原 PDF](https://arxiv.org/pdf/1402.5670v1) · [正式 DOI](https://doi.org/10.1145/2740960) | **视觉预算、信息利用**。Figs. 10–11 给方向数、数字框架冗余、去噪质量和计时边界。将 25/49 倍实存储与可用于 VLM 的稀疏方向摘要分开，保留替代变换与 CUDA 配置的可比限制。 |
| C16 · `Sweldens-Lifting-Scheme` | Wim Sweldens，*The Lifting Scheme: A Custom-Design Construction of Biorthogonal Wavelets*，ACHA 3(2), 1996。作者 PDF 29 页，正文段落采用逆序排列，标题页位于 PDF 物理 p.29。 [Bell Labs 作者原 PDF](https://cm-bell-labs.github.io/who/wim/papers/lift1.pdf) · [正式 DOI](https://doi.org/10.1006/acha.1996.0015) | **金字塔、信息利用**。§§3–4、§8 区分保持基准和在满足双正交后可自由调整的部分，回读插值 scaling function 表和可逆问题。正文首次出现时注明 PDF 物理页顺序，便于回证。 |
| C17 · `Lifting-Factorization` | Ingrid Daubechies、Wim Sweldens，*Factoring Wavelet Transforms into Lifting Steps*，JFAA 4(3), 1998。期刊排版 23 页。 [Duke 原 PDF](https://sites.math.duke.edu/~ingrid/publications/J_Four_Anal_Appl_4_p247.pdf) · [正式 DOI](https://doi.org/10.1007/BF02476026) | **金字塔、视觉预算**。§§4–8 的多相分解、整数变换和表 1.1 给 lifting 的操作数与逆序更新对应，支撑学习式短核设计与算子效率的分账。该文 DOI 和证据职责与 C16 不同。 |
| C19 · `Group-Invariant-Scattering` | Stéphane Mallat，*Group Invariant Scattering*，CPAM 65(10), 2012。所读 arXiv:1101.2286v3 79 页。 [固定 v3 原 PDF](https://arxiv.org/pdf/1101.2286v3) · [正式 DOI](https://doi.org/10.1002/cpa.21413) | **视觉目标、信息利用**。§2 的窗口散射、平移不变极限与对小变形稳定给出机制区分。纯固定特征对需要位置的视觉读出应明确窗口大小、局部分辨与信号假设。 |
| C20 · `Invariant-Scattering-Convolution-Networks` | Joan Bruna、Stéphane Mallat，*Invariant Scattering Convolution Networks*，IEEE TPAMI 35(8), 2013。期刊排版 15 页。 [刊印原 PDF 镜像](https://www.math.ucdavis.edu/~saito/data/DeepNets/bruna-mallat_inv-scat-convnet.pdf) · [正式 DOI](https://doi.org/10.1109/TPAMI.2012.230) | **视觉目标、信息利用**。§3.3–3.4 Tables 2–3 与 Fig. 4 支撑路径有无二阶时的统计差异，说明 DCT 还能压散射尺度和方向轴，把窗口稳定与分类、纹理实证接起来。 |

## 原件核验与并行交接

12 个缓存均以实际 PDF 打开并计算 SHA-256。以下是本轮缓存版本的物理页数与字节指纹，Phase 5 归档前后重算。缓存位于工作区 `.tmp/wavelet-geometric-vtc/originals/`，遇文件缺失可据上表原件 URL 重新获取并核对版本与字节。缓存指纹用于交接，正式 Raw 路径与来源登记以 MLLM 的验收结果为准。

| 候选 | PDF 页数 | SHA-256 |
| --- | ---: | --- |
| C02 | 88 | `fd6f32841f67cb61489d4202692bab5f59e1f2416f153de477bafb452028d2df` |
| C03 | 76 | `fb7838c0693930481964791db8b66fd8a52a6081be478cb175c0d8a59e3da379` |
| C06 | 29 | `859a1af62ece66851bbc169d83b1e194a8e1fd49d851bd5e8393aadd3a475139` |
| C09 | 16 | `5213487eb372016c7dd8855ff1fe2c5882c9239a408fc1814a306fcb19e98608` |
| C10 | 39 | `aeda7bcb6c9f785e9c355058d1e3b75701b32133822e56e4bf612c923bdb15b8` |
| C11 | 44 | `879abc00b34f95a803d0082e18bfa1efbb6327d0e8726b89d889550bc49a2886` |
| C12 | 20 | `aa51a14239d63b26e29b63d41713d796750137d61b8ff6070ea4068ed0dbf0e8` |
| C13 | 39 | `502c93a7808867a66aa315fdacdeeeca35992cdc77390a6d381c167e2dd3fb7a` |
| C16 | 29 | `c903ff8e81f390395e46484a6607f8c402c2f3a5d3b3d8042dada35f9a1467e6` |
| C17 | 23 | `bc1dc137e75269a95cf4734b33859e8f82a7dc6bc9e23abc2847142054a6c0d9` |
| C19 | 79 | `2c954a5f1308dccfa0e63248d244b3ee9f5662751421a5b3904d117a598c7906` |
| C20 | 15 | `acd316df3e67e7b2e26033afe18cc09e828ca6c4f68dc63138569e445811a047` |

若终审仍保留 12 篇，可按 C02/C03/C16/C17、C06/C09/C10/C11、C12/C13/C19/C20 三组并行准备，篇数各四。主进程在实际启动时再次读登记表、分配来源 ID 与文件所有权，并串行合并共享主题、登记表、索引和日志。C04 图像编码先例、C08 可转向金字塔、C14 Bandelet 和 C26 未抽样 Contourlet 留作已有全景的扩展入口。当前候选在各主要家族已有首批直接证据。
