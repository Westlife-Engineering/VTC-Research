# 视觉细节从哪里来？33 篇方法论文的消融与附录
     
**给导师的简答。** 视觉模型可以用同一末层图构造多个输出步幅，也可以访问同格的较早层，或者重新编码高分图像。三条路径都可能提高成绩，只有最后一条重新读到了输入像素。频域方法还须证明，在相同取样与读取条件下，选择频带比空间聚合更有用。这里按同论文的可控改动核查证据。

[中文导读](READABLE-GUIDE.md) · [横向消融真相总表](#cross-study) · [MLLM 页面增强建议](#kb-notes) · [单卡判别方案](../designs/04-RESEARCH-OPPORTUNITIES.md)

**阅读口径。** [任务书](../history/plans/GPT-DEEP-READ-PLAN.md)的 26 个编号中，7 个各含两篇独立工作，因此正文有 33 个六项小节。各节先列实际版本与范围。表图数据是论文报告值，关于工业微缺陷和小 Qwen 的启示是本课题推断。时间与质量仅在原表的测量边界和数据划分内比较。原文未给出的对照与另行发布、此次未能核读的附件分别记录。

| 目的 | 逐篇入口 |
|---|---|
| A　理解金字塔与采样 | [FPN](#paper-1) · [ViTDet](#paper-2) · [Laplacian Pyramid](#paper-3a) · [Framing Pyramids](#paper-3b) · [Mallat](#paper-4) · [PANet](#paper-5a) · [EfficientDet / BiFPN](#paper-5b) · [HRNet](#paper-6) · [OctConv](#paper-7) · [BlurPool](#paper-8a) · [MViTv2](#paper-8b) |
| B　比较视觉语言接口 | [TokenPacker](#paper-9) · [原始 DeepStack](#paper-10) · [Qwen3-VL](#paper-11a) · [Interpreting DeepStack](#paper-11b) · [MMFuser](#paper-12) · [Dense Connector](#paper-13) · [S²-Wrapper](#paper-14) · [Cambrian-1](#paper-15) · [初代 LLaVA-UHD](#paper-16) · [FMVR](#paper-17) · [Fourier Compressor](#paper-18) · [Braco](#paper-19) · [FastVLM](#paper-20a) · [PyramidDrop](#paper-20b) |
| C　核对工业指标与代价 | [PatchCore](#paper-21) · [WinCLIP](#paper-22) · [AnomalyCLIP](#paper-23) · [DialBench](#paper-24) · [WDAM](#paper-25a) · [WE-PaDiM](#paper-25b) · [FO-PaDiM](#paper-26a) · [MVTec AD 2](#paper-26b) |

## A. 经典金字塔、多尺度视觉与抗混叠

以下按任务书 A1–A8 编号列出 11 个独立论文身份。本文使用的页码均从 PDF 首张计为第 1 页，有差异时另列印刷页。各传统视觉方法的语言槽数均不适用；下文的空间格或系数数目不可直接换算为 MLLM 槽。

<a id="paper-1"></a>

### 1 · FPN

1. **身份与实读范围。** Lin 等，《Feature Pyramid Networks for Object Detection》，CVPR 2017 正式发表。本轮核对 arXiv:1612.03144v2 PDF pp.3–8 的 §§3–6、图 2–3 和表 1–6，并核查 pp.9–10 参考文献边界。表 1–3 均在 p.6。CVF 条目及作者稿没有另列论文附录。 [作者稿 v2](https://arxiv.org/pdf/1612.03144v2#page=3) · [CVF 会议论文](https://openaccess.thecvf.com/content_cvpr_2017/html/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.html)
2. **方法。** `primary-paper`。ResNet 各阶段最后一块为 $C_2,\ldots,C_5$，步幅 4/8/16/32。以 $1\times1$ 卷积统一到 256 通道，将上一级最近邻放大两倍后逐点相加。每一级另接 $3\times3$ 卷积缓和上采样伪影。RPN 从 $P_2$ 到 $P_6$ 分配 $32^2$ 至 $512^2$ 的锚尺度。RoI 根据区域尺寸分配至 $P_2$–$P_5$，级别为 $\lfloor4+\log_2(\sqrt{wh}/224)\rfloor$ 并限幅。固定提议框实验和 RPN 分开训练，检测头间跨级共享。 [v2 pp.3–6](https://arxiv.org/pdf/1612.03144v2#page=4)
3. **消融。** `primary-paper`。表 1 在 COCO minival 的 RPN，完整 FPN、仅自底向上和无横连自顶向下三行均为 200k 锚。只接融合后 $P_2$ 的 RPN 仍有 750k 锚，整体 AR@1000 比完整少 5.0，S 少 9.8。

   | 表 1 · RPN 特征 | 锚数 | AR@100 | AR@1000 | AR@1000 S | AR@1000 M | AR@1000 L |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: |
   | C4 | 47k | 36.1 | 48.3 | 32.0 | 58.7 | 62.2 |
   | C5 | 12k | 36.3 | 44.9 | 25.3 | 55.5 | 64.2 |
   | 完整 FPN | 200k | 44.0 | 56.3 | 44.9 | 63.4 | 66.2 |
   | 仅自底向上 | 200k | 37.4 | 49.5 | 30.5 | 59.9 | 68.0 |
   | 无横连自顶向下 | 200k | 34.5 | 46.1 | 26.5 | 57.4 | 64.7 |
   | 仅融合后 $P_2$ | 750k | 38.4 | 51.3 | 35.1 | 59.7 | 67.6 |

   表 2 固定完整 FPN 的 RPN 提议，只有检测头特征变化。两张表的分数均按原论文百分制报告。

   | 表 2 · Fast R-CNN 特征 | AP50 | AP | AP S | AP M | AP L |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | C4（conv5 头） | 54.7 | 31.9 | 15.7 | 36.5 | 45.5 |
   | C5（2fc 头） | 52.9 | 28.8 | 11.9 | 32.4 | 43.4 |
   | 完整 FPN（2fc） | 56.9 | 33.9 | 17.8 | 37.7 | 45.8 |
   | 仅自底向上（2fc） | 44.9 | 24.9 | 10.9 | 24.4 | 38.5 |
   | 无横连自顶向下（2fc） | 54.0 | 31.3 | 13.3 | 35.2 | 45.3 |
   | 仅融合后 $P_2$（2fc） | 56.3 | 33.4 | 17.3 | 37.3 | 45.6 |

   表 3 联动更换 RPN 与检测头，按表 2 的列顺序，原报基线 47.3/26.3／分尺度缺报，复现 C4 为 53.1/31.6/13.2/35.6/47.1，C5 为 51.7/28.0/9.6/31.9/43.1，FPN 为 56.9/33.9/17.8/37.7/45.8。 [v2 p.6 表 1–3](https://arxiv.org/pdf/1612.03144v2#page=6)
4. **补充证据和代价。** `primary-paper`。§5.2.2 表 5，R50 共享特征使 AP 33.9→34.3，R101 为 35.0→35.2。共享的 FPN R50 为 M40 上 0.148 s/图，C4 系统 0.32 s/图，骨干共享和更轻的头都参与了系统时间差。§6 表 6 另做实例掩码提议。正文 pp.3–8 未报逐案例失误清单或匹配到相同锚密度的 $P_2$ 扫描。 [v2 pp.7–8](https://arxiv.org/pdf/1612.03144v2#page=7)
5. **方法价值。** `workspace-inference`。去横连使小目标提议召回 44.9→26.5，支持高分辨率阶段信息和自顶向下语义的互补。完整 $P_2$ 已包含这两者，接在固定的多尺度提议之后只损失 0.5 AP。该对比隔离检测头端的多格需求。
6. **本方向。** 对读表可先用同一组候选 ROI、同一重采样和输出槽，比较仅末层的细格映射和真正较细的原生特征。另报告候选召回及候选内的读数/定位质量，避免候选生成替解码端承担多尺度收益。

<a id="paper-2"></a>

### 2 · ViTDet

1. **身份与实读范围。** Li 等，《Exploring Plain Vision Transformer Backbones for Object Detection》，ECCV 2022 正式发表，会议印刷 pp.280–296。本轮核对 arXiv:2203.16527v2 PDF pp.4–14 的 §§3–4、图 2–3 和表 1–7，及并入作者稿的附 A.1–A.2 pp.15–18。另查 ECVA 独立会议补充 p.1–5，正文所引表 8–11 在该文件称 A.1–A.4。 [作者稿 v2](https://arxiv.org/pdf/2203.16527v2#page=4) · [ECCV 正式补充](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136690276-supp.pdf)
2. **方法。** `primary-paper`。MAE 预训练的非分层 ViT 在 1024² 检测输入下使用 16² patch，各视觉块维持 64²。末图经二次／一次步幅 2 的 $2\times2$ 反卷积、恒等、步幅 2 的 $2\times2$ max pool，生成 256²/128²/64²/32² 的预测网格。每级 $1\times1$ 卷积和 LN 对齐到 256 通道，再 $3\times3$ 卷积及 LN。跨阶段 FPN 对相同格距的四段输出先重采样，再接传统连接。三类检测器对不同骨干使用相同实现。 [v2 pp.4–6](https://arxiv.org/pdf/2203.16527v2#page=4) · [补充 p.1 A.2](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136690276-supp.pdf#page=1)
3. **消融。** `primary-paper`。表 1 行顺序为无金字塔／四段 FPN／末图 FPN／末图 simple pyramid。ViT-B box/mask AP 47.8/42.5、50.3/44.9、50.9/45.3、51.2/45.5；ViT-L 为 51.2/45.4、54.4/48.4、54.6/48.5、54.6/48.6。接着只构造 stride 4 图、全靠并行平均池化做其他尺度，无独立尺度参数仍为 L 的 54.5 box AP。表 2 中 L 的不跨窗／4 个全局块／4 个卷积块／移动窗口为 52.9/47.2、54.6/48.6、54.8/48.8、54.0/47.9。卷积 naive／basic／bottleneck 分别 54.3/48.3、54.8/48.8、54.6/48.6。全局块放头 4、尾 4、均匀 4 得 52.9/47.1、54.3/48.3、54.6/48.6；放 2、4、24 个得 54.4/48.5、54.6/48.6、55.1/48.9。 [v2 pp.8–9 表 1–2](https://arxiv.org/pdf/2203.16527v2#page=8)
4. **附录和代价。** `primary-paper`。补充 A.1 表 A.1，B 纯窗口为 48.9/43.9；4 个全局、卷积、移窗为 51.2/45.5、51.0/45.3、50.1/44.8；全局位置头／末／均布 49.1/44.1、50.9/45.4、51.2/45.5；2／4／12 块 50.7/45.2、51.2/45.5、50.4/45.1。正文表 3 的 L 基线为 331M、14.6G、A100 88ms，4 卷积 bottleneck 为 1.04×/1.05×/1.04×，4 全局 1.00×/1.39×/1.16×，24 全局 1.00×/3.34×/1.86×；其 49G 是作者按相同实现估算值，实际采用特殊优化。补充 A.2 记 AdamW、批 64/64 卡、[0.1, 2.0] jitter，ViT-H 预训练后的卷积核从 patch14 插值至 16；层级 MAE 实现保留掩码 token，有额外训练开销。A.1–A.2 和正文 §4 未给微纹路恢复或纯 OCR 失败分层。 [v2 p.9 表 3](https://arxiv.org/pdf/2203.16527v2#page=9) · [ECCV 补充 pp.1–5](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136690276-supp.pdf#page=1)
5. **方法价值。** `workspace-inference`。等采样格的不同深度输入在这一套 COCO Mask R-CNN 里没有超过末层 simple pyramid，稳定的信息来源是检测尺度的显式组织。学习上采样可重新呈现原特征里的局部信息，原有 patch 采样本身依旧限定可访问的证据。
6. **本方向。** 将末层 resize/simple pyramid 作为导师对照，在相同输入与槽预算下比较末层多格映射与早层同格信息；由于本论文成效来自具体尺度分配，读表与微缺陷应另外控制下游 ROI/坐标的访问方式。

<a id="paper-3a"></a>

### 3a · The Laplacian Pyramid as a Compact Image Code

1. **身份与实读范围。** Burt 与 Adelson，IEEE Transactions on Communications 31(4), 1983，印刷 pp.532–540。核对本地同一原刊 PDF pp.1–9，重点 §II（pp.2–5，印 533–536）式 (1)–(4) 图 1–5，§III（pp.6–9，印 537–540）图 6–10。论文从结论接参考文献，未设附录；DOI 出版记录与作者年代对应。 [原刊影印](https://cs.nyu.edu/~fergus/teaching/comp_photo/readings/BurtAdelson1983-LaplacianPyramid.pdf#page=2) · [IEEE DOI](https://doi.org/10.1109/TCOM.1983.1095851)
2. **方法。** `primary-paper`。可分离 $5\times5$ 核 $w(m,n)=\hat w(m)\hat w(n)$ 对称且归一化，等贡献约束使 $\hat w=[1/4-a/2,1/4,a,1/4,1/4-a/2]$。REDUCE 先滤波后逐轴 2 倍抽样，EXPAND 用同一核对插零格插值并乘 4。保留 $L_j=g_j-\mathrm{EXPAND}(g_{j+1})$ 与最粗 $g_J$，EXPAND 作用在其实际选定的粗格并逐层加回。端点网格的具体例子是 $257^2\to129^2\to65^2\to33^2\to17^2\to9^2$。该核固定，图像编码的量化可按层配。 [原刊 pp.2–5，图 1–5](https://cs.nyu.edu/~fergus/teaching/comp_photo/readings/BurtAdelson1983-LaplacianPyramid.pdf#page=2)
3. **消融。** `primary-paper`。图 3 扫 $a=0.3,0.4,0.5,0.6$，等效核依次较高斯展宽、近高斯、三角、三峰。图 7 比较相同 Lady 图最低层预测差值的熵和方差，最优靠近 0.6。图 8 的 Lady 与 Walter 量化编码分别 1.58、0.73 bit/像素，图注报均方误差 0.88%、0.43%，因为图像不同，不能拿这两点计算残差效应。图 9 的渐进传输将最高层先发，再逐层补细节，完整量化与有限层预览是两种不同码率口径。 [原刊 pp.3、6–8，图 3、7–9](https://cs.nyu.edu/~fergus/teaching/comp_photo/readings/BurtAdelson1983-LaplacianPyramid.pdf#page=7)
4. **补充证据和代价。** `primary-paper`。§III 以低层较粗的标量量化与变长码降低码率，图 10 画出量化前后及逐层重建。图 6 显示原值、预测残差与量化残差的分布变化。原刊 pp.1–9 未给匹配下游精度的局部残差消融或现代 padding 变体。 `workspace-inference`。每边整除的 $J$ 级完整残差账为 $N\sum_{j=0}^{J}4^{-j}$，深链趋 $4N/3$。实际端点保留需按原网格重新计数，单位为每通道标量。
5. **方法价值。** `workspace-inference`。差值恒等式保证无损系数下的可重建性，熵和码率优势还依赖核选择、量化和编码。低层高频受较粗量化是基于人眼观看的设计，工业针刻度或纹理微缺陷的效用需要直接测。
6. **本方向。** 把同层 $X-U(DX)$ 作固定空间残差对照，在相同有效槽、局部位置和训练暴露下与 DCT 分支比较。做保全残差、选同样数量位置残差和零残差三个检查，分别核对重建误差、定位与读数。

<a id="paper-3b"></a>

### 3b · Framing Pyramids

1. **身份与实读范围。** Do 与 Vetterli，《Framing Pyramids》，IEEE Transactions on Signal Processing 51(9), 2003，印 2329–2342。读作者托管原刊的 §§II–VI，PDF pp.2–12、印 2330–2340，着重图 1、3–6、8–11，表 I–III；附录 A–C 的定理 1/3/5 证明在 PDF p.13，印 2341。 [原刊影印](https://minhdo.ece.illinois.edu/publications/pyramid.pdf#page=1) · [出版记录](https://doi.org/10.1109/TSP.2003.815389)
2. **方法。** `primary-paper`。记 $H$ 为低通分析后经抽样矩阵取样，$G$ 为扩格后合成滤波，$c=Hx$、$d=(I-GH)x$，经典 REC-1 计算 $Gc+d$。原文定理 3 的结构化 REC-2 是 $Gc+(I-GH)d$。在抽样格上的双正交 $HG=I$ 使 $GH$ 幂等，通常为斜投影，REC-2 此时给出左逆。REC-2 成为伪逆的条件为 $GH$ 自伴且幂等。正交滤波的 $H=G^*$、$G^*G=I$ 是得到界为 1 的紧框架的一套构造。一般 $G,H$ 下 REC-1 的恒等重建仍成立。 [原刊 pp.2–7，式 (1)–(10)、定理 1/3、式 (29)–(30)](https://minhdo.ece.illinois.edu/publications/pyramid.pdf#page=6)
3. **消融。** `primary-paper`。§IV 图 6 固定相同的 512² Barbara 图、2 级与 9/7 双正交滤波，换 REC-1/2 和开闭环量化。等量化步长下，开环 REC-2 有增益，闭环两者表现相同。表 III 在 512² 图上固定 6 级、保留 $M$ 个最大系数，取 $M=2^{12},2^{14},2^{16}$，各档的 REC-1→REC-2 重建 SNR（dB）依次为 Barbara 9.68→9.87、12.56→13.18、20.94→21.75，Goldhill 12.30→12.60、15.79→16.23、21.55→22.19，Peppers 15.06→15.62、20.81→21.33、26.77→27.32。九组增量介于 0.19 和 0.81 dB，作者概括为约 0.5 dB。§VI 图 10 六级 LP 的系数加 $[0,0.1]$ 的 iid 均匀噪声后，REC-1/2 为 6.28/17.42 dB，两组比较的是同一系数污染设定。 [原刊 pp.8–11，图 6/10 与表 III](https://minhdo.ece.illinois.edu/publications/pyramid.pdf#page=9)
4. **附录和代价。** `primary-paper`。表 I 给 9/7，表 II 给原始 LP 核及其对偶。§V 定理 4 用合成多相矩阵枚举精确重建。§VI 图 8–9 显示经典合成的差值响应可为低通或全通，REC-2 合成带更贴近各分析带。附录 B 从 Fig. 3 的左逆及伪逆条件证明定理 3，附录 A/C 证明紧框架与多级 framelet。完整 LP 储存约 $4N/3$ 标量，两级与六级示例的系数数目应按有限几何级数计。论文未测工业精度或 GPU 开销。 [原刊 pp.7、10–13](https://minhdo.ece.illinois.edu/publications/pyramid.pdf#page=13)
5. **方法价值。** `workspace-inference`。同样分析表示在系数扰动后可因合成器不同而有不同保真。对普通 avg/bilinear 残差，可以由定义证明可加回；正交解释还需检查 $HG$、自伴性和重建误差。
6. **本方向。** 同槽实验保存边界约定、$D,U$ 及系数选择方式。若稀疏残差的增益只在用某一合成器后出现，应归给分析与合成的组合，另测 Qwen 直接访问坐标化残差时的任务效用。

<a id="paper-4"></a>

### 4 · Mallat Multiresolution Wavelet

1. **身份与实读范围。** Mallat，《A Theory for Multiresolution Signal Decomposition: The Wavelet Representation》，IEEE TPAMI 11(7), 1989，印 674–693。读原刊 §§II–V PDF pp.3–16（印 676–689）、附录 A–E PDF pp.16–19（印 689–692）。重点为 §§III.B–C、IV.A、V.A 和图 10–18。 [原刊影印](https://www.di.ens.fr/~mallat/papiers/MallatTheory89.pdf#page=8) · [IEEE DOI](https://doi.org/10.1109/34.192463)
2. **方法。** `primary-paper`。嵌套空间的细层等于粗近似与其正交细节空间直和。式 (28)–(29) 用共轭镜像低通 $H$ 与高通 $G$，$g(n)=(-1)^{1-n}h(1-n)$。正交条件给 $|H(\omega)|^2+|H(\omega+\pi)|^2=1$，配对高通使分析多相矩阵酉，合成取分析伴随。一次 2D 分解在 $(H/2)\times(W/2)$ 格上给 LL、LH、HL、HH，下一层只分解 LL。原文定理 4 用 $\phi,\psi$ 的可分离乘积给三方向局部细节，图 11 方块的横边、竖边与角点响应验证了各带方向。 [原刊 pp.8–12，印 681–685](https://www.di.ens.fr/~mallat/papiers/MallatTheory89.pdf#page=8)
3. **消融。** `primary-paper`。§IV 图 12–14 跟踪滤波取样、插零合成和三层自然图片重建。原文给每子带 $2^{2j}N$ 个值，总数 $N$，对照冗余 LP 在二维约 $4N/3$。图 16 用指数型分布拟合一个细节直方图，图注参数 1.39、1.14。§V.A 援引先前编码工作，述结合量化或预测编码可在低于 1.5 bits/pixel 时保有少量可见失真。图 17 的纹理例也展示三方向特征的辨别边界，细节能量对部分纹理区分有限。 [原刊 pp.12–15，印 685–688](https://www.di.ens.fr/~mallat/papiers/MallatTheory89.pdf#page=12)
4. **附录和代价。** `primary-paper`。§III.B p.8 说明有限序列可关于首末样本作对称处理；附录 A 样条例的缩放函数与小波可指数衰减，并给滤波响应，附录 D 证明高通关系和正交，附录 E 证明二维基的构造。一般正交/完备重建使用匹配的有限边界规则、抽样相位和分析合成滤波器。 `workspace-inference`。临界采样小波对于一格平移会改变抽样相位；论文并无平移成对测试，也未按工业类别扫 LH/HL/HH 或记录加速器时间。 [原刊 pp.16–19，印 689–692](https://www.di.ens.fr/~mallat/papiers/MallatTheory89.pdf#page=16)
5. **方法价值。** `workspace-inference`。多方向子带用与原网格相同的系数总数分配频率和位置，因此完整变换本身不产生槽压缩。截断、槽打包和位置编码决定实际保留信息；近 Nyquist 的细节需要跨相位验证。
6. **本方向。** 将固定 Haar/DWT、拉普拉斯同格差值和 DCT 作为同源末层上的候选对照，强制相同的槽数与高频位置访问；加入一像素平移、截断边缘和横竖斜缺陷子集，检验分带与位置选择分别贡献多少。

<a id="paper-5a"></a>

### 5a · PANet

1. **身份与实读范围。** Liu 等，《Path Aggregation Network for Instance Segmentation》，CVPR 2018 正式发表。本轮核对 arXiv:1803.01534v4 PDF pp.3–8 的 §§3–4、图 1–5、表 1–10 及 p.9 附录 A/B。CVF 索引列有正式稿和作者稿，追加的两节附录以作者 v4 为定位。 [作者稿 v4](https://arxiv.org/pdf/1803.01534v4#page=3) · [CVF 会议论文](https://openaccess.thecvf.com/content_cvpr_2018/html/Liu_Path_Aggregation_Network_CVPR_2018_paper.html)
2. **方法。** `primary-paper`。沿 FPN 的 4/8/16/32 步幅取 $P_2$–$P_5$，$N_2=P_2$。各 $N_i$ 经 $3\times3$ stride-2 卷积，在同格加 $P_{i+1}$，再用 $3\times3$ 卷积形成 $N_{i+1}$，通道均为 256，卷积后接 ReLU。AFP 对每个候选在所有层执行 RoIAlign，检测分支先用各层各自的 fc1 适配，再取逐元素 max、经共享 fc2 送入分类回归。FF 增建全连接掩码分支，与像素分支取和。BPA、AFP 和 FF 随检测/分割网络训练。 [v4 pp.3–4，图 1–4](https://arxiv.org/pdf/1803.01534v4#page=3)
3. **消融。** `primary-paper`。表 3 的列依次为 mask／独立框／多任务框 AP，以及对应三种口径的 S/M/L。MRB 行 AP 33.6/33.9/—，S —/17.8/—、M —/37.7/—、L —/45.8/—；RBL 行 33.4/35.0/36.4，S 14.1/18.7/20.0，M 35.7/38.9/39.7，L 50.8/47.0/48.8。加 MST 为 35.3/35.0/38.2，S 17.6/20.8/24.3，M 38.6/39.9/42.3，L 50.6/44.1/48.8；再加 MBN 为 35.7/37.1/38.9，S 18.6/24.2/25.3，M 39.4/42.5/43.6，L 51.7/47.1/49.9。由此单开 BPA 得 36.4/38.0/39.9，S 19.3/23.3/26.2，M 39.7/42.9/44.3，L 52.6/49.4/51.3；单开 AFP 得 36.3/37.9/39.6，S 19.0/25.4/26.4，M 40.1/43.1/44.9，L 52.4/48.6/50.5；两者皆开得 36.9/39.0/40.6，S 19.6/25.7/27.0，M 40.7/44.2/45.7，L 53.2/49.5/52.1。在两者上加 FF 行是 37.6/—/—，仅掩码 S/M/L 20.3/41.3/53.8；再加 HHD 是 37.8/39.2/42.1，S 19.2/25.8/27.0，M 41.5/44.3/47.3，L 54.3/50.6/54.1。表的 AP50/AP75（mask）各行为 55.2/35.3、54.3/35.5、56.7/37.9、57.3/38.0、57.8/39.2、58.0/38.9、58.5/39.7、59.1/40.6、59.4/41.0。 [v4 p.6 表 3](https://arxiv.org/pdf/1803.01534v4#page=6)
4. **附录和代价。** `primary-paper`。表 4 的 mask/独立框 AP，基线、融合置 fc1 前、置两 fc 间用 max、改 sum 为 35.7/37.1、35.7/37.3、36.3/37.9、36.2/38.0。表 5 mask AP 基线 36.9，接 conv2/3/4 分别 37.5/37.6/37.2，融合 prod/sum/max 为 36.9/37.6/37.1。附录 A 的 MVD 用 7 锚尺度、5 宽高比，Cityscapes 用 5×3；附录 B 通过 Caffe/OpenMPI AllReduce 求全局均值与二阶矩。§4.2 图 5 是定性展示，§§3–4 及附 A/B 未逐组件报告 GPU 时延或逐类失败样本。竞赛表 6 的 mask AP 38.2→46.7 还同时使用 DCN、测试技巧、更大骨干及集成。 [v4 pp.7–9，表 4–7 和附 A/B](https://arxiv.org/pdf/1803.01534v4#page=7)
5. **方法价值。** `workspace-inference`。24.2→23.3 仅发生在 AFP 关闭的独立框小目标切片；AFP 开启时同切片 25.4→25.7，掩码与多任务框的 BPA 单开小目标切片也上涨。Jitter、SyncBN 和更强头参与总增益，相同分支内的成对行才支持 BPA 归因。
6. **本方向。** 在相同 ROI 先比较单尺度和各级对齐池化，再交叉开关早层路径，使上行融合与读出方式分别有同协议反事实。在微缺陷报告 mask/框、尺寸和误检的分项；每类涨跌都用一组相同样本检查。

<a id="paper-5b"></a>

### 5b · EfficientDet / BiFPN

1. **身份与实读范围。** Tan、Pang、Le，《EfficientDet: Scalable and Efficient Object Detection》，CVPR 2020 正式发表，本地原页对应 CVF 版。核读 PDF pp.3–8 §§3–6、图 2–6、表 1–6 及 p.10 Appendix §§1.1–1.2（在参考文献后）。作者 arXiv:1911.09070v7 更新了若干系统配置和最高 AP；下列读数采用 CVF 版。 [CVF 正式 PDF](https://openaccess.thecvf.com/content_CVPR_2020/papers/Tan_EfficientDet_Scalable_and_Efficient_Object_Detection_CVPR_2020_paper.pdf#page=3) · [作者稿 v7](https://arxiv.org/pdf/1911.09070v7)
2. **方法。** `primary-paper`。使用 $P_3$–$P_7$，输入格约为 $(H/s)\times(W/s)$、$s=8,16,32,64,128$。BiFPN 去掉仅一个输入的节点、补同格输入到输出的跳连，重复 top-down 与 bottom-up。节点将重采样后的 $I_i$ 以 $\sum_i w_i I_i/(\epsilon+\sum_i w_i)$ 加和，$w_i$ 经 ReLU 非负、$\epsilon=10^{-4}$，再做可分离卷积，另有 BN 与激活。权重是训练得到的每输入标量，推理时随模型固定。D3 正式配置 896²，6 个 BiFPN 模块、160 通道；输入分辨率、骨干和预测头都有独立缩放规则。 [CVF pp.3–5，图 2–3、表 1](https://openaccess.thecvf.com/content_CVPR_2020/papers/Tan_EfficientDet_Scalable_and_Efficient_Object_Detection_CVPR_2020_paper.pdf#page=3)
3. **消融。** `primary-paper`。表 5 固定 D3 骨干与预测头，每行给 AP/相对参数/相对 FLOPs，重复 top-down FPN 42.29/1.00/1.00、FPN+PANet 44.08/1.00/1.00、NAS-FPN 43.16/.71/.72、全连接 FPN 43.06/1.24/1.21、无权 BiFPN 43.94/.88/.67、有权 BiFPN 44.39/.88/.68。带权对无权是 +0.45 AP；与单向基线比的 +1.65 AP 同时更换拓扑、跳连与节点安排。用 FPN+PANet 引入底向上通路达 +1.79 AP，仍是架构组合。表 4 的 RetinaNet→EfficientNet-B3+FPN→B3+BiFPN 分别 37.0→40.3→44.4 AP，参数 34→21→12 M、FLOPs 97→75→24 B。表 6 三个模型 softmax→快速归一化 AP 为 33.96→33.85、43.78→43.77、48.79→48.74，GPU 速度倍率 1.28/1.26/1.31。 [CVF pp.7–8，表 4–6](https://openaccess.thecvf.com/content_CVPR_2020/papers/Tan_EfficientDet_Scalable_and_Efficient_Object_Detection_CVPR_2020_paper.pdf#page=8)
4. **附录和代价。** `primary-paper`。附录图 7 更长训练在 300 epoch 前有效。图 8 依次为无 jitter、小 [0.8,1.2]、中 [0.5,1.5]、大 [0.1,2.0]，D1 的 30 epoch 是 32.2/34.7/35.3/34.6 AP，300 epoch 是 36.8/38.1/39.1/40.2 AP。附录图 9 固定 640² 而扩大网络，D6 为 47.9 AP、V100 34 ms；作者报告缩放输入通常更准，固定尺寸可减 activation 与峰值显存。§6 和附录未提供独立移除某原生层、同时匹配总 FLOPs 与通道的结果。 [CVF p.10，附录图 7–9](https://openaccess.thecvf.com/content_CVPR_2020/papers/Tan_EfficientDet_Scalable_and_Efficient_Object_Detection_CVPR_2020_paper.pdf#page=10)
5. **方法价值。** `workspace-inference`。较强的结果支持在给定骨干上重新分配跨尺度计算，静态加权有一个独立但较小的增量。输入高分、拓扑和系数权重三项不应相加成“频域收益”。
6. **本方向。** 同槽对照给所有臂相同的下游读出、跨尺度操作次数和聚合维度。先测固定等权与训练后静态权重，单独保留 ROI 路由的增量，避免把跨尺度分配与动态找细节混计。

<a id="paper-6"></a>

### 6 · HRNet

1. **身份与实读范围。** Wang 等，《Deep High-Resolution Representation Learning for Visual Recognition》，IEEE TPAMI 43(10), 2021，印 pp.3349–3364；核对 arXiv:1908.07919v2 PDF pp.3–12 §§3–8（图 2–5、9–10、表 7–13），附随的 Supplementary Material PDF pp.17–23（表 14–25）。使用作者稿的 PDF 叶号，印刷页范围属于正式刊载版。 [作者稿 v2](https://arxiv.org/pdf/1908.07919v2#page=3) · [正式刊载](https://doi.org/10.1109/TPAMI.2020.2983686)
2. **方法。** `primary-paper`。stem 两个 stride-2 的 $3\times3$ 卷积先到 $H/4\times W/4$，四段逐次新增 stride 8/16/32 的平行分支，最高分支从首段留到最后。阶段模块重复 1/1/4/3 次。各融合输出 $Y_r=\sum_s f_{s\to r}(X_s)$ ，细到粗用 stride-2 卷积链，粗到细用双线性上采样和 $1\times1$ 卷积对齐。V1 读最高分支，V2 将四路上采样到 stride 4 拼接后用 $1\times1$ 混合，V2p 从 V2 的融合图下采样形成检测尺度。V1 的读出依然已接过前面多次交换。 [v2 pp.3–4 图 2–4、p.17 表 14](https://arxiv.org/pdf/1908.07919v2#page=3)
3. **消融。** `primary-paper`。表 12 从随机初始化训练，最终只融合一次／三次跨阶段／八次含阶段内融合的 COCO pose AP / Cityscapes mIoU 为 70.8/74.8、71.9/75.4、73.4/76.4。把下采样卷积替成双线性、把加和替成乘法均导致下降；相同容量级仅保留高分支也明显变差。原文另一变体将重复融合限制在高分支，结果 pose 72.5 对 73.4、segmentation 75.7 对 76.4。图 9 的有预训练与无预训练对照都随原生网格变粗而降低关键点分数，最粗图 AP 低于 10。图 10 的 V1h 用 $1\times1$ 补齐通道宽度仅稍胜 V1；V2/V2p 分割和检测提升较显著，但 pose W32 无预训练 V2/V1 仅 73.6/73.4。 [v2 pp.10–12，图 9–10、表 12](https://arxiv.org/pdf/1908.07919v2#page=10)
4. **附录和代价。** `primary-paper`。主表 13 的 Faster R-CNN，R101／HRNetV2p-W32／W48 的 COCO AP 39.8/40.9/41.8，训练 5.4/8.5/11.3 GB（4×V100、总批 8），单 V100 推理 0.087/0.101/0.116 秒每图，推理显存 0.62/0.51/0.79 GB。Supplementary 表 19 加入相同平台的 W18 和更多批量，R101/W32/W48 GFLOPs 239.37/245.33/399.12；表 16 另扫分类读出，约 21M 参数组 C-i/C-ii/C 的 Top-1 错误率为 26.0/24.1/23.1%，对应 5.55/5.04/3.99 G。附录的面部点位表 20–24、检测表 25 给额外数据，未给在同一骨干逐步只删除最早视觉块而保持算力的工业误例。 [v2 p.12 表 13、pp.17–23 补充](https://arxiv.org/pdf/1908.07919v2#page=17)
5. **方法价值。** `workspace-inference`。表 12 给定了分支设计后，支持多次分支交换。真正细格持续到深处与“把末层变大”有不同证据来源；跨骨干 AP 与资源差包含架构和训练，不能全归于高分支。
6. **本方向。** 如果小 Qwen 的所选视觉层空间格一致，HRNet 式原生高分支需由输入分辨率或架构单独实现。2×2 中首先固定图像分辨率和输出槽，再区分细分支上的早段、细分支上的深段及仅末层上采样。

<a id="paper-7"></a>

### 7 · OctConv

1. **身份与实读范围。** Chen 等，《Drop an Octave: Reducing Spatial Redundancy in Convolutional Neural Networks with Octave Convolution》，ICCV 2019 正式，印 3435–3444。核对 CVF main PDF pp.3–8 §§3–4、表 1–6、图 2–4，以及独立补充 pp.1–2 Appendices A–C、表 7–9；另核 arXiv:1904.05049v2 pp.6–7、12–13。表号与若干数值随版本变化，下文明确分版。 [正式正文](https://openaccess.thecvf.com/content_ICCV_2019/papers/Chen_Drop_an_Octave_Reducing_Spatial_Redundancy_in_Convolutional_Neural_Networks_ICCV_2019_paper.pdf#page=3) · [正式补充](https://openaccess.thecvf.com/content_ICCV_2019/supplemental/Chen_Drop_an_Octave_ICCV_2019_supplemental.pdf#page=1)
2. **方法。** `primary-paper`。将同一卷积层通道分给 fine $H\times W\times(1-\alpha)C$ 与 coarse $(H/2)\times(W/2)\times\alpha C$。细输出为同格卷积加粗格卷积后最近邻放大；粗输出为同格卷积加细图平均池化后卷积。跨格先池化是避免直接 stride 卷积造成的半格不对齐；同尺寸核在粗格覆盖更广。前/末 OctConv 允许 $\alpha_{in}$ 或 $\alpha_{out}$ 为零。分类网络端到端学习；激活图的 Fourier 分析是事后诊断，高分组可同时含低/高频。 [ICCV 正式 pp.3–7，式 (4)、图 2、4](https://openaccess.thecvf.com/content_ICCV_2019/papers/Chen_Drop_an_Octave_Reducing_Spatial_Redundancy_in_Convolutional_Neural_Networks_ICCV_2019_paper.pdf#page=4)
3. **消融。** `primary-paper`。ResNet50 的纯空间细格基线对应 $\alpha=0$。下表对齐正式主表 2、正式补充表 9 和作者稿 v2 的表 2/9。CPU 口径为 TVM 0.5、Intel Skylake 2.0 GHz 单线程，vanilla 用 MKLDNN 0.18.1 另测 119 ms。

   | 粗格通道占比 $\alpha$ | ICCV Top-1（%） | 作者稿 v2 Top-1（%） | GFLOPs | TVM CPU（ms） |
   | ---: | ---: | ---: | ---: | ---: |
   | 0 | 77.0 | 77.0 | 4.105 | 115 |
   | 0.125 | 78.2 | 78.2 | 3.587 | 116 |
   | 0.25 | 78.0 | 78.0 | 3.123 | 99 |
   | 0.50 | 77.4 | 77.3 | 2.383 | 74 |
   | 0.75 | 76.7 | 76.6 | 1.891 | 61 |

   正式补充表 8 固定 $\alpha=.5$，平均池化下不连／仅低到高／仅高到低为 76.0/76.4/76.4，双向下采样采用 stride conv、max pool、avg pool 时为 76.3/77.0/77.4。作者稿表 3 的双向 avg 为 77.3，其分支表无 max pool 行。正式主表 3 的 0.75× MobileNet v1 原版/Oct 以 325/213 MFLOPs 达 70.3/70.5% 和 13.4/11.9 ms；1.0× MobileNet v2 为 300/256 MFLOPs、72.0/72.0% 和 24.5/17.1 ms。两版所核 CPU 表及补充均未报同组 GPU latency。 [ICCV 主表 2–3](https://openaccess.thecvf.com/content_ICCV_2019/papers/Chen_Drop_an_Octave_Reducing_Spatial_Redundancy_in_Convolutional_Neural_Networks_ICCV_2019_paper.pdf#page=6) · [正式补充 p.2 表 7–9](https://openaccess.thecvf.com/content_ICCV_2019/supplemental/Chen_Drop_an_Octave_ICCV_2019_supplemental.pdf#page=2) · [作者稿 v2 p.7](https://arxiv.org/pdf/1904.05049v2#page=7)
4. **附录和代价。** `primary-paper`。补充 A 定位格相位；B 推出激活存储比 $1-3\alpha/4$ 和单卷积 FLOPs 比 $1-(3/4)\alpha(2-\alpha)$，忽略池化算术，最近邻复制在公式中记作零算术。补充 C 表 7 固定训练 crop 256²，测试边 256→740 的八档，OctResNet50 .5 对 vanilla 的百分点增量为 .7/.7/.9/.9/.8/1.0/1.1/1.2；两组并无相同计算量。表 9 的其他骨干也出现最佳比例随模型变化、DenseNet 等有未评档。§4 和附 A–C 未给微缺陷的频谱与召回。 [ICCV 补充 pp.1–2](https://openaccess.thecvf.com/content_ICCV_2019/supplemental/Chen_Drop_an_Octave_ICCV_2019_supplemental.pdf#page=1)
5. **方法价值。** `workspace-inference`。证据支持训练中分配通道采样率及交换信息的效率价值；分组参数无正交或无混叠滤波约束，分析不提供 LP/DWT 式可逆频带。报告 CPU 实测和理论 FLOPs 两轴更准确。
6. **本方向。** 可据此设共享骨干、分拨细粗格通道的空间对照，并保留细格可携带低频这一路径。频域臂给同样的激活存储和槽预算，读表高频照明、轮廓及刻度分别计。

<a id="paper-8a"></a>

### 8a · BlurPool

1. **身份与实读范围。** Zhang，《Making Convolutional Networks Shift-Invariant Again》，ICML 2019，PMLR 97 印 pp.7324–7334。本轮使用作者 arXiv:1904.11486v2 camera-ready，读 PDF pp.3–8 §§3–5、图 3–7、表 1–3，以及 v2 PDF pp.11–17 补充 A（CIFAR，含 A.1/A.2）、B（ImageNet）、C（图像生成），表 4–8。PMLR 索引仅列主 PDF 和项目代码，技术补充以有明确页号的 arXiv v2 为据。 [PMLR 论文页](https://proceedings.mlr.press/v97/zhang19a.html) · [作者稿 v2](https://arxiv.org/pdf/1904.11486v2#page=3)
2. **方法。** `primary-paper`。把 MaxPool stride-2 拆成 dense max stride-1 后 $S_2(B*z)$，$B$ 为归一化可分离模糊核。ConvBlurPool 同样先算 stride-1 卷积，再低通抽样，且原 AvgPool 可直接以 BlurPool 替代。目标几何格依然约 $H/2\times W/2$。Rect-2、Tri-3 和 Bin-5 的一维系数依次为 [1,1]、[1,2,1] 和 [1,4,6,4,1]（随后归一化）；固定核在各架构重训，测量各层移位等变与输出一致性。 [v2 pp.3–5，§§3–4](https://arxiv.org/pdf/1904.11486v2#page=3)
3. **消融。** `primary-paper`。表 2 ResNet50，基线/Rect-2/Tri-3/Bin-5 的 C/P 归一化误差和翻转率为 76.4/58.0、75.2/56.3、73.7/51.9、73.4/51.2；原始平均误差/翻转率为 60.6/7.92、59.5/7.71、58.4/7.05、58.1/6.90。附表 5 CIFAR10 VGG 依 baseline/Rect-2/Tri-3/Bin-4/5/6/7，增强后随机移位准确率 93.8/93.7/93.6/93.2/93.2/93.4/93.2，一致性 96.6/97.6/98.0/98.1/98.4/98.6/98.8；无增强的一致性 88.1/90.5/93.9/93.2/96.3/96.9/98.1。默认较强滤波改善一致性，分类准确率存在相反变化。图 5 逐层观察 stride 处的周期性跳变，滤波使其缓和。 [v2 pp.6–7，图 5、表 2](https://arxiv.org/pdf/1904.11486v2#page=6) · [补充表 5 p.12](https://arxiv.org/pdf/1904.11486v2#page=12)
4. **附录和代价。** `primary-paper`。A 图 8–12 扫滤波宽度和位移攻击。A.2 将 Bin-7 的 blur 换到 max 之前，准确率/一致性由 93.2/98.8 变 92.6/98.6。Mixed、MaxBlur 的准确率 93.7/93.7，一致性 97.2/97.6，Mixed 再接 BlurPool 得 97.8。放开对称核可学习后，Tri/bin 的一致性从 98.0/98.4 到 97.5/97.3。补充 B 表 6 的 ResNet50 干净图 Top-1/一致性，基线 76.16/89.20、Bin-5 77.04/91.31。表 8 的 Bin-5 对亮度扰动翻转率改善量为 −4.10%，该扰动下表现退化。补充 C 图像生成中较强模糊可降低图像保真。§4 和附录未给同一 ViT patch stem、工业微缺陷或等吞吐 GPU 的对照。 [v2 pp.11–17，补充 A–C](https://arxiv.org/pdf/1904.11486v2#page=15)
5. **方法价值。** `workspace-inference`。证据支持下采样之前保留正确采样相位、在降采样前抑制折叠；一旦两个信号映为相同的采样结果，事后滤波不能区分它们。改采样前低通也可能删掉真实缺陷，置于冻结 ViT 之前的收益未由 CNN 试验确定。
6. **本方向。** 在每个固定压缩臂上保持 ROI 与槽相同，加入平移配对及采样前/采样后对照。把单图准确和跨相位读数一致性分别报告，并用针尖或窄裂缝切片监测预滤波是否直接损失召回。

<a id="paper-8b"></a>

### 8b · MViTv2

1. **身份与实读范围。** Li 等，《MViTv2: Improved Multiscale Vision Transformers for Classification and Detection》，CVPR 2022 正式，印 pp.4804–4814。核 arXiv:2112.01526v2 PDF pp.2–8 §§3–6、表 1、4–9，以及 pp.9–13 附 A/B 的相关页。另核 CVF 独立补充的 A.1–A.5、B.1–B.4（附 PDF pp.1–5 的检测、位置、池化和训练）。B.5–B.6 和 C 仅核标题及范围。 [作者稿 v2](https://arxiv.org/pdf/2112.01526v2#page=2) · [CVF 正式补充](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Li_MViTv2_Improved_Multiscale_CVPR_2022_supplemental.pdf#page=1)
2. **方法。** `primary-paper`。Small 四段 1/2/11/2 块，224² 输入的 Q 格为 56²/28²/14²/7²（stride 4/8/16/32）；K/V 可独立额外池化缩减注意力矩阵。池化残差向注意力输出加回已池化 Q，分解式相对位置按空间维求和，对 video 加时间项。检测框架默认从四段构造 FPN；单尺度版让预测头直接读最后 Transformer 块。不同任务可采不同预训练与微调，小模型对照用相同的 COCO 训练设置。 [v2 pp.2–6，式 (1)–(5)、表 1](https://arxiv.org/pdf/2112.01526v2#page=3)
3. **消融。** `primary-paper`。表 9 按 box AP/mask AP/GFLOPs，ViT-B 无／有多尺度融合为 45.1/40.6/725、46.6/42.3/879，MViTv2-S 无／有标准 FPN 为 47.0/41.4/276、49.9/45.1/326。原生层次骨干的增量为 +2.9/+3.7，代价 +50 G。ViT 是同采样尺度图先 up/downsample 再接 FPN。表 6 无位置/绝对/联合相对/分解相对/绝对加分解的 box AP 为 49.2/49.3/49.9/49.9/49.8，联合/分解位置的显存分别 15.3/5.2G。表 7 按无池化残差、旧 Q 池化位置加残差、所有 block 可 Q 池化且加残差、所有 block 可 Q 池化但无残差，box AP 为 48.5/49.3/49.9/48.5。表 4 的 S pool stride 4、stride 8、pool+Swin、pool+Hwin 测得 50.8/50.0/48.9/49.9 box AP，训练峰值显存 19.5/7.8/4.9/5.2G。 [v2 pp.6–7，表 4、6–9](https://arxiv.org/pdf/2112.01526v2#page=7)
4. **附录和代价。** `primary-paper`。CVF A.4 表 A.4 相对位置只加在 Q、只加 K、Q+K 的 COCO box AP 为 49.9/49.7/50.0。三种涉及 V 加法的组在 COCO OOM，ImageNet 显存升到 30.8–30.9G，对 Q 的 6.2G。B.2–B.4 分列 300 epoch ImageNet、COCO 训练设置、Kinetics 的多 clip/crop 成本。A.1 的更大 Cascade Mask R-CNN 是系统级结果。表 9 和补充 A.1/A.4 未报告 MViTv2 末层自建 simple pyramid 与原生四段 FPN 在同 FLOPs 下的头对头，也未报告微缺陷误差。 [CVF 补充 §§A.1–A.5、B.1–B.4](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Li_MViTv2_Improved_Multiscale_CVPR_2022_supplemental.pdf#page=1)
5. **方法价值。** `workspace-inference`。有真实多采样网格的层次骨干在使用多尺度头时可以获得更大的增量，支持对 ViTDet 的适用边界作限定。跨骨干差同时含感受野、层数、注意力计算和额外 FLOPs，表 9 暂不能单独给“较早层优于末层”的效应量。
6. **本方向。** 匹配输出网格与读出后，再比较末层派生尺度对同骨干真实较细层。只有骨干暴露真正细格时才记作原生多尺度；小 Qwen 的早中末同格 cue 应单列层深因素。

## B · 多尺度 MLLM、跨层注入与频域压缩

<a id="paper-9"></a>

### 9 · TokenPacker

1. **身份与实读范围**　Li 等，*TokenPacker: Efficient Visual Projector for Multimodal LLM*，IJCV 2025。数字锁定作者稿 `2407.02392v2`，核正文 §§3–4、PDF pp.4–9，附录 A.1–A.3、pp.14–15；B–C 为影响及资产声明。 [IJCV](https://doi.org/10.1007/s11263-025-02491-7) · [v2 正文](https://arxiv.org/pdf/2407.02392v2#page=4) · [附 A](https://arxiv.org/pdf/2407.02392v2#page=14)
2. **机制（`primary-paper`）**　CLIP-L/14@336 的各取样层共享 `24×24`、stride 14 的原格。对第 23 层做双线性下采样，得到每个局部格的初始查询；在对应 `s×s` 原格区域内读取第 12/16/22/23 层特征，MLP 对齐后再用局部跨注意力注入，即 `Attn(q_i,K_{R_i},V_{R_i})`。`s=2/3/4` 时送入语言主路 144/64/36 槽。高分辨率版先按长宽比动态切片并另编码总览图，槽数随切片数变化。表 1 基线和自家低分辨率模型均列 558K 预训练、665K 指令数据，两阶段分别做投影对齐、指令适配。
3. **消融（`primary-paper`）**　表 5 p.9 固定 144 槽，VQAv2/GQA/TextVQA，粗格+MLP（表 5 仅称 2× 下采样，表 3 同分基线标为平均池） `76.4/60.3/55.3` → 同格局部注入 `77.5/61.6/56.5` → 再加多层 `77.9/61.9/57.2`；把内容查询换成可学查询 `76.1/59.8/55.2`。图像切分后 `79.9/63.2/64.0`，去空间分隔符 `76.6/61.1/58.3`，分槽范围已变。表 3 p.8，144 槽六项均分/TPS，均池化 `60.9/27.7`、Resampler `60.4/24.8`、C-Abstractor `60.0/24.1`、Pixel-Shuffle `60.8/25.2`、LDP-v2 `61.2/25.1`、本文 `62.8/24.9`；64 槽同顺序为 `59.1/29.2、60.1/26.6、59.3/26.5、59.7/27.7、60.6/27.1、61.9/27.1`，576 槽 MLP `62.0/4.9`。TPS 是一张 A100 的 LLM 推理吞吐。表 1/3 的本文 144 槽 GQA 分别印 `61.9/61.8`，保留各表口径。表 4 固定切片、适形切片、本文动态切片的 TextVQA/OCRBench 为 `62.4/327、63.4/332、64.0/336`。
4. **附录（`primary-paper`）**　p.14 表 A1 完整层组合如下。表 A2，7B 从 576/144/64/36 槽的六项均分为 `62.0/62.8/61.9/60.6`，8×A100 的预训+指令时长分别 `3.5+10/1+7.5/0.7+6.5/0.5+6 h`。附 A.3 为定性例；所读附录没有把跨层读写单独计时。

   | 表 A1 层型 | K/V 层 | VQAv2 | GQA | TextVQA |
   | --- | --- | ---: | ---: | ---: |
   | 单层 | 23 | 77.5 | 61.6 | 56.5 |
   | 单层 | 22 | 76.3 | 61.3 | 56.7 |
   | 单层 | 20 | 75.8 | 60.8 | 55.7 |
   | 单层 | 16 | 76.1 | 61.2 | 55.5 |
   | 多层 | 22/23 | 77.5 | 61.4 | 57.1 |
   | 多层 | 20/21/22/23 | 77.6 | 61.8 | 56.9 |
   | 多层 | 12/16/22/23 | 77.9 | 61.9 | 57.2 |
   | 多层 | 8/12/22/23 | 76.8 | 61.7 | 56.3 |
5. **方法判断（`workspace-inference`）**　同 144 槽下，已经取回末层局部细节后，多层增量仅为 TextVQA 0.7 分；第 8 层组合还比单 23 层低 0.2。整体项目分数同时受同格局部查询、训练和分隔符设计影响。
6. **本方向（`workspace-inference`）**　2×2 有/无较早层时，令各臂共享同一个粗格查询、局部区域、槽数、可学习容量及训练暴露；微裂纹和表针单独统计末层局部注入能解释多少收益。高分辨率切片另作输入因子。

<a id="paper-10"></a>

### 10 · 原始 DeepStack

1. **身份与实读范围**　Meng 等，*DeepStack: Deeply Stacking Visual Tokens is Surprisingly Simple and Effective for LMMs*，NeurIPS 2024，`2406.04334v1`。核原文 §§3.1–4.3、PDF pp.4–11、附录 A/B p.17。 [作者稿](https://arxiv.org/pdf/2406.04334v1#page=4) · [附录](https://arxiv.org/pdf/2406.04334v1#page=17)
2. **机制（`primary-paper`）**　336 总览图经 ViT-L/14 得 24×24；672 高分图拆四张 336 共享编码，合成 48×48 有效格。四个偶/奇横纵偏移从每个 2×2 邻域各取一点，变成四张与总览同地址的 24×24 图。DeepStack-L 在视觉位置向不同早期语言层做残差相加，式 (4)–(6)、算法 1；DeepStack-V 则在视觉塔后段进行层间注入，前 N 个 ViT block 用于提取原始和增加的高分特征，需要解冻视觉塔。两者每图处理 2880 个有效视觉向量，语言上下文仍为 576；串接输入的 2880 槽另计。
3. **消融（`primary-paper`）**　正文 p.8 图 3 用 Phi-3 32 层，把输入视觉向量从输入移往深层之前先将原视觉位置置零，前 8 层以内较稳、再延后迅速变差；保持总览在输入时，测试的间隔设置均改善，四次堆叠最好。p.9 表 4 的开关在 ViT，注入前 0/4/8/12/16/20 层，均分 `41.2/43.4/45.8/48.1/50.9/51.3`，TextVQA `44.4/48.2/51.8/55.5/59.1/60.1`，DocVQA `13.7/17.0/23.1/29.3/36.9/38.4`；无注入冻结/可训是 `49.1/48.5`。表 5 比空间一致性及对齐方式，真图二维邻点优于展平顺序和各裁片独占一层。表 6 p.10，重复原向量均分 `49.1`，无堆叠 `49.1`，高分旁路 `51.1`。表 7 p.11，无堆叠、通道拼接、高分串接、总览+高分串接、DeepStack 的均分为 `49.1/49.4/50.7/51.0/51.1`，但 DocVQA 为 `31.7/35.9/43.5/43.3/38.7`。表 8 DeepStack 冻结/解冻为 `51.1/52.4`。正文表 2 的 7B LLaVA-1.5、V、L 均列 558K+665K，DocVQA `28.1/41.0/39.3`，分别有效图长 `576/2880/2880`，上下文均 576；TextVQA 标 `*` 的行使用 OCR token。
4. **附录（`primary-paper`）**　p.17 表 9 的 748K 自定义指令数据属 HD，须与同 665K 对照分开；表 10 锁定不同训练配置，附 B.1 表 11 给 L 解冻后的不一致收益，7B 文档 `39.1→39.3`、MMMU `35.7→37.1`、MMVet `29.9→29.8`，13B 文档 `41.5→43.1` 而 POPE `87.7→86.6`。正文 p.11 把起层与注入数的系统选择留为后续；未给上述表格下每层搬运延时和每类失败率。
5. **方法判断（`workspace-inference`）**　表 6 排除把同一信息重复注入带来均分收益的解释。表 7 说明注入的独立价值是让语言主序列保持较短，文档识别仍可偏好高分向量完整串接。表 4 甚至给出太早的视觉层融合降低准确率的反例。
6. **本方向（`workspace-inference`）**　把总览/高分输入与注入路由分成两轴；加同格的重复主路 placebo 和同源高分空间选择，避免将额外采样红利归入跨层。小 Qwen 应另外记录每路槽和早层实际可见证据。

<a id="paper-11a"></a>

### 11a · Qwen3-VL Technical Report

1. **身份与实读范围**　Qwen Team，2025 技术报告 `2511.21631v1`。核 §2 Fig. 1、§3.1（PDF pp.3–4）、§5.12 表 11–12 p.24，附 A p.33、B.4 p.36 为相关评测与提示，其他基准和提示未逐项重审。 [架构](https://arxiv.org/pdf/2511.21631v1#page=3) · [开关消融](https://arxiv.org/pdf/2511.21631v1#page=24) · [附 B.4](https://arxiv.org/pdf/2511.21631v1#page=36)
2. **机制（`primary-paper`）**　动态原生尺寸进入 SigLIP2 系视觉塔，2B/4B 使用 Large，默认 SO-400M。主路以 2×2 特征为单位经两层 MLP 合并成一个词位，报告 Fig. 1 与 §2.2 给出三个中间程度，但正文无所选绝对视觉层号表。专用 merger 把同位置、不同深度的特征投影后分别加到最早三层 LLM 的图像隐藏状态。2B-Instruct 发布仓库的 `vision_config` 深度 24、视觉 hook 索引 `[5,11,17]`，空间 `patch_size=16`、`spatial_merge_size=2`。640×640 在塔中为 40×40、合并后为 20×20 个位置，各旁路共享该整数格（配置换算）。 [2B 固定 revision 的 config.json，2026-12-02 核](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/78448d793a7eb2f7a987a1da76d464384aa1becd/config.json)
3. **消融（`primary-paper`）**　表 12 p.24 是内部 15B-A2B，两个方案预训均用 200B token，直接验证，无后训练。全 11 个指标 baseline→DeepStack，AI2D `81.8→83.2`，OCRB `81.0→83.6`，TVQA `80.6→80.5`，InfoVQA `71.9→74.2`，ChartQA `81.5→83.3`，DocVQA `89.5→91.1`，MMMU `52.9→54.1`，MMStar `55.5→57.7`，RLWDQA `67.7→68.1`，MMBEN `81.0→81.2`，MMBCN `78.1→78.5`，AVG `74.7→76.0`。同页表 11 是视觉塔（1.7B 语言模型、1.5T token）的另一实验，例如真实文档问答 RLWDQA `58.7→66.1`；从不同模型、不同训练规模的表 11 与表 12 无法相减得到某个模块的独立收益。
4. **附录（`primary-paper`）**　附 A 列评测任务归类；B.4 明示 DocVQA/InfoVQA/ChartQA 要求单词或短语，部分 OCR 套件用原题提示，指标比较保留输出格式。正文 §5.12 与附 A/B.4 未给出逐路断开、不同层号、网格大小交互、重训方差、投影器额外显存或每层代价的消融；这些问题改由独立干预论文定量验证。
5. **方法判断（`workspace-inference`）**　作者对照支持共同训练时三路中间特征在同格上带来额外任务效用，尤其文档和图表，增量因任务而异。该对照回答某种连接设计在特定预训条件下值多少分，已训练小模型能否由后路救回模糊主路需要另一种证据。
6. **本方向（`workspace-inference`）**　小 Qwen 的 2×2 固定主路采样和位置，记录每路从哪一层、何时合并、具体注入层及所读槽，分开报告推理期撤路和重训开关。工业微缺陷、针位、字符三项各自看配对转移。

<a id="paper-11b"></a>

### 11b · Interpreting DeepStack-Style Vision-Language Models

1. **身份与实读范围**　Du 等，*Do Input or Deeper-Layer Visual Tokens Drive Answers?*，2026 预印本 `2611.25713v1`。核正文 §§3–5、PDF pp.2–8，附 A pp.11–14、F–G pp.20–27、H 表 19–20 pp.28–29 及 I.6–I.7 p.37 的干预、恢复和短文本条目；其余编码表和开发实验未逐项量读。 [作者稿](https://arxiv.org/pdf/2611.25713v1#page=2) · [F–G](https://arxiv.org/pdf/2611.25713v1#page=20) · [I.6–I.7](https://arxiv.org/pdf/2611.25713v1#page=37)
2. **机制（`primary-paper`）**　九个原生检查点，不再训练。主路为语言输入视觉槽，later 则是原 DeepStack 的高分取样或 Qwen 系同格中间特征等。在本来的注入地址把选中区域改为 `v_a+k(v_b−v_a)`（式 1，`k=1` 是完全替换）；其余内容和位置固定，对同一替换分别问修改过的目标与未改控制对象。四格干预 `A_CC,A_CD,A_DC,A_DD` 控制两路干净/退化，坏主路恢复 `G_D=A_DC−A_DD`，与干净主路差 `I_rec=G_D−(A_CC−A_CD)`，每个模型保留原网格与槽。原 DeepStack 的多层数据带来额外图像采样，Qwen 原生路径具有同一地址。
3. **消融（`primary-paper`）**　图 1 / 表 2，PDF pp.1、5，在 64 张照片、128 个编辑上只换 main / later 触发目标颜色变化，DeepStack `5%/63%`，Qwen8 `65%/0%`，Qwen32 `74%/0%`；各条件至多四个控制答案变化，五个 Qwen3-VL 与两个同谱系 Cosmos3 检查点均偏主路。图 3、§5.4 p.7，同一最强条纹模糊让 Qwen8/32 各损失 `0.500`，干净 later 恢复 `0.078 [−0.060,0.216]` 与 `0.484 [0.453,0.516]`，对应直接答案的配对恢复差 `0.406 [0.266,0.547]`。Qwen32 身份标签格式下短文本也从 `1.000→0.500`，但恢复 `0.000 [−0.046,0.046]`。DocVQA 180px 长边重采样的 ANLS 损失 8B/32B `0.516/0.461`，`G_D≤0.030` 且交互区间跨 0。表 3/附表 19，GQA 确认组 Qwen8 完整 `72.50`，later 置零 `72.20`，main 置零 `54.45`。
4. **附录（`primary-paper`）**　表 14 p.26，半径 2 的轻微高斯模糊使 DocVQA 变化很小，四模型恢复区间均跨零；强退化实验单独用留出图像校准，表 15 列条纹 `σ/周期=0.37/0.40/0.43`、短文本有效字号 `4/3/2.5`、DocVQA 长边 `360/270/180 px`。附 I.6，Qwen32 在轻微条纹模糊时冲突选择性增强约 `0.609`，原无冲突准确率仍满分；I.7 说明条纹同损失的结论限直接回答，身份标签下 Qwen8 损失 `0.391`。附 G/表 17 报告 Granite 的 ANLS 与小写严格匹配可能反向，受末尾句号影响。表 19/20 的零替代和均值替代亦会反转模型效果；零化接口仍运行，NNCodec 的字节结果是传输计量。
5. **方法判断（`workspace-inference`）**　同样折损的条纹和字符提供强反例，表明旁路能驱动已有判别能力，也可能无法把精确字符转成答案。固定后训练权重的输入干预和 Qwen3 报告的共同预训比较可同时成立；合成任务的小样本和输入干预类型约束解释。
6. **本方向（`workspace-inference`）**　对短文本、仪表指针和纹理都做主路保真×旁路清晰四格，配对校准退化等级，并报告类别准确率、置信边际、双向转移和可能的格式差异。复用版本以 2B/4B 自身数据为准，避免直接搬 8B/32B 的恢复率。

<a id="paper-12"></a>

### 12 · MMFuser

1. **身份与实读范围**　Cao 等，*Multimodal Multi-Layer Feature Fuser for Fine-Grained Vision-Language Understanding*，以下表号来自 2024 作者稿 `2410.11829v1`，读正文 §§II–IV、PDF pp.3–8、图 3/6、表 I–VIII。ICPR 2026 同名会议章 pp.406–421 的作者列有变动，出版社页面可读书目与预览，会议版实验原页未获，表值锁定作者稿。作者稿 pp.9–11 为末节与参考文献，未附专门补充。 [作者原稿](https://arxiv.org/pdf/2410.11829v1#page=4) · [Springer 正式章](https://link.springer.com/chapter/10.1007/978-3-032-31666-0_27)
2. **机制（`primary-paper`）**　CLIP ViT-L/14@336，每层 `24×24`、stride 14；主 Q 用第 23 层，各 K/V 由第 3/8/13/18 层特征提供。逐地址可变形跨注意力学习采样偏移及权重来取跨层信息，后接自注意力再过原 LLaVA-1.5 MLP。视觉空间输出 `576→576`，所有槽保持原地址。正文 §III.C/§IV.A 把视觉塔冻结，用原始 LLaVA 数据做两阶段对齐及指令训练；新增跨注意力、自注意力可学。
3. **消融（`primary-paper`）**　表 I p.4 的五项均分，原 13B `63.0`，普通拼接/平均 `63.5/63.0`，与 p.7 换了一组指标的均分分开。表 VI p.7 固定 Q=23，K/V `[1,3,5,7]`、`[9,11,13,15]`、`[17,19,21,24]`、`[5,8,11,20]`、`[3,8,13,18]` 的六项均分为 `64.5/64.0/64.8/64.9/65.4`，原模型 `63.5`。偏晚组的 MME `1591.2` 高于默认 `1585.2`。表 VII 全局/线性 SRA/可变形注意均分 `64.2/64.3/65.4`；表 VIII 基线→跨注意→再加自注意 `63.5→64.4→65.4`，VizWiz `53.6→54.6→57.4`，SEED `61.6→62.2→62.0`。表 IV/V 7B 区域描述 CIDEr `37.2→39.7`、指代定位 P@.5 `51.7→57.4`；表 II 13B TextVQA `61.3→59.9`，表 III OCRBench 总分 `331→343`，其中纯文本识别 `176→171`，场景文字问答 `129→136`、文档 `19→25`。
4. **实现和失败证据（`primary-paper`）**　正文 p.8 Fig. 6 给图表和定位例，文本题示例证明局部可修正；作者稿 §§IV.D–E、图 6 与尾页均未给导致 13B TextVQA 下降的错误类型拆分、训练重复方差或视觉侧实测等时对照。表 VII 的线性/二次是复杂度分类，缺少同平台完整成本对比。原文仅能提供 13B 具体任务走向，不能据此断定是“早层噪声”。
5. **方法判断（`workspace-inference`）**　同视觉网格下的选择性跨层融合能够提高区位依赖指标，其收益有层组、注意机制与评测目标的依赖。纯识字子项逆向和 TextVQA 下滑应作为约束，而非由 OCRBench 总分覆盖。
6. **本方向（`workspace-inference`）**　给 2×2 的早层臂和末层臂同样的局部采样器与训练容量；另外保留简拼接，把表针定位、刻度字辨识和数值误差分别评分，免得整表平均吞没纯读取的回退。

<a id="paper-13"></a>

### 13 · Dense Connector for MLLMs

1. **身份与实读范围**　Yao 等，NeurIPS 2024，实读 [NeurIPS 正式 PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/3a10c46572628d58cb44fb705f25cbbf-Paper-Conference.pdf)，同一论文作者稿为 `2405.13800v2`。核对 §§3.1–4.3、PDF pp.3–9，附 A.1–A.4 pp.16–18 的新模块及视觉塔适配表，以及 pp.19–23 的代表性定性例。 [作者稿](https://arxiv.org/pdf/2405.13800v2#page=4) · [附录](https://arxiv.org/pdf/2405.13800v2#page=16)
2. **机制（`primary-paper`）**　CLIP-L/14@336 的 24 个 block 在 `24×24` 同格。STI 以步幅 `α` 平均池化早层序列，和末层以序列维拼接、共享 MLP，主槽随层数增加；SCI 在通道拼接所选层并以 MLP 投成相同地址的 576 槽；DCI 将各相邻层分组求和 `G_g=sum_{l∈g} F_l`，再拼接组向量与末层，以 MLP 投到 576 槽。主配置分 `[1–12]/[13–24]`，高效版在迁移后文特征进 LLM 之前做无参二维插值到 144 槽。预训阶段只训连接器，指令期按 LLM 规模全量或 LoRA，主要比较冻结视觉塔；正文 §4.1 的基准数据规模 558K/665K。
3. **消融（`primary-paper`）**　表 1 p.7 主结果下列各为 GQA/SQA/TextVQA/MMVet。末层 `62.0/66.8/58.2/31.1`；STI 8/16/24=`63.3/68.0/58.0/30.9`，加 20=`63.0/68.0/58.8/30.8`；SCI 8/16/24=`63.7/68.9/58.2/32.2`，16/24=`63.0/67.6/58.2/31.7`，加 20=`63.6/67.0/58.1/31.9`；DCI 三组=`63.6/67.8/58.6/32.6`，两组=`63.8/69.5/59.2/32.7`。表 2 AnyRes 保持 CLIP、7B 与 0.5M+0.6M 数据，LLaVA-NeXT/GQA `64.0→64.6`、TextVQA `64.5→65.6`、MMMU-val `35.4→37.6`；换 SigLIP 的 TextVQA `66.5` 同时换视觉塔。表 3 p.8 的 144 槽，高效 DCI 相对 TokenPacker，GQA `62.8/61.9`、VQAv2 `79.4/77.9`、MMVet `34.4/33.0`，该行 TokenPacker 是引来的报告对照。
4. **附录（`primary-paper`）**　表 6 p.17 添加更早第 4 层到 SCI 的 GQA/MMVet 从 `63.7/32.2→62.9/30.2`；加第 12 层为 `63.5/31.7`；1D Conv 代 STI 的池化使 GQA/MMBench `63.3/67.2→62.6/65.0`；2D Conv 代 SCI `63.7/66.2→63.6/66.0`；DCI 组内线性代相加 `63.8/66.8→63.7/66.4`。表 8 p.18 将 CLIP 解冻，7B TextVQA、MMVet `59.2/32.7→60.2/34.4`，GQA/SQA `63.8/69.5→63.7/67.4`。层表改变的是选入具体 block 或分组，原文在这些页没有连续扫描“浅层比例”，也未用方差或诊断区分噪声和过拟合。
5. **方法判断（`workspace-inference`）**　SCI/DCI 支持早中末层同格带来的小幅增量；第 4 层参与就可能回退。STI 有额外上下文长度，应用更高分辨率的 AnyRes 和使用更强视觉塔也有额外计算，效应按表分开处理。
6. **本方向（`workspace-inference`）**　把 SCI/DCI 型同槽汇合用作空间对照，固定早层索引、分组和可训练投影器，插值位置固定。仪表稀有刻度和材质边缘做分层统计，保留更早层恶化的对照。

<a id="paper-14"></a>

### 14 · S²-Wrapper（Scaling on Scales）

1. **身份与实读范围**　Shi 等，*When Do We Not Need Larger Vision Models?*，ECCV 2024；下文数字固定 `2403.13043v2`。读正文 §§3.1–4、PDF pp.3–10，附 A、C–F pp.16–22，重点表 8–9、11–13 与图 8–9。 [ECCV 版](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01334.pdf) · [v2 附 D–E](https://arxiv.org/pdf/2403.13043v2#page=19)
2. **机制（`primary-paper`）**　若底图边长 `r`、patch 步幅 `p`，尺度 `s r` 拆 `s²` 个 `r×r` tile，每片独立经过同一冻结编码器；拼 `s r/p` 网格，平均池化或插值回 `r/p`，各尺度按通道连接。LLaVA 原生 `336`、stride `14`，以 `{336,672,1008}` 表示 1×/2×/3× 的方案时为 `1+4+9` 个编码块，回到 `24×24` 共 576 个语言视觉位置，输入通道和投影适配必须增加。作者的表 1 只明列最大分辨率 1008。附表 8–9 是另一套 OpenCLIP 最大 672 的规模曲线。
3. **消融（`primary-paper`）**　表 1 p.6，7B baseline→S² 在 V* 属性/空间与 TextVQA `43.5/56.6/58.2→51.3/61.8/61.0`，13B `41.7/55.3/61.3→50.4/63.2/63.1`。7B TextVQA 增量 `2.8` 大于 13B 的 `1.8`，V* 反向，不能给模型大小单调规律。附 D 表 11 p.19 是冻结 DINOv2-B 的 ADE20k。`518/1036` 不切/切为 `55.7/56.3` mIoU，`518/1036/1554` 不切 OOM、切 `56.9`，单 518 的 Base/Large 为 `54.8/55.1`。附表 12 p.20 加和/拼接分别为 DINOv2 `55.7/56.9`、OpenCLIP `51.4/52.5`。表 1 未列同一 LLaVA 只给 1008 且其余因素对齐的臂，表 11 的对照控制切片和整图方式，始终保有多个输入尺度。
4. **附录（`primary-paper`）**　pp.18,20 的表 8–9 给 OpenCLIP Large 的 `224`、`224+448`、`224+448+672` FLOPs `79.4/389.1/1634 G`；V* 属性 `36.5/40.0/35.7`，MMVet `31.6/33.0/32.8`，继续加尺度可反降。表 13 DINOv2-B 的 224 三档 `138.5/39.5/16.5 images/s`，单尺度 Giant `17.2`；518 三档 `34.9/7.7/2.7`，单 Giant `3.8`。该表仅给视觉模型吞吐；融合 LLaVA 的完整端到端时延和同预算高分单尺度未列。正文图 7 和附 F 图 9 同时给出大模型可识别的稀有物体与多尺度可恢复的小细节。
5. **方法判断（`workspace-inference`）**　S² 的稳定贡献是增加冻结视觉塔实际见到的采样，同时保留 576 个 LLM 位置。附录显示切法、融合、硬例和视觉骨干都会改变增量；LLaVA 表未分离多尺度与最高分输入本身。 图 6 显示 ViT/OpenCLIP 在预算小于 Huge 骨干时用 Base 扩尺度较占优，但 DINOv2 同预算常由 Large 扩尺度获益；图 7 的大骨干优势更多出现在辨识稀有实例的例子，此处比较的是视觉塔规模。
6. **本方向（`workspace-inference`）**　把最大分辨率固定，补高分单尺度切片与 S² 多尺度拼接，并报告视觉塔 `1+4+9` 个块的重复计算与 LLM 同槽代价。仪表边缘的周期细纹可用只移动切片边界的重测区分尺度与拼接效应。

<a id="paper-15"></a>

### 15 · Cambrian-1

1. **身份与实读范围**　Tong 等，*A Fully Open, Vision-Centric Exploration of Multimodal LLMs*，NeurIPS 2024。下列主表用 `2406.16860v2` §§3.4–4（PDF pp.11–15，与印页相同）、附 D.1/D.3（PDF pp.33–34、38）和 F（PDF pp.46–47），另核 NeurIPS 会议版的对应模型卡和训练附录；未逐表复算 D.2 的全部单塔结果。 [正式版](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html) · [v2 SVA](https://arxiv.org/pdf/2406.16860v2#page=14) · [附 F](https://arxiv.org/pdf/2406.16860v2#page=47)
2. **机制（`primary-paper`）**　CLIP-L/14@336 原 `24²`，SigLIP-SO400M/14@384 `27²`，DINOv2-L/14@518 `37²`；开放 ConvNeXt-XXL@1024 取四个 stage，对齐至 `96²` 再沿通道拼接。SVA 对第 `i,j` 个粗查询读取多塔中同地址附近窗口的 K/V，附 F 另加全局池化特征和局部位置编码。标准 `L=24` 生成 `576` 个主槽，各塔的局部覆盖据其对齐格；LLM 中还可隔层以跨注意读原侧路。`D=3,G=1`；最终 8B/13B/34B 跨注意间隔 3/4/9 层。附 F 印刷字面出现 `576×576`，其同句 `k_m=1,L=24` 与图/公式指 576 个位置即 `24×24`，这里按数学维度保留疑似排版错误。
3. **消融（`primary-paper`）**　v2 表 4（PDF p.14）共用四塔，按 General/Knowledge/OCR&Chart/Vision-Centric，拼接 `67.2/48.9/50.1/52.6`，Resampler `63.1/46.5/27.1/42.6`，SVA 去 LLM 内聚合 `68.0/49.5/55.2/52.6`，标准 SVA `68.5/49.7/55.5/53.2`。无深注入臂还改了 `G=3`，表 6 专项才给同类开启 `52.4→53.3`。表 5（PDF p.15）都是 36 槽，插值+MLP、C-Abstractor、LDPv2、SVA 的 OCR&Chart/Vision-Centric `28.1/43.7、26.1/44.3、28.7/43.9、31.4/46.9`。表 6 深度 `D=2/3/4` 给 `52.1/52.4/52.8`，查询组 `G=1/2/3` 给 `52.4/52.6/53.1`。不同塔来自 v2 表 3（PDF p.12），SigLIP+DINO 加 ConvNeXt 后 OCRBench `30.00→34.67`（原表尺度）、DocVQA `53.99→58.69`、CV-Bench3D `53.58→60.33`；再加 CLIP，OCRBench `34.67→32.67`、2D `55.74→58.54`、3D `60.33→60.42`（各沿原表列）。SigLIP+ConvNeXt 再加 DINOv2 时，TextVQA `46.52→45.53`、CV-Bench 2D `58.83→55.74`，3D 则 `56.58→60.33`。
4. **附录（`primary-paper`）**　附 D.1 表 10（PDF p.34） 列不同塔分辨率、宽度及插值后槽数。附 F 表 22（PDF p.47）四塔在 GQA/DocVQA 的注意权重，ConvNeXt `27.7/44.5%`、SigLIP `29.7/31.1%`、CLIP `18.5/13.4%`、DINOv2 `24.1/11.0%`；模型可因图类调重，权重仅反映模块归一化行为。训练量有别，表 3 是 1.2M adapter+737K instruction，附 F 完整模型用更大 adapter 数据。附 F 另披露解冻拖慢训练，四塔消费和侧路持续读入需另拆账。
5. **方法判断（`workspace-inference`）**　同 36 槽的空间查询在 OCR/Chart 与 vision-centric 有直接对照，完整模型的增益仍捆绑塔、分辨率和额外侧路。去深聚合后 OCR 项损失小于改连接器，塔的注意权重本身不构成独立归因。
6. **本方向（`workspace-inference`）**　采用原格局部 K/V 作为强空间臂，单塔固定各臂的最高采样与同地址窗口；另报 LLM 实际可读的高分证据和耗时，不用相同主槽掩盖高分旁路。

<a id="paper-16"></a>

### 16 · LLaVA-UHD（初代）

1. **身份与实读范围**　Xu 等 `2403.11703v1`，同一工作 ECCV 2024 正式版首作者 Guo；分别核 v1 §§3–4 PDF pp.5–10、附 A–C pp.14–16，ECCV §3–4、PDF pp.6–13。版本化记录避免把 v1 的 TFLOPs 与正式版的时长并列成同一实验。 [v1](https://arxiv.org/pdf/2403.11703v1#page=5) · [ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11080.pdf#page=6)
2. **机制（`primary-paper`）**　用原图面积/标准片面积得片数，再在片数附近的因式分解里选与图像长宽相符的格；裁片插值 CLIP-L/14 的二维位置编码，不同片用共享视觉塔（stride 14）。Perceiver 类空间约束 resampler 按局部区域读可学查询，按行和片间分隔符重排，再附全局视图。v1 每片 64 槽，正式版每片 144，含 overview 为 `64(N+1)` 或 `144(N+1)`，含语言分隔符的总上下文再增加。正式版两阶段只训 projector（558K，一 epoch），然后连接器与 Vicuna-13B（665K），默认冻塔；v1 表 4 的主结果启用指令期微调。
3. **消融（`primary-paper`）**　v1 表 2 p.8 基线/适形编码/UHD/换 MLP/MLP+固定片/去空间 schema，TFLOPs=`15.50/15.50/14.63/113.65/80.10/80.07`，TextVQA=`61.3/61.8/67.7/66.9/66.1/65.4`。v1 表 3 极端长宽比在同顺序的前五臂为 `58.4/60.7/64.5/63.9/58.5`。v1 表 4 p.9 ViT 冻结、仅预训解冻、仅指令解冻、两期解冻的 TextVQA=`65.7/58.9/67.7/62.6`。正式表 2 p.11 前五臂列训练时长 `21/21/22/52/62 h`，TextVQA=`61.3/62.3/67.0/66.5/66.4`；换 MLP 在 VizWiz `55.0→57.6`。正式表 3 极端宽高比五臂 TextVQA=`52.4/57.3/61.5/60.5/58.5`，正式表 4 p.12 冻结/仅微调/两阶段解冻的 TextVQA `67.0/66.2/63.5`、GQA `64.9/65.3/63.1`，与 v1 最佳设置不同。
4. **附录（`primary-paper`）**　v1 附 A 的 GPT-4V 处理阶段仅为行为推断。附 B pp.14–15 对动态切片证明候选因式分解的形变有界，含最坏示例；表 1 最大 `672×1008` 与正文 `672×1088` 留各自出处。附 C 进一步讨论最大分辨率和方法适配，正式版 §4.1 另列 8×A100 时长，表 3 的极端比样例以在原长边加填充/扩展投影制作，专项数字限这些数据。两版表中未控制 resampler/MLP 末槽数与训练时长同时相等。
5. **方法判断（`workspace-inference`）**　适形和实采样解释重要部分，压缩头用相近 OCR 表现降低了序列代价；v1 的 64 独立于正式 144，不能按更大预算直接推断准确率，因为训练和分割也改了。
6. **本方向（`workspace-inference`）**　保留同一片布局、局部边界和 `576` 或选定固定槽的 MLP/区域聚合对照。用跨切片的指针、字符和微裂纹检验位置分隔符是否帮助定位，把原图适形单独入账。

<a id="paper-17"></a>

### 17 · FMVR

1. **身份与实读范围**　Pan 等，*Frequency-Modulated Visual Restoration for Matryoshka Large Multimodal Models*，CVPR 2026 Findings，本文取 `2603.11220v1`，核 §3–4、PDF pp.3–8，附 A/B pp.14–16，重点 B.3–B.5 表 10–11 和图 7。 [CVF](https://openaccess.thecvf.com/content/CVPR2026F/html/Pan_Frequency-Modulated_Visual_Restoration_for_Matryoshka_Large_Multimodal_Models_CVPRF_2026_paper.html) · [作者稿](https://arxiv.org/pdf/2603.11220v1#page=3) · [附录](https://arxiv.org/pdf/2603.11220v1#page=15)
2. **机制（`primary-paper`）**　LLaVA-1.5 的 CLIP-L/14@336 原格 `24²`，M³ 构造 `24²/12²/6²/3²/1²` 预算的输入 `X`；FMVR 在各预算上再取空间池化残差 `A=X−AvgPool(X)`、`M=X−MaxPool(X)`，式 (2)–(7)，每臂用可学逐通道权 `W` 及原特征乘法调制，`Y=(W_A⊙A+A⊙X)+(W_M⊙M+M⊙X)`。其 MaxPool 为非线性，作者所称低/高频应就池化残差的启发式语义解读。槽数依当前预算不变。§4.1 558K 第一阶段仅调 FMVR；再按 LLaVA-1.5/NeXT 用 665K/1M，文中另给视觉塔学习率 `2e−5`，不能将系统增益全归于参数很少的算子。
3. **消融（`primary-paper`）**　表 2 p.5 的 144 槽，M³/完整/去 AvgPool 臂/去 MaxPool 臂均分 `62.5/63.8/63.0/63.3`，TextVQA `54.8/55.5/54.3/55.0`，POPE `87.0/86.4/85.7/86.9`，GQA `61.3/62.3/62.0/62.6`，VizWiz `53.1/55.1/54.6/53.3`。对应选择未必各任务都同向。表 1 FMVR 的 `576/144/36/9/1` 槽均分 `64.7/63.8/62.9/61.1/57.7`，TextVQA `57.8/55.5/55.3/50.8/49.2`。表 3–4 p.6 的 576 原基线、FMVR 144/36 的 prefill 为 `58.1/19.5/18.0 ms`，总显存 `21.6/15.0/13.8 GB`，表 4 在 576 下单计 FMVR FLOPs 为 `6.4e−5`（沿原表尺度），视觉编码仍 `0.349`。表 5 剪枝对照的 192 是不同预算方案；表 6 NeXT 汇总也需保留 5 个视图、320 对 180 等实际预算边界。
4. **附录（`primary-paper`）**　表 10 p.15 比较粗预算构造，144 槽在平均池、序列取点、空间取点、最大池的 TextVQA 为 `55.5/53.7/50.6/53.3`，该表替换的是 M³ 预算采样，区别于表 2 的调制臂。表 11 p.16 本文 vs 自建 baseline 在 576/144/36/9/1 的 TextVQA 从 `58.2/57.3/56.7/52.2/49.6` 变 `57.8/55.5/55.3/50.8/49.2`，五档全低；同五档 VizWiz 从 `50.0/48.3/46.8/46.0/45.5` 变 `56.5/55.1/52.9/50.7/49.7`，全升。表 11 的 baseline 144 TextVQA `57.3` 与表 2 的具名 M³ `54.8` 为不同对照。图 7 是选出的较难 OCR 成功样例，不能抵消表 11 的总体 TextVQA 走势。附 B.1/B.2 还检查 Qwen2.5-VL 与 LLaVA-13B 预算，Qwen 表在 1296 原槽上插同类模块。
5. **方法判断（`workspace-inference`）**　可训练空间残差在均分和 VizWiz 的增益是真正强对手；对本方向最贴近的 TextVQA，结论依底座选择而反转。表 2 锁定 Avg/Max 两臂的组合效应，未与同训练的正交频域核做对照。
6. **本方向（`workspace-inference`）**　留 M³ 纯池化、FMVR 两臂以及同容量的 DCT/局部差分，把阶段同权重适配。在相同图像配对计 OCR 字段和纹理召回，分别检验是否值得在小 Qwen 上开可训练残差。

<a id="paper-18"></a>

### 18 · Fourier Compressor

1. **身份与实读范围**　Wang 等，*Frequency-Domain Visual Token Compression for Vision-Language Models*，ECCV 2026 Spotlight。同身份 `2508.06038v3` §§3–6、PDF pp.4–12（参阅参考文献 pp.13–15）；比对正式 pp.4–14 的全文方法、讨论和实验表。v3、正式 PDF 均无编号附录。Springer 正式章节内未列 Supplementary Information；通过会议活动入口未取得独立附件。 [v3](https://arxiv.org/pdf/2508.06038v3#page=4) · [Springer 正式章](https://link.springer.com/chapter/10.1007/978-3-032-37035-8_16) · [正式全文](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/550.pdf) · [会议活动](https://eccv.ecva.net/virtual/2026/poster/3240)
2. **机制（`primary-paper`）**　把视觉序列还原同层 `N_h×N_w` 原格，沿高/宽、逐通道做正交 DCT-II，固定取 `F[0:C_h,0:C_w]`，再在 `C_h×C_w` 小格 iDCT 后平铺；式 (6)–(10)、算法 1。LLaVA-1.5 的 `24²` 是 stride 14，压到 `16²/12²/8²/6²`；Qwen2/2.5-VL 在 2×2 merger 后 stride 28 的动态格做同类操作。压缩器无参，系统有训练：v3 表 2 的 LLaVA 558K/665K 两阶段依次为投影对齐与相同投影+语言 LoRA（1/2 epochs，语言 LoRA rank 128）；Qwen 用 600K 继续微调两 epoch，视觉塔、投影和 LLM 都可更新。
3. **消融与对照（`primary-paper`）**　v3 表 3 p.10 的本文各预算如下，均分和四项细节列为原值。表中 MQT 的 256/144/64/36 均值为 `63.4/62.8/61.9/61.1`，但 TextVQA 144 槽 PruMerge `57.1` 高于 Fourier `54.7`，同表 13B 为 `58.6>57.4`。表注说明多数外部基线由原文转引，MQT 的 TextVQA 为作者新评。

   | 宿主、语言视觉槽 | 八项均分 | TextVQA | GQA | SciQA | MMMU |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | 7B 原生 576 | 64.6 | 58.2 | 62.0 | 66.8 | 35.3 |
   | 7B Fourier 256 | 64.6 | 56.0 | 62.7 | 69.9 | 33.1 |
   | 7B Fourier 144 | 64.6 | 54.7 | 61.7 | 69.0 | 35.3 |
   | 7B Fourier 64 | 63.3 | 52.6 | 60.4 | 69.3 | 34.4 |
   | 7B Fourier 36 | 62.1 | 51.0 | 59.5 | 69.0 | 32.8 |
   | 13B 原生 576 | 67.3 | 61.3 | 63.3 | 71.6 | 36.4 |
   | 13B Fourier 144 | 65.9 | 57.4 | 62.7 | 71.1 | 35.8 |

   v3 表 4 p.11 的 Qwen2-2B/Qwen2.5-3B 平均 `553→236` 槽，TextVQA 分别 `78.2→75.4`、`77.6→76.1`，均分却 `66.8→65.7`、`71.1→72.6`，RealWorldQA `61.4→61.6`、`59.6→64.3`。表 6 p.12 视频 LLaVA、Qwen2、Qwen2.5 的原生/压缩平均 `45.6/44.0`、`61.4/59.8`、`65.2/62.9`，有单子项上升也有 8–9 点回退。pp.4–6 的图 1–3 属谱能量、RGB 扰动和图像变形下的表示相似性。
4. **实现和缺口（`primary-paper`）**　已核 v3 §§3–6 及正式同范围，6 张表分别为复杂度、训练配置、LLaVA、Qwen、FLOPs、视频；原页未见 DCT 对 AvgPool/双线性/随机、截断形状的受控比较，也未见冻结/解冻的全因子跑表。v3 表 5 用 RTX4090 的 calflops（`8.54→4.30/2.81/1.75/1.38 T`）；图 5 的 TTFT 和 KV 是 A100-40G，论文 `31.2%` 的“速度”具体指 TTFT，解码 TPS 没给。本文的上左矩形公式明确了机制，不能把设计写成已做过形状消融。
5. **方法判断（`workspace-inference`）**　单格低通能保持部分综合能力，精细 OCR 对所有所测宿主都有回退。额外训练和外部基线的协议差异限制因果归因，谱能量集中不能替代微小证据的任务检验。
6. **本方向（`workspace-inference`）**　同任务、同输入格、同训练时间下做 DCT 低通对均池、降采样 Gaussian 与结构化空间分区；旋转或斜排针位/字笔画做结构敏感性，记录原始正确样本的回退和恢复。

<a id="paper-19"></a>

### 19 · Braco

1. **身份与实读范围**　Zhong 等，*Beyond Selection: Token Parameterization for Extreme Visual Token Compression*，NeurIPS 2026 Spotlight，`2609.35232v2`。核 §§3–4.4、PDF pp.4–9，附 E–I pp.15–19、J pp.19–25（含表 4/6/11/12）和 K p.25。 [v2 主图](https://arxiv.org/pdf/2609.35232v2#page=9) · [校准](https://arxiv.org/pdf/2609.35232v2#page=24) · [作者发布](https://github.com/zrrraa/Braco)
2. **机制（`primary-paper`）**　主试验为 CLIP ViT-L/14@336 的同一 `24²` 末段输出格、Vicuna-7B。正交 DCT 保留 `C²` 个低频骨架槽，有 input-independent 的极坐标 Fourier 位置嵌入，经门控线性投影，或用同子空间的 iDCT 重参；另用可训练的轻量池化在原格上算 `S` 个 sparsemax 空间加权和，带原格梯度先验。式 (11)–(13) 给 `K=C²+S`，拼接后在 projector 前输出定长；残差列来自原格的可读证据，原始设计不要求逐像素 `X−lowpass(X)`。主对照共同训练，附表另报资源与多种骨干。
3. **消融（`primary-paper`）**　Fig. 5 p.9 三组均为归一化八项 Acc.（未压缩模型=100）。三组的选项与原数如下。表 1 p.7，25 槽 Braco/TokenPacker = `95.2/94.2`，但 TextVQA `52.3/53.3`、POPE `82.6/83.0` 及视觉到 prefill `41.03/38.40 ms` 都由 TokenPacker 优先；Braco 的 GQA `65.4>64.1`、MMVet `30.4>29.3`。同 16 和 9 槽，TextVQA 仍为 `51.9/53.4`、`51.1/51.2`，4 槽才 `50.2/47.0`。表 1 的 4 槽 QueCC `91.4`，Braco `91.2`。

   | 图 | 同槽自变量 | 归一化 Acc. |
   | --- | --- | --- |
   | 5a，K=9 | 纯频 `c3s0` / 混合 `c2s5` / 混合 `c1s8` / 纯空间 `c0s9` | 89.8 / 93.2 / 91.6 / 92.0 |
   | 5b，K=16 | Polar Fourier / Learned / 2D-SinCos | 94.0 / 93.2 / 93.1 |
   | 5c，K=16 | Braco / Spatial / Haar / iDCT / RandRot | 94.0 / 91.0 / 91.7 / 90.9 / 91.5 |

4. **附录（`primary-paper`）**　表 4 p.20 的 `K=4/9/16/25` 对应 `c1s3/c2s5/c3s7/c4s9`，全有 PE，前三直送系数，后者对 16 骨架槽 iDCT。表 6 按 `Acc/GFLOPs/ms/MB`，`c2s5 93.2/1.382/1.067/8.729`，`c2s0 85.7/0.152/0.288/4.504`，`c0s5 88.2/1.382/1.091/8.729`，`c3s0 89.8/0.152/0.289/4.504`，`c0s9 92.0/1.396/1.077/8.734`，故纯频臂模块成本显著更低而读数较差，纯空间臂更接近混合成本。表 11 p.24 三次无标签 1024 图重采，CLIP、SigLIP、SigLIP2 的 `K_b*` 在预训与 DocVQA 分别 `16(16–16)→25(16–25)、64(64–64)→81(64–81)、36(36–36)→49(36–49)`，阈值是骨架预算。表 12 p.25 3-seed mean±SD，Braco 25/16/9/4 槽 `95.18±0.10/94.12±0.10/93.29±0.12/91.28±0.15`；TokenPacker 25/16/9 `94.24±0.13/93.70±0.15/91.48±0.18`；QueCC 16/9/4 `93.88±0.12/93.02±0.14/91.35±0.16`。表 8 的异骨干 3B 证据是 Qwen2.5-3B 宿主，预算、原始输入数不同；表 10 计时还区分 A100/A800 和不同 batch。
5. **方法判断（`workspace-inference`）**　固定极限预算下，混合优于论文所选的单路配置，DCT 可在同 16 槽的受控替换中优于 Haar 和原格采样。这个收益与残差、索引和坐标组织共同形成；TextVQA 及模块时延可出现次序反转，阈值依视觉分布。
6. **本方向（`workspace-inference`）**　按骨架与局部槽分别记录预算；将 Braco 原格加权和、真正 Laplacian `X−expand(reduce(X))` 及 FMVR 池化调制分开。对不带标签的微缺陷目标域先校坐标切换，再用预先固定的 2×2 测一次，高频证据与广域语义独立评分。

<a id="paper-20a"></a>

### 20a · FastVLM

1. **身份与实读范围**　Vasu 等，*Efficient Vision Encoding for Vision Language Models*，CVPR 2025 正式全文 PDF pp.2–7（印 19770–19775），核 §3.1–3.2 图 2–6、表 1–6，与补充 A–E、PDF pp.1–5，主要表 7–12 与失败例 13–15。 [CVF 正文](https://openaccess.thecvf.com/content/CVPR2025/papers/Vasu_FastVLM_Efficient_Vision_Encoding_for_Vision_Language_Models_CVPR_2025_paper.pdf#page=3) · [CVF 补充](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Vasu_FastVLM_Efficient_Vision_CVPR_2025_supplemental.pdf)
2. **机制（`primary-paper`）**　FastViTHD 五阶段用卷积 stem stride 4，阶段间四次 stride 2，浅高分阶段以卷积为主，自注意力留给小格的后段；末层总 stride 64，512/768/1024 原生生成 `8²/12²/16²`（64/144/256）个槽，末图过 MLP。补充 B 另记 7×7 depthwise ConvFFN。多层拼接是表 2 的独立探索。训练配置有保持 LLaVA 558K+665K、第二阶段全模块，以及补表 8 带 15M 预训练和 1.1/6.5/12.5M 指令规模的系统版本。
3. **消融（`primary-paper`）**　表 1 p.3（印 19771），ViT-L/14@336 冻/训与早期四阶段 FastViT@768 都是 576 槽，视觉延时 `127.4/127.4/34.5 ms`，五项均分 `60.1/61.2/62.6`，DocVQA `28.1/28.7/34.4`。表 2 五项均分从四阶段 FastViT 的 `62.6` 到多阶段融合的 AvgPool `62.7`、DWConv `62.9`，DocVQA `34.4/35.1/34.7`，TextVQA `62.3/62.2/62.5`。表 3 p.4，224 输入上的 CLIP 标准精度左近，ViT-L/14 vs FastViTHD 为 `79.2/78.3` ImageNet、`47.2/6.8 ms`、38 项平均同 `66.3`。表 4 p.5，64 槽的 ConvNeXt-XXL@256/FastViTHD@512 的视觉延时 `89.9/33.5 ms`、五项均分 `58.3/60.4`；256 槽 ConvNeXt-L/XXL@512 与 FastViTHD@1024 为 `71.9/397.1/235.6 ms` 和 `61.3/63.9/63.9`。表 5 p.6 与 MQT 同 144 槽时，TextVQA `62.9` 是 FastViTHD，MQT 该格未报；同表真正报告了 GQA `62.4/61.4`，且两者输入 `768/336`。图 5 表明大输入编码变成主导项。
4. **附录（`primary-paper`）**　正文表 6 R2/R3/R4 的 OneVision 与两种 FastVLM-0.5B 的最大槽 `7290/256/256`，DocVQA `70.0/61.0/70.4`，指令数据 `3.2/1.1/12.5M`。**430/125 是视觉模型百万参数数**。补表 9 p.2 报实际视觉编 `2721.4/116.3 ms`、LLM prefill `11402.4/50.5 ms`；二者相加即正文 TTFT 约 `14124/166 ms`（MacBook Pro M1 Max，Core ML/MLX 分测）。补表 12 的三次冻结 FastViT 对照 `TextVQA 60.71/60.61/60.68`；补表 14 展示升分辨率足以改正的例子，表 15 的低/高分小模型均读错数字，提升 LLM 后才修复。
5. **方法判断（`workspace-inference`）**　更早下采样的层次塔是有效的视觉编码效率替代，表 2 反而显示多阶段读出只有小增量。高分小模型偶有可辨但读错的例子，训练规模和语言能力需要单列。
6. **本方向（`workspace-inference`）**　以原生高 stride 或高分 Gaussian 池化当简单空间臂，切片、吞吐和总 TTFT 单列。读表数字、微缺陷坐标和语义均分分别统计，防止把更大的指令语料归因于 stride。

<a id="paper-20b"></a>

### 20b · PyramidDrop

1. **身份与实读范围**　Xing 等，CVPR 2025 正式题名 *Conical Visual Concentration for Efficient Large Vision-Language Models*；以下消融数字锁 `2410.17247v2` *PyramidDrop*，核 §§3–4、PDF pp.3–9 的图 1–4、表 1–8 与附 B.1 pp.12–13 表 9。另核正式稿 p.7（印 14599）及 CVF 补充 pp.1–2 表 1–2。 [CVPR 论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Xing_Conical_Visual_Concentration_for_Efficient_Large_Vision-Language_Models_CVPR_2025_paper.pdf#page=1) · [v2 正文](https://arxiv.org/pdf/2410.17247v2#page=3) · [v2 附 B](https://arxiv.org/pdf/2410.17247v2#page=12) · [CVF 补充](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Xing_Conical_Visual_Concentration_CVPR_2025_supplemental.pdf#page=1)
2. **机制（`primary-paper`）**　常规 ViT/MLP 构造初始视觉槽，LLaVA-1.5 视觉格 24²/stride 14，NeXT 有多片。把 32 层 LLM 分成四段，第 8/16/24 层后以最后指令 token 的 `q` 乘视觉 `Kᵀ` 得分去掉排名末尾，且不需输出完整注意力。每段剩 `λ` 比例，默认 `λ=.5` 时输入 576→288→144→72，等宽跨层平均 270，常见统计的 192 是另一组稀疏配置。可以套用原 checkpoint，也有裁剪贯穿训练和推理的版本。FLOPs 在式 (5) 汇总语言侧视觉 token 相关计算。
3. **消融（`primary-paper`）**　表 1 p.5 的纯推理，NeXT-7B 无剪/FastV/PDrop 的 TextVQA `67.2/66.5/67.0`，FLOPs `20.8/10.6/9.5 T`；1.5-7B 为 `58.2/57.2/57.6`。表 2 的 192/128/64 层平均槽，PDrop 五项 `67.2/66.4/60.8`、TextVQA `56.5/56.6/50.6`，原 `69.4/58.2`，最紧 64 档 SparseVLM TextVQA `51.8` 反超。表 3–4 p.6，NeXT-7B 5 片无剪/训练及推理 PDrop，GPU·h `366→218`，DocVQA `70.0→69.0`、InfoVQA `33.3→31.7`、TextVQA `67.2→67.7`；9 片 `483→269`，三指标 `74.3→75.0、36.2→37.4、67.6→68.4`。表 5 p.7 同 LLaVA-1.5 recipe 的 OCRVQA/TextVQA，原 `59.8/58.2`、PDrop `61.0/58.5`、FastV `60.7/58.4`。图 3 p.8 报训练版/原版在层 2/8/16/24 单点裁剪与保留比例的 TextVQA 曲线，早层对过早丢弃更敏感；图示中的读钟答对例无分母。
4. **附录（`primary-paper`）**　正文表 7 p.8 固定 NeXT 5 片，`λ=.4/.5/.6` 对应 DocVQA `66.6/69.0/69.8`、InfoVQA `31.8/31.7/33.0`、FLOPs `8.22/9.46/11.0 T`。附表 9 p.13 固定 .5，3/4/5 段 TextVQA `58.4/58.5/57.8`、GQA `62.0/61.9/61.4`、FLOPs `2.13/1.78/1.38 T`，绝对训练 `85/79/75 GPU·h`；附表的 3/5 段括号百分比与原始时数除以 104 不吻合，采用绝对数。32 段每层半减，正文说明在第 8 层只余约两槽。CVF 补充 §1.2 对 FastV 改用 FlashAttention、在同 8×A100-80GB 复训 LLaVolta、将 Q-Former query 扩至 288，细节对速度口径有影响。NeXT 对照来自作者复训的开源数据路线；完整端到端 TPS 和逐层工业失败率未从正文或附录获得。
5. **方法判断（`workspace-inference`）**　语言侧可逐层缩短已经带有大量视觉信息的输入，时机和训练适应比末层长度重要。极紧槽数时尝试保留早层看细节，不可依据平均槽推断一张图的局部证据仍存在。
6. **本方向（`workspace-inference`）**　将该路线当作语言层计算日程控制。2×2 做早层视觉采样和空间/频域分解时，要么固定各臂的日程，要么另测日程对读针、字符、低对比纹路的影响，完整列每层槽和晚层能读的地址。

## C · 工业多尺度、浅层特征和仪表读数

<a id="paper-21"></a>

### 21 · PatchCore · Towards Total Recall in Industrial Anomaly Detection

1. **身份与本轮实读范围。** Roth 等，CVPR 2022 正式版 PDF pp.3–8（印刷 14320–14325），读 §§3.1–3.3、4.2–4.5、图 4–6 和表 2–5。另读正式补充 PDF pp.1–7 §§A–C、表 S4–S6、图 S1–S6。正文表 4 的正式 PDF 字面为 `1+2+3`，其印刷表格与补充表 S4 一致。[正文](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf#page=7) · [正式补充](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Roth_Towards_Total_Recall_CVPR_2022_supplemental.pdf#page=1)
2. **核心方法精确拆解。** `primary-paper`。冻结 ImageNet 预训练骨干，默认 WideResNet50 stage 2/3，按网络标准 stride 8/16 推得 224² 输入约 28²/14² 格，stage 1 为 stride 4、56²。每点对奇数边长邻域做局部聚合，默认 $p=3$、滑步 $s=1$ 保留位置，粗层双线性对齐到细层后合并。训练仅以正常图填充逐位置 patch 记忆库；贪心 coreset 近似最小化全集各点到其最近代表的最大距离。测试对每个查询 patch 求最邻近正常样本距离，最大距离加重加权得到图级分值，patch 分值上采样并平滑得到热图。无视觉到语言槽。
3. **核心消融实验全剖析。** `primary-paper`。表 4 同 WRN101、280 输入、1% coreset，`2+3` 图 AUROC／像素 AUROC／PRO 为 99.4／98.2／94.4，`1+2+3` 为 99.2／98.4／95.0。加第一层时图级 −0.2 pp、像素 +0.2 pp、PRO +0.6 pp，细网格、通道来源与未压库候选数量一起变化。`1+2` 是图 4 的 WRN50 层组合，不在该 WRN101 数值表。图 4 的单独 stage 2 与 2+3 图级近似，后者改善像素定位，`1+2` 在两指标均略低于单 stage 2，三层比 2+3 也仅近似同像素但较低图 AUROC；正文 p.6 图 4 的邻域从 1 至 7，两曲线在 3 附近最优，增至 7 时图 AUROC 约 94.3%、像素约 96%，均为按坐标读出的图示近似值。补充 p.6 图 S5 同时检视 PRO。额外改变骨干与输入至 320 的三模型 ensemble 得 99.6／98.2／94.9，属于组合系统。表 5 的 100%／10%／1% 库分别 0.60／0.22／0.17 s、图 AUROC 99.1／99.0／99.0、像素 98.0／98.1／98.0、PRO 93.3／93.5／93.1；搜索连同骨干前向计时。图 5 中 coreset 优于随机和学习代理。正文另报增大查询/建库取样步幅至 2／3 时图 AUROC 97.6／96.8，说明减空间采样与压正常库是不同变量。
4. **关键附录深挖。** `primary-paper`。§C.3 在 288²／360²／448² 和 $p\in\{3,5,7,9\}$ 扫描，图 S4 图级较快饱和，像素定位受益更持续。补充表 S6 224²、1% 库更换五个骨干时，图 AUROC 98.7–99.0、像素 97.8–98.1、PRO 92.2–93.3。§C.4 在 F1 最优阈值下找到 19 假阳＋23 假阴，共占 1,725 测试图的 42 张。部分漏报实际已有局部响应但强度不足，也有小缺陷遇到采样限制、预处理裁掉缺陷的例子；假阳中包含标注歧义、正常纹理变异或背景。
5. **真实方法价值。** `workspace-inference`。正常记忆去冗余有清晰的质量—耗时对照。WRN101 表格证实浅层加入后定位与图级排序走向分离。原文没有同取样网格、同特征维度和同绝对训练库大小的替换对照，也没有逐图错误配对解释那 0.2 pp 图级下降。
6. **对本方向的启示。** `workspace-inference`。在同一 Qwen 输入先把两种层来源投影到相同地址、通道与局部槽数；另做输入采样轴。按缺陷像素宽／有效 stride 分层，分别记图级误报与定位收益，保留裁切删失和响应太弱两类失败标签。

<a id="paper-22"></a>

### 22 · WinCLIP · Zero-/Few-Shot Anomaly Classification and Segmentation

1. **身份与本轮实读范围。** Jeong 等，CVPR 2023 正式版 PDF pp.3–8（印刷 19608–19613），读 §§3、4.1–4.3、5.1–5.3、图 3–5 和表 4–8。正式补充 PDF pp.1–6 §§A–C 读表 8–9、度量、预处理和图 7–11 失败案例，同时回查 §D 的类别拆分。另核 arXiv:2303.14814v1 §5.3 表 8 的首行，和 CVF PDF 实件 p.8 一致。[正文表 8](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf#page=8) · [正式补充](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_CVPR_2023_supplemental.pdf#page=2) · [作者稿](https://arxiv.org/html/2303.14814v1#S5)
2. **核心方法精确拆解。** `primary-paper`。冻结 OpenCLIP ViT-B/16+，240² 图的 patch 格 15²，步幅 16 px。每次在浅层的 patch 嵌入选定窗口，只送被保留 patch 和 `[CLS]` 经过后续视觉 Transformer，再取与文本对齐的窗口 `[CLS]`。按一个 patch 滑动，2²／3² 窗分别覆盖 32²／48² 像素，另有整图 `[CLS]`，原输入采样一致。每格将覆盖它的 $n$ 个窗口相似度异常分数按 $n/\sum_i(1/s_i)$ 聚合，再以同法融合尺度。few-shot 增存末层 patch 与两种窗的正常参照，通过最小余弦距离、各尺度分图合并，无语言前缀或额外训练。
3. **核心消融实验全剖析。** `primary-paper`。正文表 8 四列为像素 AUROC／PRO／F1-max／G4dn 单图毫秒。直接末层 patch 为 22.4／**2.3**／8.0／95.5±18.8，裁图重采样 tiling 为 77.9／57.5／25.5／1442.1±62.2，完整为 85.1／64.6／31.7／389.4±18.5。去整图为 82.0／63.0／29.5／378.6±20.2，去 mid 3² 为 84.0／61.6／30.5／190.7±13.9，去 small 2² 为 84.7／63.6／30.6／265.4±15.9，取消调和平均为 81.5／60.5／27.3／279.9±22.8。去 3² 的 PRO 损失更大（−3.0 pp 对 −1.0），且去除节省的观测时间更多（198.7 ms 对 124.0 ms）。两个去除行仍含整图分支，未给 2²-only、3²-only 的纯窗口结果。早先文本转录的 PRO 23.0 由正式 PDF 页和作者稿核正为 2.3。
4. **关键附录深挖。** `primary-paper`。补充表 8 同 ViT 的 PatchCore 用第 6/9 层和末层时，1／2／4 shot 图 AUROC 为 79.9→83.3／84.1→86.5／87.5→89.9，图级均偏末层；对应 pAUROC 为 91.8→92.3／93.5→93.1／94.7→94.0，像素方向随 shot 改变。正文表 6，参考 patch-only 在 1／2／4／8 shot pAUROC 94.5／94.8／95.4／95.8，加入窗参考后 95.1／95.7／96.3／96.6，再叠文本图分支为 95.2／96.0／96.2／96.5，4 和 8 shot 各降 0.1 pp。补充表 9 中 ViT-B/16 224² 到 B/16+ 240² 同时增宽视觉、文本塔，无法只归因分辨率。非方 VisA 图预处理还可能产生宽边滑动多个瓦片，彼此至少 20% 重叠，表 8 未给任意宽高下的最坏耗时。补充 p.6 图 11 的漏检包括错位轴、缺标签文字和 PCB 缺件等逻辑异常，也有地毯、木纹、胶囊及通心粉的小缺陷；允许的划痕和设计孔可触发假阳。作者提出更局部特征可改善微缺陷，图 11 自身只显示失败。
5. **真实方法价值。** `workspace-inference`。数据支持同一输入采样下可组合的局部上下文窗口，以及文本对齐的区域表示对稠密定位的价值。直接末层 patch、裁图和掩窗还改变注意力可见上下文、CLS 接口和聚合，三者的总差额不能分派给某一成分。表 4 的 zero-shot pAUROC 85.1 而 F1-max 31.7，排序提升仍留下工作点质量问题。
6. **对本方向的启示。** `workspace-inference`。为小 Qwen 构造末层同格的全局＋局部上下文空间对照；固定分支输出槽数及投影，让 DCT/空间残差面对同等强的对手。对仪表边缘保留非方输入的可见范围，记录每图视觉前向次数和聚合时延，按所需误报工作点另报定位指标。

<a id="paper-23"></a>

### 23 · AnomalyCLIP · Object-agnostic Prompt Learning for Zero-shot Anomaly Detection

1. **身份与本轮实读范围。** Zhou 等，ICLR 2024 正式会议稿 PDF pp.3–9 §§3–4.3、pp.14、16–19 附录 A.1、C 与 D 的机制、组件移除、效率和局部损失消融。对读 arXiv:2310.18961v12（2026-01-01）的 §§3–4.3、附录 A/D，以及作者仓的 2025-04-13 原始差异和 Issue #64。会议版及修订版的数字应各带版本。[会议稿](https://proceedings.iclr.cc/paper_files/paper/2024/file/d7b50b8ac2c781a12f26155f48310d8d-Paper-Conference.pdf#page=8) · [OpenReview 录用稿原页](https://openreview.net/notes/edits/attachment?id=HM1Swt7ABY&name=pdf#page=14) · [arXiv v12](https://arxiv.org/html/2310.18961v12) · [Issue #64](https://github.com/zqhang/AnomalyCLIP/issues/64)
2. **核心方法精确拆解。** `primary-paper`。冻结 CLIP ViT-L/14@336，测试/训练图缩至 518²，patch 步幅 14，37² 个位置。会议附 A.1 给定第 6/12/18/24 层，DPAM 从第 6 层起使用同源向量的注意力，V–V 用 $\mathrm{softmax}(VV^\top/\sqrt d)V$ 以提高局部相关性。正常/异常的对象无关文本嵌入经相似度、归一化形成两类图；会议版按层将局部概率图相加、上采样，测试再高斯平滑（σ=4）。只优化文本 prompt 参数，采用全图分类损失＋带掩码的局部 focal 和 Dice，会议局部权重 $\lambda=1$。MVTec AD 评估时以 VisA 含异常图和掩码数据作辅助训练，评 VisA 则用 MVTec AD，目标零样本仍有源域监督，无语言槽。
3. **核心消融实验全剖析。** `primary-paper`。正式表 4 递加 Base／DPAM T1／对象无关模板 T2／文本可学习 token T3／视觉多层 T4。在 MVTec AD 像素 AUROC／PRO 依次 46.8/15.4、68.4/47.4、89.5/81.2、90.0/81.1、91.1/81.4，图 AUROC 66.3、66.3、90.8、91.0、91.5；VisA 像素 47.9/17.1、54.8/32.7、95.0/85.3、95.2/86.0、95.5/87.0。各递加差额只对表内前置组合成立，没有单层逐项与等开销扫描。会议附 D、p.17 表 7 从完整组合移去模块，去 DPAM 时 MVTec 像素 AUROC 91.1→87.9、图 91.5→80.7，补足表 4 在另一起点的图级无变化。p.19 表 10 的 Q–Q/K–K/V–V 集成将 MVTec 像素 91.1/81.4 提至 91.2/83.3，加入 Q–K 后变成 90.7/80.5；图 AUROC 则顺序 91.5→91.4→90.8。表 11 固定全局监督，不加两局部损失、仅 Dice、仅 focal、两者齐用的 MVTec 像素 AUROC 为 80.3／87.2／90.6／91.1，说明训练目标也足以移动指标。表 8 同 3090 上 DPAM 的有无为 8.92/10.21 FPS 和 13.71/12.98 分钟每 epoch，性能列评 VisA、训练在 MVTec；没有隔离 T4 的耗时。
4. **关键附录与代码修复。** `primary-paper`/官方代码。2025-04-13 `2a7c886f5c86656705fc282a2afb12e1588658bf` 将 `AnomalyCLIP_lib/AnomalyCLIP.py` 的 `ori_CLIP_with_patch_forward`、`AnomalyCLIP_forward` 缓存层张量改为 `.clone()`，修复同一存储反复引用。随后同日 `cc0cfbad08ab76e881bc7e1dcfbc3f91e252fb0c` 在 `test.sh` 让 MVTec、VisA 从 `6 12 18 24` 改成 `24`，`76b83e113d145ce905ace24d73f17543625d2d3c` 的 `train.py::train` 增设局部损失乘 4。v12 附 A.1 明载取顶层、λ=4，§4.3 用只有 T1/T2/T3 的递加表，T3 已达原完整成绩。README 的整体成绩不变与修订版数字相符。公开材料未给用修复后的不同中间层张量、相同损失和权重重跑 T4 的对照；原会议实验究竟受旧实现影响到何种程度仍无可独立追溯结果。[修复](https://github.com/zqhang/AnomalyCLIP/commit/2a7c886f5c86656705fc282a2afb12e1588658bf) · [测试脚本差异](https://github.com/zqhang/AnomalyCLIP/commit/cc0cfbad08ab76e881bc7e1dcfbc3f91e252fb0c) · [训练损失差异](https://github.com/zqhang/AnomalyCLIP/commit/76b83e113d145ce905ace24d73f17543625d2d3c)
5. **真实方法价值。** `workspace-inference`。原会议报告可描述原 T4 数字，当前可直接采用的结果是顶层修订方案可达到所报分数，先前多层增益的因果归属悬置。对象无关文本和区域判别接口的证据仍可用于固定任务头设计。
6. **对本方向的启示。** `workspace-inference`。跨层 hook 需要保存独立张量，先逐层查 shape、地址、数值范数、相同输入的层间差异和概率图差异，再锁定损失权重训练。仅证明四个网格相同并不足以证明四组视觉语义进入接口。

<a id="paper-24"></a>

### 24 · DialBench · Towards Accurate Reading Recognition of Pointer Meter using Large Foundation Models

1. **身份与本轮实读范围。** Wang 等，arXiv:2511.21982v1（2025-11-26 作者预印本，未找到已正式出版的记录）。原 PDF pp.3–9 §§3–5.7，读图 3–5、式 1–9、表 1–7，论文在 p.9 起入参考文献并于 p.10 结束，目录无独立附录。RPM-10K 为作者数据。[预印本 PDF](https://arxiv.org/pdf/2511.21982v1#page=5) · [消融和失败分析](https://arxiv.org/html/2511.21982v1#S5)
2. **核心方法精确拆解。** `primary-paper`。输入 224²，KFM 取早/中/晚同为 256×1408，按 16² 格推得位置间距 14 px，具体层号未在 §4 或 §5.2 给出。三层在通道维拼为 256×4224；六类模板串为 1536×4224，作 cross-attention 查询，当前图特征作键值，结果残差加回模板。随后 MoE 以 gate 路由场景特征，Q-Former 产出跨模态查询，语言标签直接监督读数，式 8–9 以端到端交叉熵表述。最终视觉/查询槽数与模块独立参数/冻结范围未在该方法节完整列出。数据 10,730 张，§3.1 声称仪表实例分组隔离、典型 81%/19%；同型号或新产线并不等同于论文措辞的实例划分。
3. **核心消融实验全剖析。** `primary-paper`。表 5 顺序为 1% 量程归一误差命中率／Accθ／平均 Ref／平均 Rel，基线 51.2/60.0/.114/.925，MoE-only 55.4/63.4/.079/.469，KFM-only 58.3/68.0/.056/.378，完整 62.4/70.9/.063/.535。加 MoE 到 KFM 得 +4.1/+2.9 pp，平均误差却增加 .007/.157。Ref 的分母是读数范围，Rel 的分母是真值，接近零时权重异常大，论文未给出零真值处理；Accε 只计 Ref≤.01 的比例。更多样本跨过阈值与其余误差变大可以并存，表中无逐例分布或配对可证具体原因。Accθ 在 §5.1 写作 angular error 并标 `(rel)`、阈值 <.05，缺少独立的角度/弧度公式，保留原名。正文宣称删除任一模块四列都下降与表 5 不符。表 6 对 4/8 模板得到 60.3/68.2/.055/.486 与 58.7/65.1/.068/.368，对 6/10 专家得到 57.4/65.3/.074/.574 与 59.2/67.2/.062/.545，完整六模板八专家的两准确率最高，两个平均误差均各有更低的变体。
4. **实现、耗时与失败案例。** `primary-paper`。表 7 A800 单卡 batch 1，基线／MoE-only／KFM-only／完整为 7.9／8.6／8.0／8.7B，605.6／656.3／580.1／688.0 ms；完整比基线多 82.4 ms（约 13.6%），KFM-only 比基线快 25.5 ms，表中没有预填充、模板缓存、视觉塔和输出长度拆账，四行不能当模块可加时延。表 2 六表型 KFM 的 1% 命中绝对提升在 +3.5 至 +13.8 pp；表 3 MoE 对高曝光 +9.1 pp，却令遮挡 69.4→61.1、Accθ 72.2→61.1，并令镜面污染 Accθ 67.2→64.7。§5.7 指出对未见表盘泛化差，增加 CoT 后语言损失下降却降低读数精度，作者未量化该退化。
5. **真实方法价值。** `workspace-inference`。固定 224² 时 KFM 的系统增益有直接对照，内部早中晚层拼接、模板注意力和物理先验仍纠缠。原文未比较相同 4224 维、相同模板与监督的末层重复投影。结合遮挡和平均误差反例，结果支持局部刻度结构利用，尚不能归为早层收益或高频收益。
6. **对本方向的启示。** `workspace-inference`。先锁同格、同投影和同读数监督，交叉切换早层来源和频率分解。用相同表型/实例对手，按未见表型、细针遮挡、镜面和接近零真值分别报告有效返回率、1% 量程命中、单位 MAE 和量程误差高分位。保留结构化针角/刻度读数对照，判断漏掉的是几何还是读数映射。

<a id="paper-25a"></a>

### 25a · WDAM · Improving Anomaly Detection with Foundation-Model Synthesis and Wavelet-Domain Attention

1. **身份与本轮实读范围。** Wu 等，正式发表为 *Neural Networks* 200 (2026), 108859，本次技术数字固定在作者预印本 arXiv:2603.02964v1 PDF pp.2、5–11，读图 2/4–7、§§3.2–3.3、4.1–4.5、5、表 1/3–10。该 12 页稿 p.11 已进入参考文献，无独立附录。正式出版页确认身份，正文数字以作者 v1 为准。[期刊](https://doi.org/10.1016/j.neunet.2026.108859) · [作者稿 p.5](https://arxiv.org/pdf/2603.02964v1#page=5) · [消融 pp.9–10](https://arxiv.org/pdf/2603.02964v1#page=9)
2. **核心方法精确拆解。** `primary-paper`。固定 Haar 卷积将 $C\times H\times W$ 变成四路 $C\times H/2\times W/2$，连接为 $4C\times H/2\times W/2$。按子带池化空间及通道，用均值/最大值的两路共享 MLP 输出相加得到四个自适应权重，广播乘回四带，再以固定转置卷积 iDWT 重建。WideResNet50-2 的 CutPaste 变体在 stage 1 的三个 bottleneck 内将重建与恒等支路相加，后续步幅不变。DRAEM 在其前 3 个 block 后集成；PatchCore 变体的作者集成路径采用 256²、标准 WRN50-2 与带 WDAM 的微调分支。DWT 保留四带并重建回原格，使用的是保分辨率残差增强，无语言槽。
3. **核心消融实验全剖析。** `primary-paper`。表 7 三列为图/像素 AUROC 与 PRO。MVTec AD 的 CutPaste 依次为无模块 93.23/82.34/57.51、FMAS(+FM) 96.54/86.88/67.69、仅 WDAM 96.20/84.91/66.35、两者 98.00/88.28/72.04；VisA 同序 90.68/89.68/65.65、93.86/93.37/75.82、90.21/91.74/71.42、95.29/91.33/72.22。VisA 两者联合比仅 FMAS 图级 +1.43 pp、像素 −2.04 pp、PRO −3.60 pp。表 8 固定 FMAS 起点的 0／1／1+2／1+2+3／1+2+3+4 层插入依次为 96.54/86.88/67.69、98.00/88.28/72.04、97.92/87.99/71.70、97.39/87.92/72.09、97.45/87.70/71.60；图、像素均以只插 stage 1 最优，PRO 略偏 stage 1–3。§4.4 写的 97.3% PRO 与表 8 冲突，按表取 72.04%。表 6 常规 PatchCore 99.1/98.1/97.4、原三骨干 ensemble 99.5/98.2/97.6、作者改配后的 final 99.0/98.3/97.7。相对原 ensemble 图下降 0.5 pp、像素与 PRO 各升 0.1 pp，这一差额还包含输入 320→256、骨干组合及微调变化，不能独立归给小波。
4. **实现、隐藏成本和失败。** `primary-paper`。§4.2 使用 RTX A6000，表 9 WRN50-2 与 WDAM 为 67.40→67.59 MB、29.92→29.94 GFLOPs、5.71→7.35 ms，耗时增加约 28.7%，是该骨干设置的口径。表 10 是逐类、逐 bottleneck 样本平均注意权重，例如 bottle 的 LL 为 0/0/1、LH 为 1/1/1、HL 为 1/1/0；transistor 的 LL、HL 都是 1/1/1；screw 的 LH、HL 全零而 HH 为 0/1/0。零权重仍有恒等支路。权重差异可解释调制选择，原文没有逐带独立替换、等开销空间注意力或固定权重控制组。图 6–7 的定性图展示部分背景伪响应被压制，§5 承认合成视觉逼真不保证实际物理真实性。
5. **真实方法价值。** `workspace-inference`。在相同 CutPaste 基线上，WDAM 的单开关行提供可解释的系统对照，收益随数据集与评价级别变化。正文证据支持早 stage 插入的 H×W 保持型变换，不能把恢复到原格的结果解释为更细采样或缩短 token，也不能证明 Haar 优于等参数的空间残差。
6. **对本方向的启示。** `workspace-inference`。把“4 带调制＋iDWT、回原格、同样再压槽”作为频域增强控制，等配空间零均值残差和固定带权对照。四路均固定采样、位置和训练曝光，另记实测耗时。避免将大幅提高重建热图的视觉强度当成工业图级收益。

<a id="paper-25b"></a>

### 25b · WE-PaDiM · Wavelet-Enhanced PaDiM for Industrial Anomaly Detection

1. **身份与本轮实读范围。** Gardner、Dhiren、Min、Ahn，*IEEE Access* 14（2026），印刷 pp.37702–37718，DOI `10.1109/ACCESS.2026.3669882`，读作者公开刊版可检索正文 §§III–V、附录 A–C 表 9–12 的表题、选优标准和正文定量解读，并核作者官方发布页的固定/上限工作点。另通读三作者预印本 arXiv:2508.16034v1 PDF §§3–5、附 A/B 表 4–5。刊版附表若未见独立单元格，保留刊版正文可核数字和 v1 独立结果，不能用 v1 的逐类值填作刊版。[刊版 DOI](https://doi.org/10.1109/ACCESS.2026.3669882) · [作者公开刊版](https://www.researchgate.net/publication/401534779_Wavelet-Enhanced_PaDiM_for_Industrial_Anomaly_Detection) · [预印本](https://arxiv.org/pdf/2508.16034v1#page=5) · [作者代码](https://github.com/BioHPC/WE-PaDiM)
2. **核心方法精确拆解。** `primary-paper`。固定 ImageNet CNN，各层先逐通道做 2D DWT，从 LL/LH/HL/HH 中按配置选择子集并空间对齐，沿通道合并供逐位置高斯估计。ResNet18 的早中晚 residual stage 在常见 224² 输入时按 stride 4/8/16 得 56²/28²/14²，而一级 Haar 理想偶数格分别 28²/14²/7²，然后将选择的带上采样对齐，具体输出受边界填充和所选骨干影响。像素分值为 $\sqrt{(z-\mu)^\top(\Sigma+\epsilon I)^{-1}(z-\mu)}$，再上采样、高斯平滑，取图中最高分作图级预测。拟合只用正常样本，无语言槽和 CNN 反传。一组配置的波型、级数及子带规则共用于骨干所选层，各视觉层与各子带独立交叉选优仍留作后续工作。
3. **核心消融实验全剖析。** `primary-paper`。刊版表 2–5 与附表 9–12 区分固定单配置和按类别最优的上限。刊版 §IV-D.1（印 37709–37710）列出两种目标下的逐类宏平均。MVTec AD 15 类的图级优化 `(图/像素 AUROC)` 为 99.32/92.52，像素优化为 97.50/96.65；VisA 12 类的图级优化为 93.59/76.85，像素优化为 91.18/96.43。选优在完整 test split 上逐类取最大并等权宏平均，副指标也从同一主指标选出的配置读出。刊版两数据集的固定像素工作点都为 Haar/1/LL。刊版 §IV-J 给 MVTec AD 的 ResNet18 像素最优均值 .9663，作者仓 README 的 MVTec 同名固定像素工况则写 97.52/96.65，保留为轻微口径差。MVTec AD 固定图部用 EfficientNet-b1、98.43（README 的配对像素 89.41），VisA 固定图级用 EfficientNet-b6、92.43（配对像素 63.64）。版间变化明显，v1 MVTec AD 的图优 99.32/83.83，像素优 95.55/92.10；v1 固定像素最优 ResNet18 是 Haar/1/HH+LH+LL，90.77% Pixel AUC，固定图级最优 EfficientNet-b6 则 Haar/1/LL、98.84% Image AUC。配置在 v1 偏好多细节带的结果不可移作刊版。
4. **关键附录深挖。** `primary-paper`。v1 附 A/B PDF p.14 表 4–5 逐类表含并列最优配置，参数集合有省略号，不能误读为每项组合均达首行两分。同表可确定的相对冲突包括 screw（图优 Eff-b5 Haar/2/HL+LL 为 95.53/92.17，像素优 ResNet18 Haar/1/LH+LL 为 84.69/98.53）、capsule（Eff-b6 Haar/1/HL 为 98.52/93.15，ResNet18 Haar/1/四带为 87.32/95.74）、tile（Eff-b1 Sym4/1/HH 为 99.93/70.30，ResNet18 Haar/1/LL 为 98.99/85.44）。刊版 p.37715 报 screw 像素最优 97.14% 并指向 p.37717 附表 10，出版结论为逐类像素配置也多偏 LL，VisA 存在少量例外。§IV-E 的公平化对照表 6 只给图 AUROC。§IV-F 表 7 的 DGX Spark、batch 1 吞吐中，PaDiM 100 维 173.8 FPS、550 维 43.9 FPS、WE-PaDiM LL 配置约 424 维 56.0 FPS，文中测 DWT <1 ms；效果与维数及算子一起变动。固定多带会增加统计向量维数，单位置协方差内存按 $D^2$ 增长。公开出版文字未提供“同预算固定层源下，仅切换空间基/小波基”的完整对照。

   v1 表 4–5 的 15 类最优方向并列如下。两组选出的分数都按图 AUROC／像素 AUROC 排列，单位 %；`…` 表示原表还列有其他并列最优的带。

   | MVTec AD 类别 | 图级选优的子带与成对 AUROC | 像素选优的子带与成对 AUROC |
   | --- | --- | --- |
   | bottle | HH+LL、LL、…　100/93.93 | 四带　100/93.93 |
   | cable | LL　99.48/80.46 | LH+LL　90.76/94.69 |
   | capsule | HL　98.52/93.15 | 四带　87.32/95.74 |
   | carpet | HL、HH+HL、…　100/93.93 | HH+LL　100/93.93 |
   | grid | HL、HL+LH+LL　99.00/80.13 | LH+LL　90.06/93.47 |
   | hazelnut | LH+LL、LL、…　100/92.71 | HH+HL+LL　97.68/95.41 |
   | leather | LH、LL、…　100/96.28 | HH+LL　100/96.28 |
   | metal_nut | HH+LL、四带、…　99.90/87.78 | HH+LH+LL　99.56/90.95 |
   | pill | LL　98.04/82.73 | LL　97.14/92.39 |
   | screw | HL+LL　95.53/92.17 | LH+LL　84.69/98.53 |
   | tile | HH　99.93/70.30 | LL　98.99/85.44 |
   | toothbrush | HL+LH、LL、…　100/93.62 | HL+LH　96.11/94.05 |
   | transistor | LH+LL、HH+HL+LL、…　100/74.07 | HL+LH+LL　99.50/79.61 |
   | wood | 四带、…　99.82/85.38 | HH+LH+LL　99.65/86.19 |
   | zipper | LL　99.55/70.47 | HH+LH+LL　90.34/90.96 |

5. **真实方法价值。** `workspace-inference`。这项工作确立了工业任务中先逐层做 DWT、再跨层拼子带的直接先例。刊版固定像素最优为低频以及版本间排序改变，足以反驳“微缺陷定位必用高频”的预设。由于配置选择含 test 集信息，按类高分应用于解释敏感性和上限，不应当作同一部署策略的实测。
6. **对本方向的启示。** `workspace-inference`。可用冻结骨干、同层源和同格的 LL-only、等秩方向支路、等宽空间残差做候选，再在独立 dev 选择同时锁定权重、平滑和阈值。按缺陷类型与图/像素任务同时交付配对结果，保留同一应用配置的另一指标，避免并列展示各自最优而误成一个工作点。

<a id="paper-26a"></a>

### 26a · FO-PaDiM · Feature Configuration Optimization of PaDiM for Industrial Anomaly Detection

1. **身份与本轮实读范围。** Zhao 等，*Biomimetics* 11(11), 776（2026-10-26），正式 PDF pp.3–13 §§3–7、表 1–5、图 1–7，p.13 后是来源与参考文献，未列额外方法附录。本次对照表 2/3 的类别级格子与 §§5.5、6.5 的叙述。[正式全文](https://www.mdpi.com/2313-7673/11/11/776) · [正式 PDF](https://www.mdpi.com/2313-7673/11/11/776/pdf)
2. **核心方法精确拆解。** `primary-paper`。固定 torchvision ResNet18 ImageNet V1，论文程序实测 224² 下 stage 1/2/3 为 64×56² /128×28² /256×14²（stride 4/8/16）。选早中晚的 7 个非空组合，逐层最近邻重采样到选中层最细格并拼接，按类和配置得确定性随机种子保留 32 或 64 通道，形成每类 14 个、总计 112 个 dev 组合；统计头保持 PaDiM 各位置高斯及 Mahalanobis。按 seed 42 将原训练正常图分 80% 拟合／20% dev，在 dev 正常图上合成四类缺陷、每张三种生成变体，锁定配置和 F1 阈值后才用同 80% 正常拟合、官方真实异常 test 评估，无语言槽。
3. **核心消融实验全剖析。** `primary-paper`。表 2 锁定的 stage/通道为 bottle 2/64、cable 2/64、hazelnut 3/64、metal_nut 1/64、pill 3/64、screw 3/64、capsule 1+3/32、transistor 2+3/32。**单层占 6/8，三层占 0/8。** §5.1 给出单类 14 个候选的 Scheme A 分数典型跨度小于 0.06。Scheme A 按图 AUROC/F1 和像素 AUROC/F1 权重 .25/.25/.30/.20，表 5 换四组权重时完整配置、层组合、通道数分别有 4/8、5/8、7/8 不动。§§5.5、6.5 另外宣称 Scheme A 有 7/8 选 64，表 2 实际 6/8；以逐行表 2 锁定值为准，7/8 保留给跨权重通道数稳定口径。两组多层同时选了 32 维，不可把“6/8”视为等通道、等格的同预算层对照。
4. **额外对照、成本与失败。** `primary-paper`。表 3 锁定真实 test 的图 AUROC/F1、像素 AUROC/F1 均值 .8676/.8079/.9644/.4582。表 4 原 PaDiM 为 .8829/.8176/.9676/.4047，在同协议中 FO 提高像素 F1 .0535，其余三列略降；PatchCore 为 .9772/.8805/.9789/.4493，FO 只高像素 F1 .0089。§5.6 和图 7 在四类换 WRN50-2、固定 64 通道重做七组开发对照，最佳组合仍随类改变，未给全类跨骨干复验。screw 像素 AUROC .9593 但冻结工作点像素 F1 .1236，cable 为 .9480/.2726。论文指出像素不平衡、真缺陷尺寸与合成 dev 阈值转移未充分；未给等算量的运行时或显存分项。
5. **真实方法价值。** `workspace-inference`。直接证据是预先选优后六类锁定单层、两类锁定多层，能排除“三层通用最优”的设定。更深层单独仍可胜出，因而也排除“总该选最早层”的规则。阈值与图级指标上的结果依赖选择目标、类别和合成 dev 对真实数据的覆盖。
6. **对本方向的启示。** `workspace-inference`。四个 2×2 主臂的通道、对齐格和语言槽均先锁定，小类别/表型先把错误按视觉层来源与频率分开记。若必须自适应，开发数据按件号隔离后预登记门控，再在真实缺陷与未见表型固定运行一次。按低误报工作点同时报像素排序与二值定位。

<a id="paper-26b"></a>

### 26b · MVTec AD 2 · The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection

1. **身份与本轮实读范围。** Heckler-Kram 等，*IJCV* 134, 175（2026-03-09）正式 PDF，读 pp.5–6 §§3.1–3.2、pp.9–14 §§4.1–4.4、5–6、图 4–6、表 7–9、附录 B pp.15–17 表 10–15 和随后阈值/单多类对照，以及附 C 中 Rice、Fabric 小样例与 pp.29–30 基础模型失败的解释。页码为文章自身 PDF 编号。[正式 PDF](https://link.springer.com/content/pdf/10.1007/s11263-026-02743-0.pdf#page=12) · [正文附 B](https://link.springer.com/content/pdf/10.1007/s11263-026-02743-0.pdf#page=15)
2. **核心方法精确拆解。** `primary-paper`。本篇是八场景异常数据、评测与半分辨率实验，未提出待缩槽的编码塔。训练、验证均为正常图。TESTpub 小集有图和掩码；TESTpriv 标签由服务器保管，照明同训练；TESTpriv,mix 取同场景、含已见/未见照明随机组合。§4.1.4 的 PatchCore 为 WideResNet-101 / ResNeXt-101 / DenseNet-201 三骨干 ensemble、384 维聚合嵌入，论文写 coreset `0.01%` 并关闭中心裁切，评测稿未给每档实际查询格或保留条数，不能把固定保留比例当固定记忆库绝对大小。式 1 对真实缺陷每个连通域算召回，再按区域等权平均。AU-PRO@0.05 将该曲线按像素假阳率只积分到 0.05，并按上限归一化；不是像素 AUROC 或阈值 F1。
3. **核心消融实验全剖析。** `primary-paper`。表 7/11/12 随 256²→512²→原图宽高各半，PatchCore 八类宏均 AU-PRO@0.05 在 TESTpriv 为 28.8→41.9→62.3%，TESTpriv,mix 为 26.0→35.8→52.6%。512² 才是相对 256² 的每边 2 倍，原图半宽高视类而变，Rice 原图 2448×2048，最后实际 1224×1024。常光 Fabric 11.0→23.7→69.0、Sheet Metal 15.2→27.3→72.4、Can 4.7→8.4→12.8；Rice 在混合光却由 18.5→15.5→28.9。最高分辨率的私测/混光差扩大至 9.7 pp，采样收益与照明域偏移均可观察。表 8 下 PatchCore 256² 的像素 F1 仅 3.7/3.4，表 10 同尺寸采用宽松 0.30 截断时，同两集 AU-PRO 已为 53.8/50.8。工作点、曲线截断与图像采样三轴需要分别固定。
4. **关键附录深挖。** `primary-paper`。图 6（RTX 2080 Ti、仅 Rice）在最高输入 PatchCore 约 2 秒/图，INP-Former 约 400 ms；正文说明多个系统增分伴随耗时与显存数量级增加，不能外推八类的同一开销。附 B.2 用正常验证像素均值加 $k$ 倍标准差定阈值，最优 $k$ 随尺寸与类变化；§4.3 还记录 PatchCore 集成使用的全集归一化在全正常验证和异常混合 test 间失配。附 C 的基础 VLM 例有 Fabric 高类内变异、Walnuts 缺陷位置偏移与正常样本误报，原文未给匹配预算的跨层或频域消融。
5. **真实方法价值。** `workspace-inference`。相同名义模型扩展输入就有 33.5 pp 正常光宏均提升，采样密度是金字塔研究必须独立测量的变量。该对照也改变格数与计算、原始长宽比和实际记忆规模，尤其最高档不能把全部增益定量归因于某一个轴；它对“调层即能补回未采到的小缺陷”没有证据。
6. **对本方向的启示。** `workspace-inference`。先画单末层的尺寸—召回—时延曲线，并在同一输入和 LLM 槽预算做两轴比较。保留正常照明/混合光、边界与极小缺陷、按原图的像素宽和有效 stride 分组；只在 TESTpub 做诊断并保护私测标签。将局部定位和固定低误报工作点与最终 Qwen 语言回答分开评测。

<a id="cross-study"></a>

## 横向消融真相总表：收益究竟来自更细网格、更早层深还是频率分解？

下面按**可归因的改动**排对照。每行只在本行的模型、数据与计数位置内比较。最后一列为本课题的实验判断（`workspace-inference`）。

| 固定什么、改变什么 | 原表中最有判别力的结果 | 中度压缩的小 Qwen 应怎样使用这条证据 |
|---|---|---|
| 固定普通 ViT 的末层特征，改变检测头可读的网格 | ViTDet 的 ViT-L 从单末图的 51.2 框 AP 到末图生成金字塔的 54.6。四阶段同格特征接 FPN 为 54.4。[表 1、附 A.2](https://arxiv.org/pdf/2203.16527v2#page=8) | 先用同一末图上采样的多格接口。如果换成真正来自早层的格仍提高，才有额外来源的证据。 |
| 固定骨干与训练设置，检查来源与读出头的交互 | PANet 关闭自适应特征池化时，加自底向上路径令独立框头小目标 AP 24.2→23.3；打开该池化时为 25.4→25.7。前一对的 mask 小目标 AP 却由 18.6 升至 19.3。[表 3](https://arxiv.org/pdf/1803.01534v4#page=6) | 分别计选对位置、选对后读对、最终答对。某检测头的一次掉分只能限定该头与融合组合。 |
| 同格、同预算，比局部读出和附加层深 | TokenPacker 在 144 槽用末层邻域取回后，TextVQA 56.5；常用四层为 57.2，另一四层为 56.3。四层都取到了，层的组合仍会改变结果。[表 5、附表 A1](https://arxiv.org/pdf/2407.02392v2#page=14) | 同一邻域、同一训练、同样宽度，先给末层一个足够强的局部头，再比较增读中层。 |
| 固定注入位置，改变注入的内容 | 原始 DeepStack 重送已有视觉 token 与关闭旁路七项平均同为 49.1；改送高分邻点得 51.1。Qwen3-VL 报告的 DeepStack 开关则取同格多层，在内部 15B-A2B、预训练 200B token 的条件下均分 74.7→76.0。[DeepStack 表 6](https://arxiv.org/pdf/2406.04334v1#page=10) · [Qwen 表 12](https://arxiv.org/pdf/2511.21631v1#page=24) | 重送同值和重送同坐标异层值分列。两篇所称 DeepStack 的旁路来源不同，各自提供一种控制。 |
| 单独干预视觉入口，保持语言模型、坐标不动 | Qwen3-VL-2B 照片改色的选择性，主入口 0.414、后三入口 0.008。该指标衡量目标相对未改物体的变化。8B/32B 的清晰旁路对模糊条纹恢复量相差约 40 个百分点。[表 2、§5、附 F–G](https://arxiv.org/pdf/2611.25713v1#page=5) | 分测清晰主路时谁决定答案、主路退化时谁补回错误；再以短字符和真表盘验证，按模型尺寸报告。 |
| 固定语言槽或归一均分，单看文字任务和实测时间 | Braco 25 槽三种子均分 95.18±0.10，TokenPacker 为 94.24±0.13；主表 TextVQA 和视觉编码至 prefill 延迟分别为 52.3/41.03 ms 与 53.3/38.40 ms。FMVR 144 槽的 GQA 优于同预算 baseline，TextVQA 则低 1.8 分。[Braco 表 1](https://arxiv.org/pdf/2609.35232v2#page=7) · [附表 12](https://arxiv.org/pdf/2609.35232v2#page=25) · [FMVR 附表 11](https://arxiv.org/pdf/2603.11220v1#page=16) | 小槽综合成绩可用于选择强对手。20%–60% 区间重新画等槽质量和等时质量两条曲线，记录读错的内容。 |
| 固定检测任务，先看目标函数，再看选中的频带 | WE-PaDiM 正式版逐类优化的两组工况：以图级为目标得到图/像素 AUROC 99.32/92.52，以像素为目标得到 97.50/96.65。后者在 MVTec AD 采用 LL。[正式版 §IV-D.1、§IV-G、附表 9–10](https://doi.org/10.1109/ACCESS.2026.3669882) | 纯 LL、所选方向小波、同秩空间残差用同一槽预算。逐类择优与跨未见类的冻结配置分列。 |
| 固定异常检测系统，改变输入采样密度 | MVTec AD 2 的 PatchCore 在私有同光测试集以 256² 输入得 28.8 AU-PRO@0.05，原图半宽半高为 62.3。后一个尺寸随原图而变。图 6 的推理时间与显存只针对 Rice。[§4.3.3、附 B 表 11–12](https://link.springer.com/article/10.1007/s11263-026-02743-0) | 原像素同 ROI 对低清放大，记录每张图的真实采样数与塔耗时；固定零件误报率的召回单算。 |
| 同一读表系统，同时观察容差内命中和平均误差 | DialBench 从 KFM-only 到完整系统，1% 命中 58.3%→62.4%，平均参考误差 0.056→0.063。单个阈值附近的改善可以与平均误差变差并存。[表 5](https://arxiv.org/pdf/2511.21982v1#page=8) | 固定同批样件，记录逐例误差、翻转方向、容差曲线与尾部大错，保留无法解析的返回。 |

<a id="kb-notes"></a>

## MLLM 已入库页面增量增强建议

以下是给 MLLM 单写者的补充位置。本轮只在 VTC 写入。这些候选源已有唯一页，补充时沿用原 ID 和既有原件。S078 Wave-ViT、S079 Swin 已有来源页，本轮计划未将它们列为独立补读对象。

| 已有来源 | 值得添到现有哪一处 |
|---|---|
| S069 FPN、S071 ViTDet | 在“固定 proposals”和“先固定 plain ViT”段并列两种实验的受控边界：FPN 表 1 的锚数与表 2 的共用提议，ViTDet 表 1 四个来源/输出组合与附 A.2 的建图算子。 |
| S070 Laplacian Pyramid、S072 Mallat | 在精确重建段旁引 Do–Vetterli 的投影条件，区分用同一预测相加复原、临界采样正交基复原，以及直接抽掉方向后的误差。记录二维边界约定、整数移位带来的系数变化。 |
| S073 S²、S077 Cambrian-1 | S² 将固定源像素插值、原生大图、单尺度高分和多尺度拼接分列；Cambrian 在既有连接器表 4–6 之外补入表 3/附录 D 的视觉塔组合与训练条件。 |
| S074 TokenPacker、S075 Dense Connector、S083 MMFuser | TokenPacker 补表 5 的局部注入与多层边际，和表 A1 的完整换层对照。Dense Connector 在三种拼接旁并列 AnyRes 的输入成本。MMFuser 补 13B 不同文字指标的相反变化，保留原文可支持的原因边界。 |
| S076 DeepStack、S082 LLaVA-UHD | DeepStack 标清表 4 的视觉侧深度、图 3 的语言注入位置和表 6 的重复 token 对照。UHD 在既有双版本栏中对齐表 2–4 的成本单位、重采样与冻结策略，使同表号不再混读。 |
| S080 HRNet、S081 EfficientDet | HRNet 的输出头对照与跨主干延迟分栏，指出缺少哪一种配平实验。EfficientDet 并列拓扑、加权、归一化实现及多维缩放，各差值只对其同表受控行作解释。 |

[回到中文导读](READABLE-GUIDE.md) · [实验与停止条件](../designs/04-RESEARCH-OPPORTUNITIES.md) · [审查与纠错链](../history/versions/STATUS.md)
