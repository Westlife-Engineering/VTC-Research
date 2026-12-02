# Phase 2 独立审查 · 原始证据与可检验机制

2026-12-02，Tier 1–2。审核对象为 [论文深读](01B-WAVELET-DEEP-ABLATIONS.md)、[机理专题](02-WAVELET-FOR-MLLM-AND-INDUSTRIAL.md) 和 [全景表新增评语](01A-WAVELET-PANORAMA-AND-COMMUNITY.md)。以下计数按实际核到来源的卡数，一张卡可选一处或多处主张。本文核对引文与推演；GPU 和模型均未运行。

## 工业机会所依赖的证据

- **长短基的排名依赖协议。** TREWA 匿名稿 PDF p.8 表 5–7、中小 batch 限制，核到 1132/1049 FPS 与 CIFAR10 67.14/67.84 的列对应；同稿使用一维序列。WaveMix v5 PDF pp.19–20 表 13–14 核到表头的每 epoch 训练时间与小图基底；WTConv v1 PDF p.14 表 8 和 p.20 表 9 分别测深度卷积参数控制下的分类和整网吞吐，Haar/db2/db3 的 81.75/81.68/81.56 只属于前者。原作者 Fast WTConv 的 RTX A6000 CUDA 约 2.9× 以原 WTConv 实现为分母。[TREWA 投稿原版](https://openreview.net/pdf/7044f7bf8541b35865450a2b2fca0bd3a54881e2.pdf#page=8) · [WaveMix 表13](https://arxiv.org/pdf/2205.14375v5#page=19) · [WTConv 表8](https://arxiv.org/pdf/2407.05848v1#page=14) · [实现方吞吐定义](https://github.com/BGU-CS-VIL/WTConv/tree/main/fast_wtconv)
- **裂纹与仪表分开检验。** CrackLIFT 正式 PDF p.14 表 9–10 的 mIoU 从 80.60/80.75/80.82 至 81.10；PDF p.20 表 14 空间单流 79.48、8.72M，对比分支全模型 81.10、9.70M。UNet-DWTA PDF p.17 表4在 DeepCrack 的 scSE 3×3 行增加 DWTA 后 F1 从 85.91 到 85.44、耗时从 42 到 48 ms。连铸板原文 §5 表 1 的 Contourlet-KLPP 与 DNST-KLPP 准确率 93.55/95.16。WE-PaDiM v1 PDF p.12 表 3 图与像素级排序不同。Leon-Alcazar 等 WACV PDF p.8 表 3 真值指针占比 1.03%、类别 IoU 76.28%，支持单列细线评价。诸表均未直接测 Qwen 语言输入压缩后的仪表读数。[CrackLIFT 表10](https://link.springer.com/content/pdf/10.1007/s44443-026-01379-x.pdf#page=14) · [工业 DNST 表1](https://www.mdpi.com/2076-3417/9/21/4668) · [仪表表3](https://openaccess.thecvf.com/content/WACV2024/papers/Leon-Alcazar_Learning_to_Read_Analog_Gauges_from_Synthetic_Data_WACV_2024_paper.pdf#page=8)
- **保真、稀疏和时间的独立分母。** Braco 本地原件 p.16 附 F 明说公共低频方块与 Haar 树选择不同；WaLLoC v1 §4.2 在 DocVQA 中将两组图都送入 896² PaliGemma，解码器整体与插值的 81.1/43.7 ANLS 只检验两条系统路径。Learned Lifting 作者版 PDF p.10 表 II、p.12 表 III，9/7-9c-compact 的 35K、54² 支撑与 Tecnick-Cat1 的 −15.5% BD-rate 核到原行；码率与神经特征支撑独立记账。[Braco 附F](https://arxiv.org/pdf/2609.35232v2#page=16) · [WaLLoC §4.2](https://arxiv.org/html/2412.09405v1) · [Lifting 表III](https://arxiv.org/pdf/2402.18761#page=12)
- **解析机制。** Daubechies PDF p.72 表 1 给出 2N 抽头，CDF PDF p.58 表 6.1 给出成对构造。DTCWT PDF p.18 图 16 为二维实、虚与幅值，p.23 图 17 的三格移动是独立一维演示。Guo–Labate PDF p.6 定理 1.2 与 Curvelet 作者稿 p.7 定理 1.3 界约束平方近似误差及曲边类。FDCT PDF p.34 表2–3 在 512² 上 wrapping 与 USFFT 前向耗时 0.829820/2.487052 s；ShearLab 作者稿 p.32 讨论特定 CUDA 与图 13、17。lifting 1998 PDF p.18 表 1.1 是算术操作数（9/7：23 对 14），Bruna–Mallat PDF p.9 表2–3 是纹理散射统计。上述来源仅支持其变换、输入与实现条件。[双树图16](https://www.math.ucdavis.edu/~saito/data/summer08/selesnick-baraniuk-kinsbury-cwt.pdf#page=18) · [FDCT 表2–3](https://curvelet.org/papers/FDCT.pdf#page=34) · [剪切波定理1.2](https://www.math.uh.edu/~dlabate/shear_GL.pdf#page=6)
- **接口推演。** 独立算得 24² 网格的 LL2=36，一、二级细节父位置上限 144+36。若每处共用一槽，总数 216；方向独占时为 36+540。上取整的 116/231/346 槽成立。二级 db4 支撑 1+7×3=22，db6 为 34；PyWavelets 建议层数的判据是至少有一个系数不受延拓影响。固定版 Qwen3-VL `prepare_inputs_for_generation` 把 position_ids 设为 None，静态草案要求改生成入口并核对 decoder 续步，同地址的实/虚两分量不能额外隐收槽数。接口、延迟和质量属于待运行设计。[PyWavelets 建议层数](https://pywavelets.readthedocs.io/en/latest/ref/dwt-discrete-wavelet-transform.html) · [Qwen3-VL 固定实现](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)

## 补样与纠错链

逐卡回读按上述主张定重点组 D01、D08–09、D11–16、D20、D22–30。其余 D02–07、D10、D17–19、D21 共 11 张均查原文。抽查落点为 WaveZip v2 p.7 表3–4，Zhu/Soricut v1 p.9 表2，WaveCLIP v1 p.4 表2，WFS 正式版 p.7 表5，WaveCNet p.5 表1、p.7 表2，Wave-ViT p.13 图3，DAWN p.7 表3，WaveAttNet 表3–5、Re2IC 附 F 表10–11、FedSR 表3–4，以及 DiWa 表4。对图表易错的部分另查看原页渲染。Wave-ViT 的 DWT+IWT 行为 19.8M/4.3G/82.7 top-1，保留网格的复原与 LLM 输入行数分开。Cotter 与 Kingsbury p.4 表1，CIFAR10 的六档训练量中 WaveLeNet 全部低于 LeNet，少样本优势须另测。30 张卡均有六项字段，重点 19/19、其他 11/11 的「核查」指原表或机制定位及其关键判断，未逐字符复刻全部数据格。

| 原说法或缺项 | 回读结果与修订 | 状态 |
|---|---|---|
| 9/7 与 23/45 被描述成单滤波器的换基对照 | Do–Vetterli §VI PDF pp.12–14，小波与 contourlet 共享金字塔低频级的 9/7，contourlet 另外串 DFB 23/45。图13显示系数、图14比较基函数、图15–16才是非线性逼近。01A/02 已改写，D25 限于系统。 | verified |
| WaLLoC 单一频带归因、朝向切片直接归因为方向覆盖 | 02 已将归因归回整套 codec，对方向提出旋转与打乱干预，空间抗混叠替代解释独立验证。 | verified |
| D07 以页眉充作纸名；D09 尾作者；CrackLIFT 页码 | 对原 PDF 首页与印刷表头，已写正式题名、Freifeld、物理页 14/17/19/20。 | verified |
| FedSR 只呈五宿主表3，缺少模型开关 | 投稿表4确有 StableSR 的 AEM、HEM 与联合对照。D19 已补两数据集、七指标，并区分高频与幅值干预。 | verified |
| A1 时尚未取得评语正文 | 独立读取固定版 Prism 的四份 JSON、逐一核 forum/note 身份；TREWA 3、WaveAttNet 4、Re2IC 4、FedSR 4，共 15 份。快照均 Pending、无最终决定或元审。TREWA 的 single-batch 批统计限制同时见 PDF 讨论；WaveAttNet 转录提到算量、实测耗时等；Re2IC 的改动请求与后来可读 PDF 的 C3 仅换损失表分开记；FedSR 对伪纹理的评论与作者数表分列。 | verified，评语按 secondary-relay |

**结论。** 已对冻结的 D01–D30、跨论文表和机理专题回查。A2 的核心证据、抽样复核与纠错复查通过，可进入 Phase 3 静态准备。未逐页精读每一篇的所有附录，卡片对未读附件保留原状。跨版本评语时间、受控的 Qwen 工业质量与目标 GPU 速度仍分别是来源缺口和待测项。
