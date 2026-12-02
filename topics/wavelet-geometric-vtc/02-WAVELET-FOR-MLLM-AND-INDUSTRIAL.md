# 中度压缩下，小波的空间支撑、子带选择与 Qwen 接口

2026-12-02 · Tier 1–2 · 面向单张工业图像。下文原文观察标为 `primary-paper`，官方接口标为 `official-code/doc`，公式推演、设计和判据标为 `workspace-inference`。架构和数据协议均为 `unverified`，未运行模型。文中的“槽”统一按每张图实际送入语言模型首层的视觉向量行数计算。

**最有判别力的问题是，在固定槽数和耗时下，沿裂纹保留局部方向响应、或给指针保留有符号的相位信息，能否改善定位。** 两类任务对信息的要求不同。裂纹可能受益于跨小位移仍稳定的方向能量，指针读数还依赖针尖落在哪一根刻度线上。两者都需要一条低频路径来保存物体、表盘中心及全局刻度关系。建议从已有特征上的短支撑变换做归因，再用较高分辨率的早层检验细节是否已被 patch 化损失。`workspace-inference`

## 支持和限制小波的四类证据

| 问题 | 已有证据 | 对本课题的判断 |
|---|---|---|
| 实现开销 | `primary-paper` WTConv，ECCV 2024，作者稿附录 C 表 9。RTX 3090、batch 64、50 个批次预热后计 300 个批次，Tiny 从 976.65 到 652.76 图/秒。该实现把 WT、卷积、IWT 串行调用。后来作者提供融合 Haar 实现，RTX A6000 上同一 WTConv 的 FP32、5×5 路径较旧实现约 2.9×（`official-code`）。[附录 C，v1 PDF p.20](https://arxiv.org/pdf/2407.05848v1#page=20) · [固定版本实现及测试条件](https://github.com/BGU-CS-VIL/WTConv/blob/4a84da2218924b3973de2235d641f2ecf969c346/fast_wtconv/README.md) | 算子融合与访存能改变排名。逐段计入 padding、分析、排序、gather、投影、语言 prefill 和生成。上述实验无法判定当前 GPU 上 CDF、DTCWT 与空间卷积的端到端次序。 |
| 滤波尺度 | `primary-paper` Do 与 Vetterli 的 Contourlet 图 13 展示系数、图 14 展示空间基函数；§VI 比较小波与 contourlet 两条变换路径，两条都用 9/7，后者的拉普拉斯金字塔后另串联 23/45 方向滤波器组，作者指出较长支撑在边缘附近产生更多显著系数。`official-doc` PyWavelets 给出边界延拓影响和有效层数判据。[TIP 2005 作者稿 §VI，PDF pp.12–13](https://minhdo.ece.illinois.edu/publications/contourlet_txform.pdf#page=12) · [DWT 接口 Notes](https://pywavelets.readthedocs.io/en/latest/ref/dwt-discrete-wavelet-transform.html) | 在小图上专门报告靠边目标占比、受延拓影响的系数占比及相位误差。振铃是截断或重建后的可观察现象，单凭支撑越界只能推断“读取了延拓值”。 |
| 学习式空间处理能替代多少 | `primary-paper` WTConv 表 8，同级数、5×5、同 2.04M depthwise 参数，Haar/db2/db3 的 ImageNet top-1 为 81.75/81.68/81.56。Braco 附录 F 说明统一低通块截取偏离 Haar 的树结构。CrackLIFT 则在分割骨干里学习 predict/update，保留高低两流并重建；正式表 10 固定 BFIM/WFAL 后，db2 对 Haar 提高 0.15 mIoU，db4 对 db2 再增 0.07，学习式 lifting 对 db4 再增 0.28 mIoU 和 0.49 BF-Score。[WTConv 表 8，PDF p.14](https://arxiv.org/pdf/2407.05848v1#page=14) · [Braco v1 附录 F，PDF p.16](https://arxiv.org/pdf/2609.35232v1#page=16) · [CrackLIFT 正式版 §§3.3、4.4](https://link.springer.com/article/10.1007/s44443-026-01379-x) | 可分离滤波器组可写成固定步幅卷积，保留四个 Haar 带后接无约束线性投影时，能把可逆基变换吸收入权重。归因应落在有限槽、结构约束、采样相位或小样本下的学习效率。未做跨年全会议分母统计，现有个案不足以估计顶会份额或确定“大算力改变作者选择”的因果关系。 |
| 工业任务还缺什么证据 | `primary-paper` WaLLoC 用 CDF 9/7 小波包。DocVQA 将解码图和下采样后回插图均送入 896² PaliGemma，分别得到 81.1 和 43.7 ANLS。分类实验另有直接读取压缩 latent 的分支。[DCC 2025 对应作者稿 v1 §§3.4、4.2，附录表 3](https://arxiv.org/html/2412.09405v1) | 这项对照支持整套编解码流程在该设置下比下采样后回插更好地保留读图线索；单一频带的贡献需分别干预。尚需在同一中小 Qwen、相同语言视觉槽数和训练暴露下，直接测针尖角度、读数误差和裂纹边界。先验能否提高少样本效率，可以改变训练源物件数并画配对学习曲线。 |

公开投稿可查到 WaveAttNet 的撤稿身份。对评审意见的使用取决于具体评论原文和可溯源版本，技术原因由论文原表、官方实现及本课题对照来检验。检索范围与排除项见 [Phase 1 审查](01A-AUDIT.md)。

## 三处插点与边界账

对单轴输入长度 $n$，假设每层低通和所选末端带的非零支撑均为 $L$、步幅为 2。第 $J$ 层单个系数在原坐标的理论支撑跨度为 $R_J=1+(L-1)(2^J-1)$。各层支撑不同时逐层累加 $1+\sum_{j=1}^J (L_j-1)2^{j-1}$。系数中心还取决于分析/合成方向、偶奇起点及库的滤波器填零。PyWavelets 的层数建议用声明长度 $L_{lib}$ 计算 $\max(0,\lfloor\log_2[n/(L_{lib}-1)]\rfloor)$，考察是否至少有一个系数免受边界影响。它与理论跨度回答不同问题。以下示例为 `workspace-inference`。[PyWavelets DWT Notes](https://pywavelets.readthedocs.io/en/latest/ref/dwt-discrete-wavelet-transform.html)

| 插点 | 同一滤波器的含义 | 信息第一次被丢弃的位置与计算后果 |
|---|---|---|
| 1024²–2048² 像素入口 | 两级 db4 的 $R_2=22$ 像素，长边界相对整图占比小。CDF 5/3 或 9/7 可按对称滤波中心放回原像素坐标；记录实际 tap、整数或浮点路径、延拓与抽样原点。高分图宜按全图滤波或带足量 halo 的 tile 做，tile 边缘也计入。 | 筛选系数、截宽投影或减少 patch 才会减载；全带重建到同分辨率还要运行完整视觉塔。若改变 patch 输入通道或以子带替换 RGB，原 patch embed 的输入分布会变，单列适配训练。 |
| ViT 早/中层 | 以 1024²、patch16 的规则网格为例，64² 上的两级 db4 跨 22 个 patch 中心，跨度覆盖约 352 个输入像素的 patch 区间。注意力可能已混入远处信息，此数只描述被抽取的网格位置。优先对 2D 原格按通道做变换，归还窗口或 patch merger 的真实排列。 | 仅用早层作一个旁路，后续塔仍付原成本。若提早实际删格，窗口、视觉位置编码与 merger 都要适配，节省仅发生在被改动的后续层；需与同位置的空间 stride/池化对照。 |
| ViT 末层 / merger 后 | 24² 上一级 / 两级的 Haar 跨 2/4 格，db4 跨 8/22 格，db6 跨 12/34 格；因此 db6 第二级每条轴必涉及边界。若 32²，34 格仍放不下。Qwen 稠密 ViT 沿深度通常维持同一 patch 网格，末层变小取决于原图尺寸、merger 与取点，不能仅由“末层”推断。 | 接口改动集中，语义向量可直接对齐原语言宽度；塔已经运行完毕。该插点适合验证特征选择和 LLM prefill。若细线位置在 patch 内已混叠，末层选带没有原像素证据可重建被混掉的部分。 |

在线性相位 FIR 的通带，对称或反对称系数使相位具有可校准的常群延迟。多级抽样、奇偶网格、筛掉子带、坐标取整和有限域延拓仍会改变峰位置。Haar 本身也有对称低通。DTCWT 的二维六方向与双树相位改善小位移下的模值稳定性，实系数总量约为输入的 4 倍；精确定位可保留实虚两路或另编码相位。只送幅值会使异相同幅的输入难以区分。Shearlet 的剪切方向数随尺度和实现而变；Scattering 的模与低通平均适合纹理统计，需检验空间平均尺度是否抹去针尖。Lifting 的分裂、预测和更新可按相反顺序精确恢复完整输入，高频舍弃、阈值化或低秩投影后的重建误差由实际选通决定。[双树教程，IEEE SPM 2005，图 15–17](https://www.math.ucdavis.edu/~saito/data/summer08/selesnick-baraniuk-kinsbury-cwt.pdf) · [Bruna & Mallat，图像散射](https://arxiv.org/abs/1203.1513) · [CrackLIFT §3.3 式 2–3](https://link.springer.com/article/10.1007/s44443-026-01379-x)

## 在 Qwen 中形成有位置的视觉槽

以下是可落到代码逐项检查的 `workspace-inference`。选 Qwen2.5-VL-3B 作为单视觉输出宿主，再将同一规则迁到 Qwen3-VL-2B 的 DeepStack。对每幅图按 processor 实际返回的 $t,h,w$ 记账。单图 $t=1$、merger 2×2 时原槽数 $N=(h/2)(w/2)$。$H\times W$ 表示 merger 后网格，patch 前后、batch padding 和文本特殊 token 分开登记。[3B 固定配置](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/config.json) · [2B 固定配置](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/config.json)

1. **粗槽与细槽。** 在恢复行列顺序的 $H\times W\times d$ 上分解两级；设两轴均能被 4 整除，采用输出各轴精确减半的有限域实现（如 periodization），锁定延拓与裁剪。每个 LL2 位置投影为一行，形成全图粗底。细节候选由一级和二级每个父位置的三带向量产生。每个位置・尺度先把其选中方向的带值投影到一个固定宽度向量，再由相同维度的评分器选出全图 top-k。所有方向合成一行时，需记选择前临时宽度；若逐方向各发行，每行占一个真实名额。DTCWT 须把实虚两分量及六方向的中间读写单列。对动态长宽，使用算子实际输出与有效域掩码，按真实候选容量分配，明确处理过小网格或不足的候选数。
2. **一张能数清的例子。** 对 $24^2=576$ 个 merger 后槽，LL2 有 36 个。一级和二级各有 144 和 36 个候选位置，合计 180。若每个父位置最多发一行，该方案最多发 $36+180=216$ 行（37.5%）。20% 预算可取 116 行（36 粗+80 细，实际 20.14%）。40% 的 231 行和 60% 的 346 行都超出该构型。要覆盖 20%–60%，可在每个一级/二级位置允许分别选择三方向、每个方向独占槽，理论细节候选 $3(144+36)=540$；也可选未压缩原格残差作额外候选。在同一预算扫描中固定候选定义，报告相同支持处重叠的槽数。例以 $\lceil rN\rceil$ 舍入，各臂使用同一取整规则。
3. **空间坐标。** 对级别 $j$ 的系数，保存原图号、帧、抽样相位、尺度/方向、原网格支撑与可靠性 mask。若已校准首系数中心 $c_{j,b}$，索引 $u$ 的原格中心是 $2^ju+c_{j,b}$；两轴分别算。跨边界或多方向合并时保留各带支撑。位置送入 M-RoPE 前选同一原格内最近的有效整数锚点，明示偶数支撑的半格取整、相同地址及多尺度碰撞。另以尺度、方向、亚格残差编码区分同地址的槽；复杂特征向量本身保留符号或相位。用单像素脉冲、四种 2×2 抽样相位、奇数长宽、非方图和真实裁边复核坐标。与“按压缩后序号重排坐标”、已知锚点与相同 metadata 的空间对照配对。
4. **语言接口。** 原生位置逻辑从矩形 `image_grid_thw` 重建稠密网格序列。对压缩行显式生成三轴 position IDs，使用输入图像对应的时间轴索引和原格空间锚点，按同一槽序同步视觉 embedding、占位符、attention mask 和每图长度。图文边界、后继文本位置和 generation 的 `rope_deltas` 按宿主实际逻辑重算。固定版本生成入口会重设 position IDs，须修改生成准备路径或显式提供压缩后的索引生成逻辑，测试首 token 与连续解码。Qwen3-VL 还要同步三条 DeepStack 旁路，复用主路选出的索引/尺度/权重，用各自特征计算同槽内容。预先把图当成 $1\times K$ 矩形将破坏跨行邻接关系。以上是接口设计，形状、精度与输出质量待实现验证。[Transformers 8cb5963，Qwen3VLModel.get_rope_index、Qwen3VLTextModel.forward、prepare_inputs_for_generation](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py) · [同版本 Qwen2.5 视觉窗口和 merger](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)

方向 1 的弹性配比可在整图预算 K 内调粗细行数，须报告每图实际 K 分布。方向 2 的局部选区可共享同一父块选择器，检验局部选区相同后是否仍需特定小波。方向 3 的金字塔可共用尺度锚点，替换小波分析/合成为学习式低通加空间残差。先固定这三者再比较 Haar、CDF 或 DTCWT；待跨基差异成立，再开放路由自由度。`workspace-inference`

## 工业切片与能推翻假设的结果

| 任务 | 输入、划分与指标 | 哪种结果会改变取舍 |
|---|---|---|
| 任意角度裂纹 | 在有像素真值的训练集，用掩码确定细线宽度、局部切线方向、边缘距离。按原物件/母图分组，旋转、平移与相邻切片均归同组。相同源图成对测角度分箱、1 像素相移、边框和反光/纹理负例。报告像素 IoU、指定容差（原像素单位）的边界 F1、细线召回、正常表面假阳性；VLM 问答仅对可由原标签派生并核对的问题计分。 | 若六方向模值仅在固定方向改善、旋转后劣化，只记录效应依赖朝向；再固定支撑、宽度和训练，分别干预方向标签与抗混叠滤波。若空间抗混叠池化重现平移改善，则保留它作为足够解释该观察的对照。若在深度、宽度、训练预算、真实延迟都匹配后，细线召回仍改善且边框假阳性可控，保留方向细带支路。 |
| 刻度盘指针 | 以轴心和针尖恢复方向，保留盘面零点、读数范围与单位。真实实体表/表盘模板独立留出，合成渲染的同模板、字体与背景归同组。按指针角、线宽、遮挡/反光、针尖距边框和透视切片；统计圆周最短角绝对误差、归一量程 MAE、读数容差命中率，透视校正与重复估计另行记账。量程非线性表需按已标定刻度映射。 | 若仅按模长选带提高检出却加大角误差，比较同锚点的实虚两路与单幅值。若对称 CDF 的优势随校准抽样相位消失，优先修接口。若相对学习式空间基只在少样本成立，按留出物件数界定适用规模。 |

`workspace-inference`。数据入口以发布者说明为准，例如 KolektorSDD2 的表面缺陷掩码、Howells 的合成及真实表盘。标签只审到相应发布范围，实例 ID、样本可读性、许可以及各切片有效样本数需在执行前逐一锁定。[KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/) · [Howells 等，CVPRW 2021 正式版，PDF pp.6–7](https://openaccess.thecvf.com/content/CVPR2021W/MAI/papers/Howells_Real-Time_Analogue_Gauge_Transcription_on_Mobile_Phone_CVPRW_2021_paper.pdf#page=6)

**最小归因次序。** 先做完整保带重建与坐标映射检查，含脉冲、单格移位和边界。固定宿主/插点/训练步数/监督/选择器与槽地址，以原始全格为质量参照，比较同预算的空间均值+学习式零均值细节、块 DCT、Haar、CDF 5/3；裂纹再加入一个六方向 DTCWT 组，仪表加入同地址的幅值/有相位组。比较等 K 及真实等延迟两种条件，计变换与选槽算子、视觉塔、prefill、生成长度、峰值显存与端到端时间。由同图成对计数错误→正确和正确→错误，置信区间按实体重采样。若最佳解析基始终落在学习式空间对照的质量—延迟曲线之下，则终止该插点的高阶基扩展。不同算子在相同 K 的实现代价与等延迟时实际 K 均保留。上述结果目前全部待测。
