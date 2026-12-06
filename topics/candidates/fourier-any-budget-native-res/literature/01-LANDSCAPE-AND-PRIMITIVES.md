# 哪些能力已经有人做到

**结论。** 原生 Qwen 单权重切预算，已有用少量参数给原槽排序的完整系统。把频率调制与多预算放进同一个单图模型，FMVR 也已做过。值得追问的是，能否用同一套变换接口，在训练未见的预算和长宽比组合上保住可读的小字，并在相同训练投入下接近各预算专训。成败取决于它能否超过等槽池化、筛选和直接缩图。下文协议以每图进入语言模型的实际视觉槽为单位。

Fourier 提供了最合适的起点。它保留频谱左上角，再把系数逆变换成空间格。作者已经支持 Qwen2/2.5 长方图；Qwen2.5 公开权重只对应一个沿两轴取整的比例。Braco 把局部证据加回来，说明极低预算下给细节留槽可能值得，但还要决定哪些细节对问题有用。Foveated 的固定预算实验给出了反例，学会挑区域仍可能输给直接缩整张图。[Fourier v3, Tables 2–4](https://arxiv.org/pdf/2508.06038v3#page=9) · [Braco v2, Fig.5](https://arxiv.org/pdf/2609.35232v2#page=9) · [Foveated v2, Table 1](https://arxiv.org/pdf/2610.07729v2#page=7)

## 单图方法与相邻工作

访问日 2026-12-01。表内直接定位的论文事实为 `primary-paper`，继承笔记的行显式标 `secondary-relay`。最后一列的比较用途为 `workspace-inference`。阅读通常为 `partial`，范围限链接所列章节；代码默认 `unchecked`，资源默认 `unchecked`，执行全为 `not-run`，最近运行 `n/a`。作者训练 GPU·h 未给或本次未核到时不据卡数推算。首发预印本与会议版合并。

| 工作、版本与定位 | 算子、介入位置、条件与训练账 | 预算、质量证据及比较用途 |
| --- | --- | --- |
| **Fourier Compressor**，ECCV 2026，旧名 Fourier-VLM。以 [v3 pp.8–11 §§5.1–5.3](https://arxiv.org/pdf/2508.06038v3#page=9) 引页，[正式章印 284–300](https://doi.org/10.1007/978-3-032-37035-8_16)。 | LLaVA projector 前、Qwen merger 后；只依网格，正交 DCT→截矩形→小网格 iDCT。LLaVA 558k×1 训 projector，665k×2 训 projector 和 LLM LoRA；Qwen 600k×2 训 ViT、merger、LLM。 | LLaVA-7B 36/64/144/256 独立发布；各档从何初始化未明。Qwen2.5-3B Table 4 每图均值 553→236，作者表列 Avg. 71.1→72.6（该列聚合口径待核），TextVQA 77.6→76.1。一个轴比可产生多种 K；跨轴比共享权重的质量待测。 |
| **Braco**，NeurIPS 2026，Beyond Selection，[v2 pp.6–9、22–23, Tables 1/9, §J.5](https://arxiv.org/pdf/2609.35232v2#page=22)。 | LLaVA 的方形低频块→系数或 iDCT，与原特征的学习池化槽并列，内容依图。先训接口与 projector，再开放 LLM，ViT 冻结。比较表中每方法每预算专训。 | 576→16 的代表训练为 55.2 A100 GPU·h。9 槽全频域 89.8，4 个频域加 5 个空间槽为 93.2（各自 vanilla 归一的聚合分）。Table 1 中 16 槽 TextVQA，TokenPacker 53.4、Braco 51.9。Qwen 语言骨干实验单列。 |
| **M³**，Matryoshka Multimodal Models，ICLR 2025，[正式版 pp.4–7、10, Tables 2/4/11](https://proceedings.iclr.cc/paper_files/paper/2025/file/722fcbc1a6667f2075d75ea79a1b3552-Paper-Conference.pdf#page=7)。 | projector 附近空间池化，同图多个尺度有监督，指令数据再训一个 epoch。不同训练臂按开放模块分开。 | NeXT 的 9 **槽/图块**，DocVQA 专训 44.21、共享 43.52，MMBench 则 65.29、67.35。共享代价随任务变。 |
| **MQT-LLaVA**，Matryoshka Query Transformer for Large Vision-Language Models，NeurIPS 2024，[正式版 §§2.1、4.1/4.3](https://proceedings.neurips.cc/paper_files/paper/2024/file/59c147c7d4fdb732daea3064eab949bf-Paper-Conference.pdf#page=4) · [固定实现](https://github.com/gordonhu608/MQT-LLaVA/blob/92c35d063912fd5e21d64713b710dfb6bdbdf95a/llava/model/multimodal_projector/builder.py)。 | 学习查询前缀 cross-attend CLIP 空间格。先训查询模块，再连同 LLM 调整。 | 单一发布权重容许 1–256 个查询。预算决定槽数的完整先例，固定 LLaVA 宿主。资源与训练配方见[种子静态核查](../../../projects/fourier-backbone-landscape/designs/reproduction-playbook.md)（secondary-relay）。 |
| **FMVR**，Frequency-Modulated Visual Restoration for Matryoshka Large Multimodal Models，CVPR 2026 Findings，[作者 v1 pp.3–5、15–16, Tables 8/11](https://arxiv.org/pdf/2603.11220v1#page=15)。 | 多级池化格，AvgPool / MaxPool 分解和可学习增益；两阶段对齐/指令训练，包含语言端更新。LLaVA 训五个尺度。 | Qwen2.5-VL-7B 强制 1008²，1296→81 一个压缩点。LLaVA-7B 36 槽 Table 11，baseline/FMVR TextVQA 56.7/55.3；比较前需说明所用 baseline。 |
| **CAR**，Reducing Decoder Output Shift…，[预印本 v1 pp.8、24–26, §C.5](https://arxiv.org/pdf/2611.29489v1#page=25)。 | merger 后按覆盖/显著度选原槽，decoder 内补注意力，免梯度、选头需校准。Qwen3 主路与三路辅助特征用相同索引和原位置。 | Qwen3-VL-8B 在 22.2%/11.1% 保留率取得未剪 VQA 聚合的 92.5%/81.7%；grounding 另有预算。检验原生位置与覆盖。 |
| **PPE**，Positional Preservation Embedding，ICLR 2026，[正式版 pp.5–7、10, Tables 1/5](https://proceedings.iclr.cc/paper_files/paper/2026/file/6e73c39cc428c7d264d9820319f31e79-Paper-Conference.pdf#page=7)。 | 聚类器把多个源位置交给 RoPE 维段，可免训。 | Qwen2.5-VL-3B、55% reduction，Chat-UniVi 加 PPE 后 DocVQA 52.48→76.79。坐标本身足以影响结论，须作同算子位置对照。 |
| **Foveated Compression**，NeurIPS 2026 VLM4RWD workshop，[作者页](https://donghyun99.github.io/Foveated-Compression/) · [v2 pp.3–7, Table 1](https://arxiv.org/pdf/2610.07729v2#page=7)。 | 整图编码后用蒸馏 merger，读问题从九个区域选一块保原分辨率。 | selector 20.99% 槽下 OCRBench 58.4、宏均 69.61；缩图 19.82% 槽为 67.0、70.99。预算相近，前端像素与计算不同。 |
| **ViCO**，NeurIPS 2026，[作者 v2 pp.3–8, Fig.2/Table 3](https://arxiv.org/pdf/2510.12793v2#page=7)。 | InternVL3.5 图块经两档 projector，先训宿主，再训路由；问题无关、区域依图。 | DocVQA 91.3 dense、直接加路由 57.9、完整系统 90.8。为多尺度训练提供对照，单位是 tile。 |
| **Fre-Res**，Frequency-Residual Video Token Compression，[预印本 v2 pp.4–7、11、17](https://arxiv.org/pdf/2605.16366v2#page=7)。 | 视频稀疏原帧锚、对帧间残差沿时间做 1D-DCT，冻结宿主训练接口。Qwen2/3 视频实验。 | 不同视频长度和预算可用不同实例化。单图文字、二维嵌套和逐支路映射留给目标宿主实测。 |
| **RDTok**，Query-Independent Variable-Rate Visual Token Coding，[预印本 v1 pp.2–4](https://arxiv.org/pdf/2610.00204v1#page=2)。 | 对各 token 做变换编码，按失真分配整型 bit，问题无关。 | 各 token 保留。码长预算和进入 LLM 的槽数分别计。 |
| **VisionSelector**，End-to-End Learnable Visual Token Compression，ACM MM 2026，[v2 pp.3–7、17, Tables 1/4、Fig.4](https://arxiv.org/pdf/2510.16598v2#page=5)。 | 冻结 Qwen2.5-VL，只训 merger 后的 12.85M scorer，可微 top-k；固定 20% 训练、改变推理比例。按原分辨率处理，原槽排名。 | 7B、30/20/10% 三档 DocVQA 92.89/89.91/77.25（dense 94.33），OCRBench 809/770/646（838）。原生单权重轻适配最强直接反证之一。 |
| **Carry the Fine Print**，[预印本 v1 pp.4–7, Tables 3–5](https://arxiv.org/pdf/2611.25506v1#page=7)。 | 选择原格锚，将舍弃邻域证据和相对位置补入锚，冻结 OCR 宿主。 | Qwen2.5-VL 原尺度 50% 时其本身加补偿由 55.503 到 62.285，global scorer 达 65.136。Ovis 的同权重切档数据分列。全文转录与单图问答分开。 |
| **TokenPacker**（IJCV 2025）、**QueCC**（ICLR 2025）、**VisionZip**（CVPR 2025），三个对手按各自身份计数。[TokenPacker](https://arxiv.org/abs/2407.02392) · [QueCC 固定实现](https://github.com/locuslab/llava-token-compression/tree/bdedebdf8f4bf7a48c916357ec1dc5dc2720b606) · [VisionZip 正式版 pp.3–5、7，印 19794–19796、19798](https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.pdf#page=5)。 | 分别是粗格查询读取多层局部特征、问题条件压缩、免训显著槽加上下文合并。VisionZip ‡ 另训 projector。[静态资产和逐项配方](../../../projects/fourier-backbone-landscape/designs/reproduction-playbook.md)（secondary-relay）。 | TokenPacker/QueCC 在 Braco 同表预算重训才与该行协议匹配。VisionZip 对照用同宿主、同像素、同实际槽，问题条件臂另计每次重算成本。 |
| **CAPT**，Rescuing Your Pruning，[预印本 v1 pp.6–9, Tables 1/2](https://arxiv.org/pdf/2610.33688v1#page=8)。 | 在带剪枝的宿主上继续训练，有 dense 同数据续训控制。[既有核查](../../../archive/freq-spatial-hybrid-vtc/literature/LITERATURE.md)（secondary-relay）。 | 层内剪枝的层均保留率独立记账；其同数据控制可用于检验额外训练的贡献。 |

**筛查边界。** Projector Is All You Train 的输入为 3D 点云（screened），轻适配可作背景。Glance-ETD（Qwen3.5）在问题条件下低清浏览、局部重编码、再选原槽；全文的冻结 scorer 与同时蒸馏宿主两条线成本不同。检索和验收以截至 12 月 1 日实际可查的版本为准。[点云论文 v1](https://arxiv.org/abs/2608.19726v1) · [Glance-ETD v1 p.5 §3.5 与 Table 1](https://arxiv.org/pdf/2611.20006v1#page=5)

**代码核查。** Fourier 推理核心 `core-path-verified`，见固定版本的 `compress`、`compress_one_image`、`compress_visual_output` 和 `compressed_placeholder_count`。输入为 FP16/BF16、DCT 内部转 FP32；截频后的小网格 iDCT 直接转回输入 dtype。两轴分别取整，默认会改写下游网格；processor 补丁改类的 `__call__`。原生 Qwen3 固定实现的 `Qwen3VLTextModel._deepstack_process` 把对应行逐元素加到前几层语言隐状态。该路径与本课题改造的运行兼容性待验证。[Fourier 核心与集成模块](https://github.com/whyisverysmart/Fourier-Compressor/tree/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor) · [Transformers 4.57.3 固定源码](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L861)

**11 月的直接挑战者。** DiFiT（Distribution-Fidelity-guided Visual Token Pruning，预印本 2611.15069v1，`partial`）每个宿主训一个 scorer，冻结 Qwen2.5-VL-3B/7B，推理按原次序取 top-k；10/20/30% 为同一排名的严格嵌套集合。训练软 mask 保留全长，用 30% 的任务损失和三档的辅助监督。7B 三档由大到小 DocVQA 为 93.03/90.01/79.32。未见其采用空间变换基。它比只比较 M³ 更能排除“任何嵌套选择都有效”的解释。VisionSelector 靠一个训练预算也能泛化，二者应各有对照行。[v1 §§III.B–D、IV.A–B，Tables I–II](https://arxiv.org/html/2611.15069v1#S3.SS3)

DiFiT 的评分器还读取文本，同图换问题需计重新选槽成本。除三档主表外，§IV.C/Fig.5 有六档 DocVQA 曲线；主训练 144k、单卡 RTX 5090、一个 epoch，Table XII 的 5.5 小时来自更早的独立权重。不同机制的总训练工时分别实测。[DiFiT v1 §§III.B、IV.A/C/F](https://arxiv.org/html/2611.15069v1#S4.SS3)

**定位任务补充。** CAR 的 Qwen3-VL-8B RefCOCO testA，dense 90.4、25% 槽为 78.3、9.9% 为 53.7，分别约保留该任务 dense 的 86.6% 与 59.4%（按原表重算）。同论文 OCRBench 是另一组槽率，874→739/564 对应 22.2%/11.1%，不能拼成逐点 OCR–定位曲线。[v1 p.26 Tables 14–15](https://arxiv.org/pdf/2611.29489v1#page=26)

## 可借用的跨领域原语

各行均为 `partial`，所列原节为 `primary-paper`（JPEG 行为原标准），右栏为本课题推导。代码、资源 `unchecked`，实验 `not-run`。

| 原语及原文位置 | 迁移的机制和边界 |
| --- | --- |
| 渐进 JPEG，ITU-T T.81 (09/1992)，[PDF 123–125，印 119–121，Annex G/Fig.G.1](https://www.w3.org/Graphics/JPEG/itu-t81.pdf#page=123) | 谱选择按预定顺序交付频带；逐次逼近加的是系数的位平面。固定块的可渐进解码提供排序思路，传输 bit 和语言槽另算。 |
| Matryoshka Representation Learning，NeurIPS 2022，[正式版 pp.4–6, §3 Eq.1、Figs.2/3/5](https://proceedings.neurips.cc/paper_files/paper/2022/file/c32319f4868da7613d78af9993100e42-Paper-Conference.pdf#page=4) | 对同一表示的多种通道前缀各给监督；原研究验证分类/检索，可借共享优化目标。多头或截断共享头、同图监督次数均须记账。 |
| Universally Slimmable Networks，ICCV 2019，[v2 p.5, Algorithm 1；p.7 Table 2](https://arxiv.org/pdf/1903.05134v2#page=5) | 极大、极小和随机档同批训练，最大档可做教师；为极端预算冲突提供对照，额外前后向单记。 |
| Once-for-All，ICLR 2020，[v5 p.5 §3、p.7 Fig.7](https://arxiv.org/pdf/1908.09791v5#page=5) | 从大子网逐步开放小档；对照应固定总步数和预算直方图再打乱调度，分离课程顺序与额外训练。 |
| Gradient Surgery for Multi-Task Learning，NeurIPS 2020，[正式版 pp.3–4 §2.3, Algorithm 1](https://proceedings.neurips.cc/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf#page=4) | 负夹角梯度可做投影。先测低、高预算梯度方向；计算多份梯度的成本使它更适合作为定点诊断。 |
| NaViT，NeurIPS 2023，[正式版 pp.3–4 §§2.1–2.2、Fig.10](https://proceedings.neurips.cc/paper_files/paper/2023/file/06ea400b9b7cfce6428ec27a371632eb-Paper-Conference.pdf#page=3) | 可变长宽的坐标需保留形状；将每轴各自规范化可能削弱长宽比信息。 |
| FlexiViT，CVPR 2023，[v2 §§3.3–3.4, Figs.3–4，正式版印 14498–14499](https://arxiv.org/html/2212.08013v2#S3.SS3) | 每步抽一个 patch size，伪逆插值尽可能保持内积；可借一图一档的训练规则，原操作发生在像素 patchify。 |
| Rotary Position Embedding for Vision Transformer，ECCV 2024，[正式版 pp.6–7 §3.2 Eqs.12–15](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01584.pdf#page=6) | 轴向或混合二维相位可在实值点求值。Qwen 的 mask、生成续接、整数实现是额外的接口要求。 |
| YaRN，ICLR 2024，[正式版 pp.4–6 §§3.1–3.4](https://proceedings.iclr.cc/paper_files/paper/2024/file/874a4d89f2d04b4bcf9a2c19545cf040-Paper-Conference.pdf#page=5) | 按波长选择位置插值，用于长文本。可比较位置范围变化的影响，不直接套其注意力温度。 |
| FiLM，AAAI 2018，[v2 p.2 §2.1 Eqs.1–2](https://arxiv.org/pdf/1709.07871v2#page=2) | 按条件产生通道缩放和平移，可以预算作条件、从恒等映射出发。已经截断的细节无法由校准恢复。 |
| LoRA，ICLR 2022，[v2 pp.4–5 §4.1 Eq.3](https://arxiv.org/pdf/2106.09685v2#page=4) | 冻结宿主，学习低秩更新；静态共享权重可以合入，按输入改变的更新需逐例核算成本。 |
| Matryoshka-Adaptor，EMNLP 2024，[正式版 pp.3–4，印 10320–10321，§3/Fig.3](https://aclanthology.org/2024.emnlp-main.576.pdf#page=3) | 已有向量后接残差适配器，对齐不同前缀的检索邻居，可供监督预算设计参考；原始编码成本仍在。 |
