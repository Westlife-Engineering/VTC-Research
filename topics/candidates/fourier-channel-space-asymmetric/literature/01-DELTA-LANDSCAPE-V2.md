# 增量版图 · 高分编码、频带分工与多层接口

## 一页读完
高分文档遇到两个不同的成本。保留原像素直到视觉塔出口，会为最后丢掉的特征支付整座塔的时间。过早缩图又会抹掉原始细笔画。Glance-ETD 已展示了一种能同时减少视觉和语言计算的解法，HAFI-VLM 已展示了在编码器不同深度补频带。单讲“早压”“多层融合”“给文字多留几个位置”，均只能复述已有设计。值得新测的是，能否让细节只以一小组通道走过后段，最后把需要区分的相邻目标交给独立语言位置；同训普通空间方法完全可能做到同样好。该判断为 `workspace-inference`。

| 已核事实 | 对路 3 的约束 |
|---|---|
| Qwen2.5-VL 的编码器+投影器在一个高分上限协议中确实主导部分成本。只在投影端压到 10% 后，该段耗时 124.50 ms，dense 为 121.08 ms。 | 真实部署必须逐项计时，早段所省须足以支付细节支和重排。 |
| Glance-ETD 高分工作点的首 token 可快 3.1×；同文 OCRBench 的 0.90× 出现反转。 | 按实际入模像素、文档和 OCR 子集报告，4K 长边与 4M 总像素分别记录。 |
| Qwen3 原生 DeepStack 有三路与主入口按位置对齐的特征。相同物理序列可接收不同量的额外证据。 | 入口 K、各层注入的源特征数和写入行数、缓存及投影字节必须分别列账。 |
| 分类 ViT 已有高频局部注意力和低频全局注意力。HAFI 已在视觉语言模型中用 DCT 多层回注。 | 须以改动后真正消失的中间计算及短序列上的读字、定位结果认领贡献。 |

V1 近邻与数学原语沿用[只读原档](01-LANDSCAPE-AND-PRIMITIVES.md)。本页只登记增量。除单列筛选外，记录为 `primary-paper / partial`，只读所列正文。下文的可迁移性解释为 `workspace-inference`。除继承或明确定位的宿主代码，代码状态 unchecked，资源 requirements-listed，执行 not-run，latest run n/a。查证截止 2026-12-01。

## 编码器、文档、融合 · 核心增量

| 完整工作与版本 | 压缩位置、训练及证据 | 公平比较边界 |
|---|---|---|
| Rescuing Your Pruning，2026 预印本 v1 | 原生 Qwen2.5-7B 上比较 encoder ToMe、projector AIM 与语言剪枝，同配方后训练。Dense / P10 / E70+P10 的 E+P、LLM、TTFT（ms）为 121.08/85.10/213.06、124.50/25.15/154.54、108.91/24.38/138.61。联合臂全任务保留率 85.3%，一般/推理组 100.2%。[PDF p.5 §3、p.10 Table 3](https://arxiv.org/pdf/2610.33688v1#page=10) | 1 张 A100、B1、SDPA、5 次预热后 5,000 道 TextVQA 样本的均值，同图可有多题；1,605,632 是 max_pixels；只生成一个 token。各项之和与实际 TTFT 有残差。 |
| Glance, then Select，2026 预印本 v1 | 问题条件下先看概览，再将选定区域送入高分编码，ETD 选择证据并匹配训练。Qwen3.5-4B / A800 80 GB 在 HR-Bench 4K 上，dense / 全塔再选 / 两阶段 TTFT 为 4035/3355/1290 ms。DocVQA 1.57×、OCRBench 0.90×、TextVQA 0.89×。[PDF pp.3–4、25–26，Tables S14–15](https://arxiv.org/pdf/2611.20006v1#page=25) | 30 题中位、BF16、B1、FlashAttention；架构/问题条件/预算不同。可做系统竞争者，不能将该加速移植到 Qwen3。 |
| CoVisco，2026 预印本 v1 | 分段的 abstract token 传递全局上下文，细粒 patch 在视觉塔内持续可用。选择器训练时冻结 ViT、更新 selector/projector/LLM。图像端详细证据随转发 patch 增加。[PDF pp.5–8、12，§§3–4](https://arxiv.org/pdf/2609.39924v1#page=6) | 多段间隔离减少二次项，codec 输入、encoder 内存活行及转发给 LLM 的行须分别记录。视频输入上限不能套用为单图早压实测。 |
| HAFI-VLM，2026 预印本 v1 | 从输入 YCrCb 的 8×8 DCT 取低中高频，与预训练视觉流做问题条件的多层局部对齐注入，并适配浅层语言模型。表 2 多模型数字来自原文或模型卡。[PDF pp.3–5 Fig.2、pp.6–7 Fig.3、Table 2](https://arxiv.org/pdf/2608.02124v1#page=3) | 已覆盖“跨层分频帮助文字”这一主张，其残差回注保留语义主网格。其比较不能代替同长度、同成本的早压实验。 |
| Fast Vision Transformers with HiLo Attention，NeurIPS 2022 正式版 | 局部窗口高频 heads；低频 heads 将 K/V 池化、保留原长度 Q；重新拼合给下一层。[PDF pp.2、4 Fig.1 / §3](https://proceedings.neurips.cc/paper_files/paper/2022/file/5d5f703ee1dedbfe324b1872f44db939-Paper-Conference.pdf#page=4) | 高频局部/低频全局的设计已有实证。永久缩短宽主支、将细节变成可独立寻址的语言槽，仍须另验。 |
| FastVLM，CVPR 2025 正式版 | 分层视觉下采样，前层特征池化至末级并沿通道融合。1024 方图给 256 位置。视觉前训、解冻阶段及训练数据会影响结果。[PDF pp.4–5 Fig.2、Table 4](https://openaccess.thecvf.com/content/CVPR2025/papers/Vasu_FastVLM_Efficient_Vision_Encoding_for_Vision_Language_Models_CVPR_2025_paper.pdf#page=4) | Mac 上编码和 prefill 估计的和；不能作为 A100/H100 上本方法的请求时延。 |
| LLaVA-UHD v3，ECCV 2026 接收；2511.21150v1 作者稿 | 在 MoonViT 内两次 2×2 聚合，每个位置**逐通道学习权重**，末端再做 pixel-unshuffle。同表 patch16 配置里，平均池化 → 自适应池化的 OCR&Chart 为 53.4→55.6，82→83 ms，出口同为 256，1024²，A100 80GB/BF16/FA2，100 次均值。用约四百万条样本做高分预对齐，另有后续训练。[作者全文 §3.1.2 Eqs.1–2、Table 4、App.A.1](https://arxiv.org/html/2511.21150v1#S3.SS1.SSS2) | 强制进入空间臂候选。权重按通道学习及规整早缩均已有先例。分开报告其不带独立窄细节流的单网格、强训练和自己的实测平台。 |
| PixelPrune，2604.00886v1 预印本 | 在像素端按重复/可预测 patch 组剔除，保留原空间坐标。单页与多页分别报告，Qwen3 三个旁路的 merger 均计入推导。[PDF pp.8–9 Table 4、pp.15–17 App.E](https://arxiv.org/pdf/2604.00886v1#page=9) | 留白文档往往最适合像素去重；密集排字和扫描噪声需分层。训练方式或页数不同只作系统表，另画同实际 TTFT 的成本前沿。 |

**多页与跨层对手。** PixelPrune 的 Qwen3-VL-2B 在 MMLongBench-Doc 保留 50.3% 输入，selector 花 19.1 ms，ViT 4898→2143 ms，TTFT 18477→6114 ms。该组在 8 卡 H20 评测环境执行 B1 多页请求，每卡丢弃第一例；未确认单请求并行拓扑。CoVisco 的单图实验在给定 Qwen3-4B 下，暴露 0/20/80/100% 细 patch 的 DocVQA 为 20.5/64.0/75.1/75.5。两篇共同指出，文字密集和背景重复会带来迥异的工作点。[PixelPrune p.9 Table 4](https://arxiv.org/pdf/2604.00886v1#page=9) · [CoVisco p.13 Table 4](https://arxiv.org/pdf/2609.39924v1#page=13)

| 补充完整工作 | 机制、实证及适用范围 |
|---|---|
| DocPrune，2604.22281v1 作者稿 | 像素背景过滤后，使用检索中预计算的页向量与问题信号继续选择。四页 MMLongBench-Doc 的视觉/解码端分别从 55.0/80.5 降到 22.0/32.5 TFLOPs。包含检索的在线 TTFT 须单独计。[§§3.2–3.4、Table 3](https://arxiv.org/html/2604.22281v1) |
| mPLUG-DocOwl2，ACL 2025 正式版 | 全局查询聚合局部 tile，每页输出 324 槽，还要付 tile 编码成本；单 A100 80GB，MP-DocVQA 表列 0.95 s、ANLS 69.42。[PDF pp.5、8，§3、Table 3](https://aclanthology.org/2025.acl-long.291.pdf#page=8) |
| VISOR，2603.23495v1 作者稿 | 全视觉状态由部分语言层交叉读取，部分层继续视觉自注意力；在只含文本的位置上可省长度，保留状态和被读次数另计。异构深度预算已有完整工作。[§4.2 Fig.5、Table 3](https://arxiv.org/html/2603.23495v1) |
| SVD-Prune，2611.02284v1 预印本 | 用 leverage score 在 ViT 内选原始行；所列早/晚压比较使用 LLaVA-1.5 的低分设置，不支持外推高分实测。[§§3–4.2 Table 2](https://arxiv.org/html/2611.02284v1) |

## 可学习原语与缩放 · 12 项增量

| 工作、版本及实读定位 | 可继承的机制或结果 | 在本路的边界 |
|---|---|---|
| Orthogonalizing Convolutional Layers with the Cayley Transform，ICLR 2021，[作者稿 v1 pp.4–5、18 Eq.2、Alg.1、Table 5](https://arxiv.org/pdf/2104.07167v1#page=4) | 反对称矩阵经 Cayley 映射得到正交变换；零点为恒等。 | 逐频点正交已有先例；应用旋转及其带宽需入账。 |
| Efficient Orthogonal Parametrisation … Using Householder Reflections，ICML 2017，[正式 PDF pp.3–5 Theorem 1、Table 2](https://proceedings.mlr.press/v70/mhammedi17a/mhammedi17a.pdf#page=3) | 反射乘积，m 次、D 维每位置约 O(mD)，可用成对相同非零反射初始化恒等。 | 小 m 限制表达能力。其 RNN 实验与文档质量分开。 |
| Fast, Differentiable and Sparse Top-k，ICML 2023，[正式 PDF pp.4–6、8–9 §§4–5、7](https://proceedings.mlr.press/v202/sander23a/sander23a.pdf#page=4) | 正则化的排序松弛可有精确零元素；论文有分类损失和 MoE 路由实验。 | 软 mask 的非零数、hard top-k、pad 后真实分配分别记。 |
| Dynamic Token Merging，2611.27064v1 预印本，[pp.2–5、7、43，Fig.1、Table 2、App.G](https://arxiv.org/pdf/2611.27064v1#page=7) | 训练时软门，推理 hard compact。对跨模态 encoder/decoder 的压缩可以缩短后续计算。 | SigLIP 及 projector 已先走完；表中 FLOPs 边界排除其开销。 |
| RUTA，2608.04132v1 预印本，[pp.5–8 Fig.2、Eqs.9–15、Table 1](https://arxiv.org/pdf/2608.04132v1#page=5) | 任务损失加期望槽数，条件裁剪、保留门和 donor 聚合；Qwen3-VL-8B TextVQA 入口槽 1337→70.4，分数 82.3→73.1。 | 已覆盖学习码率和硬短序列；仅采用 v1 自身对 dense 的读数。其他剪枝方法层均预算的讨论有版本争议，未援引未核答辩数字。 |
| End-to-End Optimized Image Compression for Machines, a Study，DCC 2021，[作者稿 v1 pp.3–8 Eqs.2–3、Fig.3](https://arxiv.org/pdf/2011.06409v1#page=7) | 码率加检测损失，分阶段及联合训练给出不同结果。 | bpp、语义损失与实际语言槽分别测。 |
| TOFC，IEEE TMC 2026，[v3 pp.7–10 Alg.1、Figs.6–8](https://arxiv.org/pdf/2503.12926v3#page=8) | 先完整编码 tile，再将每 tile 729 行聚至 8–32，任务损失与通信码率联合优化。 | 随链路速率改变的设备边缘时延不可换为同卡 TTFT。 |
| Q-TOFC，2609.37090v1 预印本，[pp.7–9 Figs.3–6](https://arxiv.org/pdf/2609.37090v1#page=8) | 问题条件聚类后传残差向量量化索引，通过增加聚类行数换质量。 | 同等任务分可有更少字节、更多物理行。 |
| Compressing AI Traffic，2609.01200v1 预印本，[pp.2–3 §§III–V、Table I](https://arxiv.org/pdf/2609.01200v1#page=3) | Qwen3-VL-8B 主流和三条 DeepStack 分别编码，恢复同形；Video-MME 100 例的 98.09% 缩减针对 BF16 传输。 | 实际语言位置、注入行与 KV 长度保持如原协议。 |
| Not All Error Yields to Scale，2610.01640v1 预印本，[pp.3–4、17–19、37–41 Table 5、Fig.12、Table 28](https://arxiv.org/pdf/2610.01640v1#page=38) | 26 个 1–72B 模型，Qwen3-VL-8B 用 pixel caps 调整 64–16384 槽，HR-Bench 两端差 30.00 pp。 | 同张来源图的输入像素随 cap 改变；无法据此推出固定像素下的压缩规律。 |
| FICO，Findings of ACL 2026，[正式 PDF pp.3、6–9、14–15 Tables 2–6、15–16](https://aclanthology.org/2026.findings-acl.1758.pdf#page=9) | 操纵渲染密度、DPI、源文字长度和图像保真度，分别评 OCR/问答；压缩比分子是原文 token 数。 | 同像素量还应按真实字高、每页字密度拆分。 |
| Unbundling Multimodal Vision Encoding，2611.17334v1 预印本，[pp.10、12、34、45 Fig.7、Table 21、Fig.21](https://arxiv.org/pdf/2611.17334v1#page=34) | 等训练生命周期计算量比较独立塔、无塔和融合层；单 H200 的 TTFT 曲线还受串行深度影响。 | 宿主、并发和 224–448 边长限制直接外推。 |

## 指定家族的筛选去向

上面的编码器与融合台账有 **14 个核心条目**，可学习原语台账 **12 个条目**。以下是任务书点名家族的筛选备注，作用是说明取舍；未逐篇精读的工作只标 screened，不纳入核心条目计数。原版 DeepStack、OctConv、Wave-ViT 等按 V1 既有核查继承。

- **高分架构**。LLaVA-Mini 的短入口之前有全视觉序列的 pre-fusion；LLaVA-UHD v1 是切片和拼接，v2 引入层级融合，v3 才是本轮重点的塔内早缩。[LLaVA-Mini App. Tables 12–14](https://proceedings.iclr.cc/paper_files/paper/2025/file/8400a2ec9ba85bfdb41eb2a584c0876d-Paper-Conference.pdf#page=22) · [UHD v1 §3](https://arxiv.org/pdf/2403.11703v1#page=4) · [UHD v2 §3](https://ojs.aaai.org/index.php/AAAI/article/download/38292/42254#page=3)
- **频域与早压**。GFNet / AFNO / SpectFormer 属于频域混合后输出空间网格的对照。ToMe / EViT / DynamicViT 分别体现合并、显著性重组、可学习逐层剪枝；高分 MLLM 实证以 Rescuing 的 ToMe 适配作锚。[GFNet](https://proceedings.neurips.cc/paper_files/paper/2021/hash/07e87c2f4fc7f7c96116d8e2a92790f5-Abstract.html) · [AFNO](https://openreview.net/pdf?id=EXHG-A3jlM) · [SpectFormer](https://openaccess.thecvf.com/content/WACV2025/papers/Patro_SpectFormer_Frequency_and_Attention_is_What_You_Need_in_a_WACV_2025_paper.pdf#page=4) · [EViT](https://arxiv.org/abs/2202.07800) · [DynamicViT](https://proceedings.neurips.cc/paper_files/paper/2021/hash/747d3443e319a22747fbb873e8b2f9f2-Abstract.html)
- **多层读取**。DenseConnector 区分串接更多行和同位置拼通道，MMFuser 用深层 query 读取浅层特征，Eagle 需付多塔成本，Cambrian-1 的 SVA 允许在 LLM 多处取回视觉输入。上述机制占据“多层更有细节”的基线。[DenseConnector §3](https://arxiv.org/html/2405.13800v2) · [MMFuser §III](https://arxiv.org/pdf/2410.11829v1#page=5) · [Eagle](https://openreview.net/pdf?id=Y2RW9EVwhT) · [Cambrian-1 §3.3](https://proceedings.neurips.cc/paper_files/paper/2024/file/9ee3a664ccfeabc0da16ac6f1f1cfe59-Paper-Conference.pdf#page=7)
- **文档、区域与解码**。TextMonkey 和 Vary 用专门的文字视觉处理。DeepSeek-OCR 在窗口 SAM 和全局 CLIP 中间卷积压缩，是局部先算、全局后算的 OCR 对手。HiRED 的末层打分仍需完整前向；PyramidDrop 主压 LLM，MustDrop 跨三个阶段，DyCoke 聚焦视频与解码。[TextMonkey](https://arxiv.org/html/2403.04473v1) · [Vary](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/00610.pdf#page=3) · [DeepSeek-OCR Fig.2](https://arxiv.org/pdf/2510.18234v1#page=5) · [HiRED](https://arxiv.org/html/2408.10945v1) · [PyramidDrop](https://arxiv.org/html/2410.17247v1) · [MustDrop](https://arxiv.org/html/2411.10803v1) · [DyCoke](https://arxiv.org/html/2411.15024v1)
- **系统评测**。ZoomEye / V* 把区域搜索与重复视觉前向计入成本。HR-Bench 区分细节检索和空间关系，MMLongBench-Doc 要求跨页证据，OmniDocBench 测解析与布局。将这些系统与任务放在适用的主表中。[ZoomEye](https://aclanthology.org/2025.emnlp-main.335.pdf#page=3) · [V*](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_V_Guided_Visual_Search_as_a_Core_Mechanism_in_Multimodal_CVPR_2024_paper.pdf#page=4) · [HR-Bench](https://arxiv.org/html/2408.15556v1) · [MMLongBench-Doc](https://proceedings.neurips.cc/paper_files/paper/2024/file/ae0e43289bffea0c1fa34633fc608e92-Paper-Datasets_and_Benchmarks_Track.pdf#page=3) · [OmniDocBench](https://openaccess.thecvf.com/content/CVPR2025/html/Ouyang_OmniDocBench_Benchmarking_Diverse_PDF_Document_Parsing_with_Comprehensive_Annotations_CVPR_2025_paper.html)

## A1 增核

RVLM（2611.29146v2，11 月 25 日修订）以视觉相似且相邻的 patch 建区域，把区域聚为语言行，并保留 patch-to-region 的映射供定位解码；可变粒度与独立地址已有完整系统。LookZoom（2610.32664v2）以跨分辨率教师指导问题条件的局部细读，构成同预算读小字的对手。两者均为 2026 预印本，前者 partial（§3.1、§4.2–4.4），后者 partial（§4.3–4.4、§5.2、App.D Table S12），196 是每视图，回答联合读取 392 槽，另计一次 pointer prefill。[RVLM 作者全文](https://arxiv.org/html/2611.29146v2) · [LookZoom 作者全文](https://arxiv.org/html/2610.32664v2)

Glance-ETD 在 HR4K 报 3.13× TTFT、2.73× E2E；OCRBench 0.90×/1.10×、TextVQA 0.89×/0.96×。低于 4096 patches 回退全塔。时间分项和生成长度须完整配对。Qwen3 的三路在 decoder block 0/1/2 输出按同一 visual mask 相加，共享物理 KV 位置，起作用的后继层分别为 1/2/3（零基）。[Glance 附录 F](https://arxiv.org/html/2611.20006v1) · [Qwen3 继承的接口定位](02-METHODS-AND-VERDICT.md)

RVLM 最关键的定位对照在 v2 Table 12：直接坐标读出比较的是朴素区域与 patch（72.7 对 77.5，落后 4.8 点），最终 RVLM 的该单元为 n/a；采用粗细两级定位且限制区域大小、唯一分配后，区域臂为 86.6、patch 臂 84.4。这将“保留局部地址”从构想到完整系统对手；是否需要频带化的窄支仍可在塔内等成本检验。[v2 PDF pp.20–21 Tables 10–12](https://arxiv.org/pdf/2611.29146v2#page=21)
