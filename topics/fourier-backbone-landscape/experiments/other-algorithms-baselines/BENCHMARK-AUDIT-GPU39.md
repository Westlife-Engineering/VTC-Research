# gpu39 四种压缩方法与两条对照的五库审查

2026-12-06 · Tier 2 · 现有预测的 CPU 复算与公开协议核查。**保留前四库的六臂横评。RefCOCO 的正式报告应更换样本集并还原框坐标，两项都已用原预测完成。**

## 1. 可用于课题讨论的结果

本表为 `local-measurement`。GQA、ScienceQA-IMG 是准确率百分数，OCRBench v1 为 1,000 题中的得分，DocVQA 为多参考 ANLS ×100。RefCOCO 使用 UNC val 10,834 条表达式，将输出框由补边图还原至原图，报告 ACC@IoU≥0.5。576 或 144 都指每张图实际进入语言模型的视觉 token 数。

| 方法 | token | GQA · 12,578 | ScienceQA-IMG · 2,017 | OCRBench · 1,000 | DocVQA val · 5,349 | RefCOCO UNC val · 10,834 |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla | 576 | 61.9335 | 69.4596 | 314 | 21.4467 | 74.6446 |
| Fourier F144 | 144 | 61.6871 | 68.9142 | 293 | 17.3950 | **80.0905** |
| MQT-LLaVA | 144 | 61.3293 | 67.1294 | 276 | 14.8804 | 73.3801 |
| TokenPacker | 144 | **62.0925** | **70.5503** | 304 | 18.3177 | 77.1183 |
| VisionZip | 120+24 | 58.0219 | 69.0134 | 304 | 18.8465 | 3.8859 |
| CDPruner | 144 | 60.1208 | 68.7655 | 290 | 19.4486 | 4.3751 |

**覆盖与可追溯性。** 从服务器 `acceptance/{gqa,scienceqa,ocrbench,docvqa}.json` 核对六臂题数、原生重评分、空回答和输入配对。四库均为六臂同题，逐题重评分差异为零。RefCOCO 四条新臂各有 36 个已验收块，Vanilla 和 F144 复用上一轮的 36 块；本次从各臂原始 sample 和 trace 复算。前四库两条对照与上轮合计 41,888 条答案相同。技术验收验证了给定程序执行的一致性，下面对照数据定义与独立实现验证其科学解释。

## 2. 每个组合的外部证据

以下文献数字均定位于正文或补充材料。作者自己测量的行按 `primary-paper` 使用，引用或未说明是否重跑的基线只作 `secondary-relay`。同预算锚点仍需核对 checkpoint、任务、提示和评分器；相邻预算只用于判断数量级与趋势。查阅日期为 2026-12-06。

| 方法 | GQA | ScienceQA-IMG | OCRBench v1 | DocVQA val | RefCOCO REC |
|---|---|---|---|---|---|
| Vanilla | 四篇论文 61.9–62.0，框架论文 61.97；本机 61.93 | VisionZip/CDPruner 69.5 与本机 69.46 对齐；MQT/Fourier 的历史锚点 66.8 见 §4 | 314 与多个 lmms 结果一致；作者 297 的全部原始答案已交叉计分，见 §5 | 21.45 对公开 val 21.5；历史 28.08 的计分差异见 §6 | 原打包/原评分 56.20 对 Bifocal 56.2；UNC 与坐标还原后 74.64 |
| Fourier F144 | 原 7B 同档 61.7，本机 61.69 | 原 7B 同档 69.0，本机 68.91；原表对 Vanilla +2.2，本机 −0.55 | 293，本机对照与上轮逐题一致；7B/144 原表未列此库 | 17.40，相对 Vanilla −4.05；同一预测在旧规则下 23.16，原 7B 表未列此库 | 80.09，本机对 Vanilla +5.45；原论文主表未给同档 REC，归为扩展实测 |
| MQT-LLaVA | 原 144 为 61.4，本机 61.33 | 原 144 为 67.5，本机 67.13；论文对 Vanilla +0.7，本机 −2.33，差中差 −3.03，见 §4 | 276；EPIC 128/192 报 266/263，支持大致水平，不能插值得出 144 | 14.88，同题差 −6.57；已核的 MQT、EPIC 表未给 336/144 同 split ANLS | 73.38，比 Vanilla 低 1.26；旧混合口径曾显示高 0.54。无已核 MQT 同档外部 REC 行 |
| TokenPacker | 原 144 主表 61.9、效率表 61.8；EPIC 62.0，本机 62.09 | EPIC 144 为 70.5，本机 70.55；原主表缺此项 | EPIC 144 为 303，本机 304；近同档强参照 | 18.32。原文 HD 切图多视图、官方脚本用 test 提交；不足以校准本次单图 336/val | SAEP 用公开权重，144 的 val 60.6、同表 Vanilla 55.2。本机 UNC 原评分 58.64/55.77，提升同向；SAEP 未给可重放的框变换与逐题输出，勿把 60.6 与本机还原后的 77.12 直接相减 |
| VisionZip | 本机 58.02；原免训 128/192 为 57.6/59.3，符合邻档 | 本机 69.01；原 128/192 都为 68.9 | 304；Bifocal 128/192 为 298/312，Cen-Prune 128 为 300 | 18.85；Bifocal 128/192 为 18.8/19.4，Vanilla 为 21.5。CVPR 补充表另有一套 28.1/25.8 的数，见 §6 | 本机原评分 4.80，修订后 3.89；Nüwa 表 6 的 128 为 4.11、Vanilla 56.42，表 3 固定该预算改位置编码升至 21.04 |
| CDPruner | 本机 60.12；原 128 为 59.9，Cen-Prune 128 为 59.6 | 本机 68.77；原 128 为 69.0，Cen-Prune 128 为 68.7。原生脚本用 CQM-I | 本机 290；Cen-Prune 128 为 289，Vanilla 313 | 19.45，六臂中仅次于 Vanilla。作者的 Qwen/InternVL 表不能移作本机 LLaVA 7B 文档问答锚点，未取得同档同协议独立行 | 本机原评分 4.78，修订后 4.38；LayerPos 的 7B/128 连续位置 5.4，稀疏位置 44.4。其 RefCOCO 汇总列未明确拆出此处的 UNC val |

四法一手定位为 MQT NeurIPS 2024 表 1（PDF p.5）、TokenPacker IJCV 2025 对应作者 v4 表 1–4、VisionZip CVPR 2025 表 1（p.5）和正式补充表 11（补充 PDF p.3）、CDPruner NeurIPS 2025 表 1（p.6）。Fourier 用与本次 7B 成品对应的作者 v1 表 1；其中大部分其他方法行由原文转录。[MQT](https://proceedings.neurips.cc/paper_files/paper/2024/file/59c147c7d4fdb732daea3064eab949bf-Paper-Conference.pdf#page=5) · [TokenPacker](https://arxiv.org/html/2407.02392v4#S4) · [VisionZip](https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.pdf#page=5) · [VisionZip 正式补充](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yang_VisionZip_Longer_is_CVPR_2025_supplemental.pdf#page=3) · [CDPruner](https://proceedings.neurips.cc/paper_files/paper/2025/file/2433fec2144ccf5fea1c9c5ebdbc3924-Paper-Conference.pdf#page=6) · [Fourier](https://arxiv.org/html/2508.06038v1#S5)

独立参照中，EPIC 说明各对照来自重训或公开权重，未逐行披露权重 SHA；SAEP 明确用发布的 TokenPacker 权重。Cen-Prune 和 Bifocal 为预印本。Bifocal 公开脚本选择 `lmms-eval v0.3.4` 的 `refcoco_bbox_rec_val`，模板确实读取 `lmms-lab/RefCOCO` 的 val，因而 56.2 可以对账本机同名打包的 56.20，作者实际运行未锁定数据 SHA。[EPIC NeurIPS 2025，表 5，p.18](https://papers.nips.cc/paper_files/paper/2025/file/6518f9339196e172fa0ceef48a85543a-Paper-Conference.pdf#page=18) · [SAEP v1 §4.1、表 3](https://arxiv.org/html/2410.10319v1#S4.T3) · [Cen-Prune v1 表 1，p.6](https://arxiv.org/pdf/2608.30263v1#page=6) · [Bifocal v1 表 1、2](https://arxiv.org/html/2610.18399v1#S4) · [Bifocal 运行入口](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/scripts/eval.sh#L12)

## 3. RefCOCO 的两次修正与失效诊断

**样本组成已经逐条查明。** 固定数据的前 3,811 个目标、10,834 句与标准 UNC val 的标注 ID、文件名、原始表达和框对应；余下的 5,000 个目标、14,246 句与 Google val 的标注 ID、文件名、原始表达及顺序对应。两种划分共享 395 个目标，1,118 句在拼接后再次计入。旧数据共有 8,416 个不同目标。按表达式给两套划分加权会改变结论，尤其是 MQT。应把 25,080 列标成“lmms-lab UNC+Google val”，主表使用 UNC，并保留混合列以对账同框架工作。[UNC 标注快照](https://huggingface.co/datasets/jxu124/refcoco/blob/9fba8200c5326e996f789191f095bd464ef1d09e/data/validation-00000-of-00001-bfeafdc84ca37aa2.parquet) · [Google 划分原始标注镜像](https://huggingface.co/datasets/Wojtekb30/ref_coco_lichengunc/blob/a0b38d97acc8377dba9a00473a8374dfc9c0112c/refcoco/refs%28google%29.p) · [原 REFER 项目](https://github.com/lichengunc/refer)

**坐标差异可以在相同回答上隔离。** 固定 LLaVA 的 `expand2square` 先在短边两侧补齐，然后缩放到 336。LLaVA 作者确认框指令使用补边后方图的归一化坐标。固定 lmms 的 REC scorer 用原始宽高归一化真值，直接与解析出的首个框比较。设原图宽高为 W、H，S=max(W,H)，左、上补边分别为 floor((S−W)/2)、floor((S−H)/2)。输出的每个横坐标 u 变为 (Su−左补边)/W，纵坐标同理。原样保留越界值。六臂逐题验证“预测映回原图”与“真值映到方图”的 IoU 数值等价，并验证方图分数恒等。[LLaVA 作者答复 #606](https://github.com/haotian-liu/LLaVA/issues/606) · [固定图像预处理代码](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/mm_utils.py) · [固定 REC 计分代码](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/tasks/refcoco/utils_rec.py)

| 方法 | 原打包 25,080，原评分 | UNC 10,834，原评分 | UNC 10,834，还原坐标 | UNC 还原后平均 IoU ×100 | 还原后 ACC@0.5 减 Vanilla |
|---|---:|---:|---:|---:|---:|
| Vanilla | 56.2002 | 55.7689 | 74.6446 | 61.3261 | — |
| F144 | 64.4537 | 63.5130 | 80.0905 | 66.7103 | +5.45 |
| MQT | 56.7424 | 54.6613 | 73.3801 | 60.4573 | −1.26 |
| TokenPacker | 59.4777 | 58.6395 | 77.1183 | 63.1861 | +2.47 |
| VisionZip | 4.8046 | 4.5689 | 3.8859 | 17.3776 | −70.76 |
| CDPruner | 4.7807 | 4.3936 | 4.3751 | 19.3166 | −70.27 |

**剪枝两臂的低分有独立证据。** UNC 的 588 条正方形图像表达式完全不受补边影响，Vanilla/VisionZip/CDPruner 分别为 63.95/8.84/7.65。UNC 上两个剪枝臂的预测均无零框、无反向边、无恰好 0.5 的 IoU，框解析、阈值等号和坐标还原均解释不了大幅下降。VisionZip 官方单图路径丢弃保留索引，主导 token 与合并 token 组成新序列，LLM 使用连续位置。Nüwa 的 128-token 同方法实验只调整位置映射，val 从 4.11 到 21.04。CDPruner 按原索引排序后连续编号，排序保留相对先后但丢失原网格间距。LayerPos 在同一 CDPruner/128 上切换位置方案得到 5.4/44.4/45.1（连续/原稀疏/分层）。这是最值得在本机验证的因果解释。MQT 使用有序可学习 query 前缀做全局注意力，源码未强制这 144 个输出构成规则 12×12 空间格。[VisionZip 单图实现](https://github.com/JIA-Lab-research/VisionZip/blob/8f86b55c6f000eb033e6912538af2dd7dcb30502/visionzip/llava_arch.py#L31) · [Nüwa ICLR 2026，表 3、6](https://openreview.net/pdf?id=C9yclwdquU#page=6) · [LayerPos v1 表 1](https://arxiv.org/pdf/2609.23715v1#page=6) · [其多 split 入口](https://github.com/YahongWang1/LayerPos/blob/d6a5bccfad1c6a8b548fd4cd699678c8b7571c2e/scripts/llava15/pos_emb.sh#L18) · [MQT 抽象器](https://github.com/gordonhu608/MQT-LLaVA/blob/92c35d063912fd5e21d64713b710dfb6bdbdf95a/llava/model/multimodal_projector/builder.py)

## 4. GQA 与 ScienceQA 的历史协议

**GQA 已对到题面和判分。** LLaVA 官方 eval.zip 中的 12,578 道 balanced 题与本机实际题面逐项相同，含短答后缀。作者将输出按 `rstrip('.').lower()` 处理再与 gold 严格匹配；本机 lmms 的通用 exact-match 还可忽略标点。用作者规则重放 75,468 条六臂回答，逐题差异为零。MQT、TokenPacker 两个同预算行的微差发生在各次生成或论文舍入层面，本轮可排除评测题与上述两种答案判法。VisionZip、CDPruner 应先按论文预算才比较具体分差。[官方题包与流程](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/docs/Evaluation.md) · [MQT 官方 GQA 答案转换](https://github.com/gordonhu608/MQT-LLaVA/blob/92c35d063912fd5e21d64713b710dfb6bdbdf95a/scripts/convert_gqa_for_eval.py) · [GQA 任务定义](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/tasks/gqa/gqa.yaml)

**ScienceQA 需要纠正旧报告对 CQM-A 的解释。** 官方 eval.zip 内 ScienceQA 题本 SHA-256 为 `a2dc5ea9fba561b0d0d8ecc80e688d3b0e1ff308e06c4f4f94cff86b20ec2f0a`。按作者代码去掉图像占位并拼接字母指令后，2,017 道图像题的顺序、标签全部相同；1,985 题的题面逐字相同，剩余 32 题只有空格差异且 token ID 确有变化。即使这 32 题全部翻转，也只能贡献 1.59 个百分点。之前得到 64.90 的本机实验从转换脚本重新构造了题本，使 2,017 条提示全变；它证明改写题面会影响分数。该实验无法解释官方题包下 Vanilla 的全部 +2.66。官方包中 ScienceQA 的已存预测为 13B，MQT 的 SQA 示例也指向 Vanilla 13B，论文另称部分任务使用 VLMEvalKit。[LLaVA 作者关于原始题包的讨论](https://github.com/haotian-liu/LLaVA/issues/629) · [MQT 评测脚本](https://github.com/gordonhu608/MQT-LLaVA/blob/92c35d063912fd5e21d64713b710dfb6bdbdf95a/scripts/v1_5/eval/sqa.sh)

**已定位到一个影响范围更大的版本变更。** 2023-10-11 的首次 LLaVA-1.5 评测发布 `ce1aa08d…` 在 ScienceQA 上直接调用 CLIP 的 `image_processor.preprocess`，短边缩放后中心裁剪；2024-01-31 的 LLaVA-v1.6 发布 `0a16dea4…` 改走 `process_images(..., model.config)`，现用 checkpoint 设置 `image_aspect_ratio=pad`。同样的原图分别走这两条路径，非方图会看到不同的像素区域。对 2,017 张官方 PNG 与本机缓存逐张核对，文件长度及 CRC32 全部一致。用固定 CLIP 处理器在 CPU 上对全部图像实跑裁剪和补边两条路径，1,750 张非方图的像素张量全部改变，267 张方图全部相同；抽查 8 张图的 RGB SHA-256 均与正式 trace 一致。正式 144-token MQT、TokenPacker 的输出均为单字母，Vanilla 最长生成 8 token，未触及 16 上限。现在可以直接把“裁剪/补边”列为历史 Vanilla 残差的首个单因素实验。精确规定 66.8 的 7B 原始运行快照与输出仍缺失，不能用已证实的源码差异代替其得分效应。[2023 初版源码](https://github.com/haotian-liu/LLaVA/blob/ce1aa08d129bd7df931a7067bcb79cf3cb3a1af5/llava/eval/model_vqa_science.py) · [2024 发布版源码](https://github.com/haotian-liu/LLaVA/blob/0a16dea493ac62083c6c2d875de2398391f0f4a3/llava/eval/model_vqa_science.py) · [7B 复测讨论](https://github.com/haotian-liu/LLaVA/issues/927) · [ScienceQA 原始图像来源](https://github.com/lupantech/ScienceQA/blob/2cbf8318e07b9ece895bb2ae605e71e38d623264/tools/download.sh)

## 5. OCRBench 的 297 与 314

作者公开的 LLaVA-1.5-7B **1,000 条真实预测**与本机的题目顺序、问题、参考答案和类别全部对齐。交叉使用作者与本机评分规则，作者回答两次都得 297，本机回答两次都得 314。本轮六臂共 6,000 条在两套规则下逐项同分，包括 HME100k 特殊的大小写处理。由此将 17 分净差定位到**生成输出**。作者对、本机错 27 题，作者错、本机对 44 题，两边都对 270 题，均错 659 题；回答逐字相同 137 条。[作者逐题预测](https://drive.google.com/file/d/10ERxwOA5ihcUDCi9aMaiNJQ_bKm2T_Wk/view) · [作者分项榜单](https://huggingface.co/spaces/echo840/ocrbench-leaderboard/blob/2cd92e5e12d3ae2765f483e030752104138330fe/OCRBench.csv)

| 来源 | 识别 /300 | 场景文字问答 /200 | 文档问答 /200 | 信息抽取 /200 | 手写公式 /100 | 总分 |
|---|---:|---:|---:|---:|---:|---:|
| 作者预测 | 160 | 117 | 15 | 5 | 0 | 297 |
| gpu39 Vanilla | 157 | 133 | 18 | 6 | 0 | 314 |
| 差值 | −3 | +16 | +3 | +1 | 0 | +17 |

作者脚本给每题添加一句单词或短语答复指令，本机固定 YAML 的答案后缀为空。作者回答长度中位数 1 词，本机 8 词；两边用短答案子串判分，答得更长可以同时增加命中与误答。作者与本机都使用 Vicuna v1 模板、贪心和 128 新 token 上限。若要复现官方榜单，先对 Vanilla 只加作者后缀，固定其余变量，与作者的 1,000 条逐题答案配对，届时可量化提示本身解释的份额。当前无后缀恰是另一个广用的可复核协议，ICLR 2026 的 lmms 结果也为 314。[作者发布预测同期的 OCRBench 入口，2024-01](https://github.com/Yuliang-Liu/MultimodalOCR/blob/ba0d2165ed598159d231a6147a38e7848c355ae1/scripts/LLaVA1_5.py#L68-L96) · [固定 OCRBench 模板](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/tasks/ocrbench/ocrbench.yaml) · [Catching the Details，表 1](https://arxiv.org/html/2509.16944v1#S4)

IDPruner v1 表 2 的 Vanilla 为 OCR 198、DocVQA 24.09，VisionZip 128 为 185、19.93。其公开 runner 使用 HF 格式权重、BF16、AutoProcessor 与 HF 对话模板，未锁 lmms-eval commit；HF 明确提示要复现原版 LLaVA 的图像处理须显式开启 `do_pad=True`。公开 runner 仅写出汇总，对该论文逐题预测和历史 processor 版本无法交叉重放。与当前 336/pad、原生 LLaVA、FP16 结果比较时，应优先取前述 Vanilla 接近且预算清楚的 Cen-Prune/Bifocal。[IDPruner v1 表 2，p.7](https://arxiv.org/pdf/2602.13315v1#page=7) · [评测入口](https://github.com/YF-T/IDPruner/blob/8604a380056adb7cf24bf1e6e1f7cca7b601ec2d/run/run_pruned_method_eval.py#L488) · [HF v4.57.3 说明](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/llava#note-regarding-reproducing-original-implementation)

## 6. DocVQA 的 21.45 与 28.08

固定版对每题取多个参考答案中最好的归一化编辑相似度，保留达到 0.5 阈值的部分分。旧版任务调度对列表型参考答案逐个求分，只要其中有一个正分就返回满分。改动发生在任务调度，单看 ANLS 函数会漏掉。Vanilla 共有 988 题获部分分，旧逻辑把它们全记为满分；同一批 5,349 个模型答案即可从 21.4467 升至 28.0052，与框架论文表 27 的 28.08 相差 0.0748。各臂旧逻辑等价重放如下。运行代理报告的 27.99 来自先折叠空白再取字符串长度的近似实现；此处直接读取固定 ANLS 的逐题正分再执行旧聚合。正式成绩继续采用分数型 ANLS。2024 年 6 月的框架讲义已列出 28.08，同月提交仍包含上述二值化路径。[框架论文表 27，p.35](https://aclanthology.org/anthology-files/pdf/naacl/2025.naacl-findings.51.pdf#page=35) · [问题单 #363](https://github.com/EvolvingLMMs-Lab/lmms-eval/issues/363) · [2024 年 6 月已公开的 28.08，第 12 页](https://computer-vision-in-the-wild.github.io/cvpr-2024/static/cvpr2024/slides/LMMsEval.pdf#page=12) · [同期任务调度实现，第 1205–1229 行](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/791e087a036da574356436791c1c2910e4be13de/lmms_eval/api/task.py#L1205-L1229) · [现行固定实现](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/api/metrics.py#L298)

| ANLS ×100 | Vanilla | F144 | MQT | TokenPacker | VisionZip | CDPruner |
|---|---:|---:|---:|---:|---:|---:|
| 正确分数型 | 21.4467 | 17.3950 | 14.8804 | 18.3177 | 18.8465 | 19.4486 |
| 旧二值逻辑，仅用于版本诊断 | 28.0052 | 23.1632 | 20.1346 | 24.2849 | 25.3131 | 25.9862 |

独立对照在明确的 7B/val 条件下给出 21.5。VisionZip 正式补充表 11 确有 DocVQA，写为 Vanilla 28.1、VisionZip 192 为 25.8；表中仅标 LLaVA-1.5，未明确模型量级、split 或 scorer SHA。本机 144 的旧规则为 25.3131，新的 18.8465 与 Bifocal 同底座 128/192 的 18.8/19.4 更接近。可确定同答案切换评分器足以产生相应量级差异；两篇历史表的原始预测及评分快照尚未取得，相关证据支持版本归因，但不足以认定某次论文运行确实触发了该缺陷。TokenPacker 发布的 DocVQA 脚本从 test 生成提交，HD 结果还带切图；两处都有明确的协议差异。[独立 7B/val 表 1](https://arxiv.org/html/2509.16944v1#S4) · [VisionZip 正式补充表 11](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yang_VisionZip_Longer_is_CVPR_2025_supplemental.pdf#page=3) · [TokenPacker 官方 DocVQA 流程](https://github.com/CircleRadon/TokenPacker/blob/771a16e7462c3afb908a0c429513ba43f709f2c1/scripts/v1_5/eval/docvqa.sh)

## 7. 重跑清单与给实验代理的决定

| 优先级与目的 | 最少运行单元 | 固定项、唯一变量与验收 |
|---|---|---|
| 已完成，修正主表 | 0 GPU | 用已存 36 块筛 UNC、还原框坐标，保留原混合集及原计分列用于回查。GQA 双判法、OCR 双判法、DocVQA 新旧计分均已回放。 |
| P1，解释 REC 大幅失效 | CDPruner 和 VisionZip 各一组配对小样；复用当前 144 对照 | 固定同一批标准 UNC 图像及表达式、权重、144 个表示、顺序和解码。CDPruner 只改连续位置→保留原 patch 位置；VisionZip 单独试 Nüwa 的 RPME，显式标记 CLS 与合并 token 的位置约定。核验逐题选择/合并特征一致、后续文本与 decode 的位置和 KV 一致实现，报告 ACC@0.5、IoU、对→错/错→对、按图像聚合的不确定性。先分层抽图并整组纳入其表达式，确认恢复后再上全 UNC。 |
| P2，确定 ScienceQA 历史基线 | Vanilla 一组，随后视结果补 MQT/F144 | 使用官方题本配对，只换中心裁剪/补边；方图作为恒等控制，非方图贡献单列。32 条空格差另行对账。用已生成答案重放选项解析，复核触顶记录；在 Vanilla 确认版本效应后，才校准压缩臂相对同一 Vanilla 的增益。 |
| P2，复现 OCRBench 作者榜单 | Vanilla × 1,000 题一次 | 原题末尾只加作者短答后缀，其余保持原配置。逐题对照作者 297 和本机 314，报告五桶与问答变化；若需另建“原作者协议”六臂表，再扩其余臂。 |
| P3，需要声称复现论文预算时 | VisionZip、CDPruner 各跑 128 的 GQA，ScienceQA 按声明需要补 | VisionZip 固定 108 dominant（含 CLS）+20 contextual，使用免训练版本。CDPruner 固定 128、保留作者负号及文本处理。锁定预算后再单独比较 CDPruner 的 CQM-I。保留 144 同预算主表。若专门复核 VisionZip 补充表 11，再做 DocVQA 192=162+30，两种计分离线生成。 |

**课题判断。** 建议在 SYNTHESIS 记录已验证的系统级观察，在 IDEAS 记入位置编码单因素实验，在 FINDING 只写带模型、预算、split、坐标约定和对照的实测。F144 在本组定位最强，但文档问答和 OCR 均低于 Vanilla；TokenPacker 在 144-token 组的 GQA、ScienceQA 居首。MQT、TokenPacker、Fourier 各自适配过权重，两个剪枝方法复用 Vanilla；跨方法差值同时包含训练和表示变换。把“位置重编号导致本机退化”保留为待检验解释。若做 CDPruner 第二个诊断，固定连续位置，只将 CLIP 条件文本从“整段框坐标说明+表达式”换为净表达式，LLM 仍用原提示；本机 trace 已观察到长坐标说明实际进入 selector。当前实现的负号与固定作者代码及作者答复一致。[CDPruner 固定实现](https://github.com/Theia-4869/CDPruner/blob/9541616c40fcd5625de1cdb8ea6c33c129eb7864/llava/model/llava_arch.py#L140) · [作者解释 #9](https://github.com/Theia-4869/CDPruner/issues/9)

## 8. 核查入口与版本

- gpu39 的运行目录为 `~/vtc-runs/other-algorithms-baselines/`。各任务的 `full-*/<arm>/*/done.json` 包含原命令、原始 attempt、设备与时间；跨目录的 RefCOCO 最终选择以 `acceptance/refcoco/refcoco.json` 为准。旧锚点为 `~/vtc-runs/fourier-llava/refcoco-val-v1/`。六臂同为双 RTX 2080 Ti、FP16、LLM SDPA、CLIP eager、336 方图。正式固定 GPU 8/9 的计时仅来自同一 DocVQA 页，单条件 20 次预热、100 次正式记录；相对 Vanilla 的 64-token 整请求加速 1.04–1.06 倍，仅适用于该输入和硬件。
- 服务器 repo HEAD 为 `e1c353d92dc16e86963f13e46279464b261e8a6a`，本轮适配脚本为未提交文件。目录 `~/VTC-Research/topics/fourier-backbone-landscape/experiments/other-algorithms-baselines/`；`baseline_entry.py` SHA256 `c5d76c3ae2cc2b73b410628231a0c343990acfeb86b86b22d89fd45cebc112e8`，`operators.py` SHA256 `490101db5a0e4316e9b20f379dfc20d1b7a8e28bdda4cc61740288db70d3a921`。模型加载会检查关键权重缺失/错形。VisionZip 的 120 含 CLS；CDPruner 在 576 个投影后特征中选 144 进入 LLM。
- 源码固定为 lmms-eval `9a895c4424b71c65745cf260c6a6b25b25c3e428`、LLaVA `c121f0432da27facab705978f83c4ada465e46fd`；算法固定源码见各段链接。Vanilla（两种剪枝共享）的权重 `4481d270cc22fd5c4d1bb5df129622006ccd9234`；F144 `00087a79da8cfc2c1bdb797a1bb186ece02a3991`；MQT `089bfb3094e9c8c27c8cc557fc3e1a54bd3394ee`；TP144 `204173b35d1ada0e996aae72a445714a4704597a`；CLIP `ce19dc912ca5cd21c8a653c79e251e808ccabcd1`。MQT 在一份权重取前 144 个 query；TP 使用专用的 7B-144 权重及多层 CLIP 特征。[MQT 权重](https://huggingface.co/gordonhu/MQT-LLaVA-7b/tree/089bfb3094e9c8c27c8cc557fc3e1a54bd3394ee) · [TokenPacker 权重](https://huggingface.co/sunshine-lwt/TokenPacker-7b-144token/tree/204173b35d1ada0e996aae72a445714a4704597a) · [Fourier 权重](https://huggingface.co/whyisverysmart/Fourier-LLaVA-v1.5-7B-144/tree/00087a79da8cfc2c1bdb797a1bb186ece02a3991)
- 输入 revision 为 GQA `a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8`、ScienceQA `69dd4d6b67373d38f96a5badd5d24d0eb5bcdc50`、OCRBench `92a54bd1384387c178d5a07140a2d85e0a3d12e1`、DocVQA `539088ef8a8ada01ac8e2e6d4e372586748a265e`、RefCOCO `a5dff0b3194715fda69b2d6a0d2aaafb41eaa407`。UNC 复算工具以标准标注的 10,834 个（目标 ID，原始表达）多重集 SHA-256 校验成员，在核对 25,080 条原计分的七项指标后输出 UNC 两种计分的七项指标。已对 gpu39 实际产物运行通过。[RefCOCO 复算脚本](replay_refcoco_audit.py)

从含原始产物的 gpu39 环境执行 `python3 replay_refcoco_audit.py` 即可复算；程序只读文件，结果输出到标准输出。本报告和复算脚本位于 gpu39 的实验目录，与原始运行报告同目录。

