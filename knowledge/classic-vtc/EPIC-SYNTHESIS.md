# 视觉 token 压缩的五条演进主线

同一张图只给主干一个视觉位置，模型仍可能已经在前面几层读过全部图像。两个模型都保留 64 个位置，其中一个可以缓存后回答下一问，另一个会随问题重选。选择基线前，先画出**原图到答案的计算路径**，标出首次丢失信息的位置、文本首次看到图像的位置、每阶段的视觉长度，以及哪些权重见过压缩输入。下面用 17 篇增量论文和 5 篇重叠精读论文说明这四个问题如何改变实验解释。[22 篇索引](INDEX.md) · [结构化记录及逐表锚点](papers.jsonl)

文中带原页的机制、数字和条件取自 `primary-paper`。五条主线、控制变量与可证伪问题属于 `workspace-inference`。文中“直接比较”指同一论文列出对照行。“配读”连接回答相邻问题的工作。已有库中的 5 个 R2 身份只映射一次。[重叠版本映射](overlap-map.json)

## 一、保留哪些原位置：从注意力排序到集合覆盖，再到生成中补读

FastV 先让图像和文本一起经过早期 LLM 层，用注意力重排视觉位置，后层处理保留集。LLaVA-1.5-13B 在 K=2、R=50% 时，作者的四项均分在表中均为 73.6，视觉 token 相关理论 FLOPs 从 154.6B 降到 84.6B，约为原来的 55%；这支持所测短任务上的后层冗余。论文另在 A40 上测 A-OKVQA 单选输出，使用 K=0 的随机删减。做基线时，质量与耗时要回到同一个 K 和同一种评分规则。[FastV 表 1](../../../MLLM/raw/papers/efficiency/context-compression/FastV.pdf#page=10) · [表 4](../../../MLLM/raw/papers/efficiency/context-compression/FastV.pdf#page=12)

DivPrune 的贪心 max-min 选择使下一枚 token 远离已选集合。CDPruner 用当前指令为相似性核加权，再用条件 DPP 选一组视觉 token。CoverPruner 问的是另一个集合问题：保留的代表能覆盖多少被删位置，每个待覆盖位置应有多大权重？同一 LLaVA-1.5-7B、同样 64 个原位置，用注意力相关性直接取 top-m，TextVQA / POPE 为 51.9 / 73.0；把相同信号用作覆盖需求权重，结果为 55.6 / 86.1。这是同表拆开“打分信号”和“选择目标”的对照，能支持对选择规则的归因。若换成跨论文比较，还需复核 scorer、checkpoint 和实际删除点。[DivPrune 算法 1](../../../MLLM/raw/papers/efficiency/context-compression/DivPrune.pdf#page=4) · [CDPruner §3](../../../MLLM/raw/papers/efficiency/context-compression/CDPruner.pdf#page=4) · [CoverPruner 表 4](../../../MLLM/raw/papers/efficiency/context-compression/CoverPruner.pdf#page=7)

保留集还要经受任务、层深和生成时间三种变化。FEATHER 用指代表达定位检验早层裁剪的空间偏置，读图时应同时看 RefCOCO 系列与通用问答。Information-Horizon 在 LLaVA-1.5-7B 上逐层删除所有视觉位置，MME 到约第 16 层、TextVQA 到约第 24 层才接近各自参考表现。此时前层文本状态已接触图像。DSTP 则在一次生成内部触发补读，临时合并原保留集与新相关集，再回到基础集合。因而“第一步选得准”“靠前层融合后可删”“长回答中一直够用”各有独立的实验判据。[FEATHER 图 5](../../../MLLM/raw/papers/efficiency/context-compression/FEATHER.pdf#page=8) · [Information-Horizon 图 8](../../../MLLM/raw/papers/efficiency/context-compression/Information-Horizon.pdf#page=6) · [DSTP 图 2](../../../MLLM/raw/papers/efficiency/context-compression/DSTP.pdf#page=5)

**基线选法。** 冻结同一底座，比较随机子集、同一信号 top-k、视觉多样性、问题条件覆盖。锁定实际插点和每层预算，再按通用问答、定位、长生成分层。若优势来自问题条件，同图换问应改变所选区域，并在相应问题上出现可计数的收益；若优势来自覆盖，相同问题与评分信号下更换集合目标也应生效。

## 二、合并之后还剩什么：内容代表、上下文与位置身份

VisionZip 把最显著的原 token 与聚合出的上下文 token 拼接，在输入 LLM 前得到问题无关的表示。64 槽包含 54 个 dominant 和 10 个 contextual。其 LLaVA-1.5 表 1 的 11 项相对分均值，以完整模型各项为分母，直接接入为 94.0%，适配版为 95.2%。LLaVA-PruMerge 根据图像注意力分布选择代表，向代表汇聚邻近特征。它的图像主结果用了 LoRA，视频另列免训练设置，表 6 单独比较微调与直接接入。两篇均标为 `mixed_modes`，调用方还应在具体锚点选择相应训练臂。[VisionZip 图 3](../../../MLLM/raw/papers/efficiency/context-compression/VisionZip.pdf#page=3) · [54 + 10 的配置，补充表 6](../../../MLLM/raw/papers/efficiency/context-compression/S041-supplements/VisionZip-supplement.pdf#page=2) · [表 1](../../../MLLM/raw/papers/efficiency/context-compression/VisionZip.pdf#page=5) · [PruMerge 表 5–6](../../../MLLM/raw/papers/efficiency/context-compression/LLaVA-PruMerge.pdf#page=8)

PPE 在一个合并向量的不同 RoPE 维段写入簇内多个位置 ID。这给出了一个干净的追问：内容、成员分配和预算全部固定，仅改变位置编码，对定位与计数是否有帮助？EmbedLens 提供另一种诊断。在 LLaVA-1.5-7B 上删除作者识别的 dead 集合，四类指标均分为 53.7，原模型为 52.7，等量随机删除其他位置为 50.1。从中可以验证该集合的相对功能贡献；迁移时应重新寻找簇，再做等量删除，其补充材料在数个其他模型中未发现相同的重复簇。[PPE 式 5–7](../../../MLLM/raw/papers/efficiency/context-compression/PPE.pdf#page=5) · [EmbedLens 表 2](../../../MLLM/raw/papers/architecture/visual-interfaces/EmbedLens.pdf#page=5) · [补充 §C.1](../../../MLLM/raw/papers/architecture/visual-interfaces/S050-supplements/EmbedLens-supplement.pdf#page=3)

**基线选法。** 同一组代表位置设三臂：仅保留、向同一槽聚合内容、同一聚合内容再加多位置 ID。保持训练开放参数和样本暴露一致。分别报告可见目标覆盖率、计数误差、RefCOCO 定位与通用 VQA，才能区分区域消失、聚合混叠和位置编码失真。

## 三、少量槽位怎样读取图像：问题条件、嵌套预算与预融合

QueCC 的卷积交叉注意力让局部视觉块按问题聚合。论文先在固定视觉编码器、短输出的近似推理预算下权衡语言参数量和视觉长度，再单独测试学得的接口。OCR 对视觉预算更敏感，文本变长也会改变成本权衡。MQT-LLaVA 则学习一组有顺序的查询，在同一模型取不同长度的前缀。Vicuna-1.5-7B 上 256 / 16 / 2 槽对应原表 Avg 59.4 / 56.1 / 49.0；用户问题、可学习 query、预算索引在这里分别是文本输入、模型参数和选择规则。[QueCC 图 2](../../../MLLM/raw/papers/efficiency/context-compression/QueCC.pdf#page=5) · [图 3](../../../MLLM/raw/papers/efficiency/context-compression/QueCC.pdf#page=6) · [图 4](../../../MLLM/raw/papers/efficiency/context-compression/QueCC.pdf#page=7) · [接口图 7](../../../MLLM/raw/papers/efficiency/context-compression/QueCC.pdf#page=16) · [MQT 表 1](../../../MLLM/raw/papers/efficiency/context-compression/MQT-LLaVA.pdf#page=5)

LLaVA-Mini 给出拆解“一槽”的直接对照。保持送入主干的视觉槽为 1，把预融合从 0 层加到 4 层，MMBench 从 57.7 到 65.6，FLOPs 从 0.96T 到 1.96T。按接近的计算量读同表，0 层 + 64 槽为 62.1 / 1.79T，3 层 + 1 槽为 64.9 / 1.81T。文本提前读图是压缩系统的一条信息通路。HTC-VLM 的 CVPR 版则先组合 576 个连续视觉位置和 4 个离散语义位置，再由 mask 指定后续文本经单个槽读取。估算计算时应跟随算法实际构造的序列和掩码实现。[LLaVA-Mini 表 6](../../../MLLM/raw/papers/efficiency/context-compression/LLaVA-Mini.pdf#page=9) · [HTC-VLM 图 2](../../../MLLM/raw/papers/efficiency/context-compression/HTC-VLM.pdf#page=4) · [算法 1](../../../MLLM/raw/papers/efficiency/context-compression/HTC-VLM.pdf#page=5)

**基线选法。** 多轮应用同时保留文本无关的视觉表示、当前问题条件接口和文本预融合三种路径。固定同图问题序列，分别记一次图像编码、每问重新压缩、prefill、生成和缓存占用，再报告随问题数变化的每问均摊成本。内容准确率相当的两臂可因复用次数不同而改变优先级。

## 四、换一种表示：频率子空间、坐标与光学编码

Fourier Compressor 在每个特征通道沿空间网格做 DCT，截取低频块，用小网格 iDCT 交给下一模块。截断与逆变换均无新增权重，LLaVA 路线仍须适配 projector，指令阶段也更新 LLM LoRA。LLaVA-7B 从 576 到 36 个位置，原表 Avg 从 64.6 到 62.1，TextVQA 从 58.2 到 51.0。聚合分和小字识别给出了不同的损失幅度；探测某个方向的能量或线性可读性，需要再用相同题目的答案检验。[Fourier 算法 1](../../../MLLM/raw/papers/efficiency/context-compression/Fourier-Compressor.pdf#page=8) · [训练表 2](../../../MLLM/raw/papers/efficiency/context-compression/Fourier-Compressor.pdf#page=10) · [表 3](../../../MLLM/raw/papers/efficiency/context-compression/Fourier-Compressor.pdf#page=11)

Braco 明确将 Fourier 的早期题名 Fourier-VLM 纳入对照，另加低频坐标编码和从原始空间特征池化的分支。先固定保留子空间，在系数、iDCT、随机正交坐标间切换，检验表示的可学性；再从原特征补局部信息，才改变可用的信息来源。其共享训练协议下，LLaVA-1.5-7B、16 槽时 Braco / QueCC 的八项归一化均分为 94.0 / 93.9，全链 prefill 为 40.59 / 63.22 ms，仅压缩模块为 1.073 / 17.864 ms。共享协议便于比较该设置下的两种接口；比较原论文训练效率还要还原各自的数据、轮数和多预算训练方式。[Braco 表 1](../../../MLLM/raw/papers/efficiency/context-compression/Braco.pdf#page=7) · [§4.2–4.3、表 2](../../../MLLM/raw/papers/efficiency/context-compression/Braco.pdf#page=8)

DeepSeek-OCR 把文本页面当图像，经视觉编码再解回文本，压缩比的分子是参考转写经其 tokenizer 编码的文本长度，分母是 DeepEncoder 输出视觉位置数。Fox 英文页面中，在 64 个视觉位置下，600–700 文本 token 档（7 页）为 96.5% precision，1200–1300 档（4 页）为 59.1%；后一档增至 100 个位置为 87.1%。每档页数、文字密度、分辨率与转写评分界定了数字的外推范围。要研究自然图像的细节保真，可把它用作输入表示的边界案例，另选固定图像、固定视觉 encoder 的压缩器作主对照。[DeepSeek-OCR 表 2、实验设置](../../../MLLM/raw/papers/efficiency/context-compression/DeepSeek-OCR.pdf#page=10)

**基线选法。** 先固定截断与训练配方，只换保留子空间内的坐标；再固定总槽数，拿部分频率槽换成来自原图的局部槽。比较 OCR 与全局场景的成对得失。前一个对照检验下游的读取和学习，后一个对照检验为局部证据分配预算的价值。

## 五、同时设计前端和训练：算子排名如何随适配改变

FastVLM 从视觉编码器的多级下采样着手。给定像素数时，要同时记视觉编码耗时、输出网格和 LLM 成本。论文在 M1 Max 上把 CoreML 编码器与 MLX fp16 预填延迟相加估计 TTFT；不同分辨率、视觉编码器与训练数据的配置比较应归给整套系统。对已有固定 encoder 的剪枝研究，可以把它引作“改变前端”的系统对照。[FastVLM 架构](../../../MLLM/raw/papers/vision/representation/FastVLM.pdf#page=4) · [表 6](../../../MLLM/raw/papers/vision/representation/FastVLM.pdf#page=7) · [§4.1 设备、精度与测速边界](../../../MLLM/raw/papers/vision/representation/FastVLM.pdf#page=8)

训练会改变基线排序。LLaVolta 在 LLaVA-1.5-7B 上把各层处理的视觉 token 数相加，FastV 与平均池化均为 3,312。只在推理时压缩，十三项均分为 54.9 / 53.0；训练时加入对应压缩后，变为 57.0 / 60.4。Matryoshka Multimodal Models 的观察来自另一种控制：LLaVA-NeXT 每图块 9 槽，直接平均池化、单尺度续训、多尺度联合训练的 MMBench 为 45.45、65.29、67.35；同预算 DocVQA 单尺度 44.21、多尺度 43.52。一个 checkpoint 的预算弹性与某个任务某个预算的最优分可分别检验。[LLaVolta 表 3](../../../MLLM/raw/papers/efficiency/context-compression/LLaVolta.pdf#page=8) · [Matryoshka 表 2](../../../MLLM/raw/papers/efficiency/context-compression/Matryoshka-Multimodal-Models.pdf#page=7) · [表 4](../../../MLLM/raw/papers/efficiency/context-compression/Matryoshka-Multimodal-Models.pdf#page=8)

Rescuing Your Pruning 将密集续训后再剪与带剪续训放进同一张恢复归因表。以 Qwen2.5-VL-7B、LLM 层 PDrop、20% keep 为例，ATR 以原始 dense 为 100，直接剪、dense 续训再剪、带剪续训后剪分别为 65.1、72.5、87.5；同一 dense 续训模型不剪为 102.4。前两列差 7.4 个归一化点，后两列差 15.0 个点。该分解有底座、位置和方法条件，因此将此论文主桶列入 08 分析与基准。它对后续实验最重要的贡献，是为“适配救回了多少”给出可检查的参考状态。[Rescuing 表 2](../../../MLLM/raw/papers/efficiency/context-compression/Rescuing-Your-Pruning.pdf#page=8)

**基线选法。** 研究目标若是部署已有 checkpoint，保留直接接入的臂；若允许适配，从共同初始化安排 dense 续训、带剪续训，再用相同剪法和评分器评估二者。计入训练数据、训练步数、每样本的预算损失数、开放模块与 GPU 时间。检验训练成本回本时，把它除以目标部署期请求量，再与每请求推理差额比较。

## 八个会改变结论的实验细节

下表按工作区 §7 的顺序列出。论文行是已发表或固定预印本中的观察；“复用时”一列是针对未来实验的 `workspace-inference`。关于实现和数据切分的两行引用既有资产核查（`secondary-relay`）。本次只进行了文献及索引核验。

| §7 | 可定位的反例 | 复用时应保留的记录或对照 |
| --- | --- | --- |
| 1　预算 | LLaVolta 的 3,312 是层间求和，Matryoshka 的 9 是每个图块，DSTP 的基础保留集还会在解码时扩张。[LLaVolta 表 3](../../../MLLM/raw/papers/efficiency/context-compression/LLaVolta.pdf#page=8) · [Matryoshka 表 2](../../../MLLM/raw/papers/efficiency/context-compression/Matryoshka-Multimodal-Models.pdf#page=7) · [DSTP 图 2](../../../MLLM/raw/papers/efficiency/context-compression/DSTP.pdf#page=5) | 分别写每图或每图块的入口长度、逐层长度与解码峰值，动态方法另记触发比例和持续步数。 |
| 2　可比性 | ZOO-Prune 自文表 1 中，LLaVA-1.5-7B、192 槽、GQA 为 60.03，对照 DivPrune 为 59.97。0.06 个点是该表的差值，跨表排名仍缺基线运行来源和重复不确定性。[ZOO-Prune 表 1](../../../MLLM/maintenance/research/visual-token-compression-research/pdfs/01-pruning-selection/2026-CVPR_ZOO-Prune__R2-CVPR-36254.pdf#page=6) | 固定 checkpoint、图像分辨率、模板、切分、采样和评分器。把引用的历史行与本次同协议重跑的行分别标出。 |
| 3　首次压缩的位置 | LLaVA-Mini 的 1 个显式槽可伴随 0 或 4 层预融合，文本携带的视觉信息与计算随预融合变化。[表 6](../../../MLLM/raw/papers/efficiency/context-compression/LLaVA-Mini.pdf#page=9) | 画出首次缩短前后的视觉和文本路径。分别做等槽、近等 FLOPs 的对照，记录预融合成本。 |
| 4　训练暴露 | M³ 单尺度/多尺度在 9 槽下的 MMBench 排序与 DocVQA 相反；Rescuing 表 2 则区分数据暴露收益与带剪训练的额外收益。[M³ 表 2](../../../MLLM/raw/papers/efficiency/context-compression/Matryoshka-Multimodal-Models.pdf#page=7) · [Rescuing 表 2](../../../MLLM/raw/papers/efficiency/context-compression/Rescuing-Your-Pruning.pdf#page=8) | 从同一初始化对齐训练样本、步数、开放模块，同时列出多尺度每样本的损失项数与训练算量。 |
| 5　默认权重与补丁 | 既有静态核查发现 Fourier 的 LLaVA 示例默认载入原始权重。已训 144 槽配置还需显式指定 `reserve=12`；Qwen processor 补丁会影响同一类的其他实例。[固定代码版本与文件定位](../../../MLLM/maintenance/research/2026-11-14-fourier-questions/assets.md) | 两臂各起进程，记实际权重 revision、补丁符号，在同一输入上观察送入模型的张量形状。 |
| 6　同图多问与评分 | 固定版 POPE popular 每图 6 问；已有实验卡指出按行截取会拆图，按位置配对也容许错行评分。[POPE 资产与评分器](../../../MLLM/maintenance/research/2026-11-14-fourier-questions/assets.md) · [E1 切分与 ID 约束](../../../MLLM/maintenance/research/2026-11-14-fourier-questions/experiments.md) | 先按图划分开发/测试，再保留图内全部问题，校验问题 ID、图像 ID、标签和顺序。用这些配对研究问题条件压缩。 |
| 7　速度 | FastV → FastV+DSTP，Qwen3-VL-4B 的每例时间 119.35→102.55 s，但 24.99→24.11 token/s，平均输出 2931.7→2412.7。InternVL3.5-8B 的每例时间反从 9.14 到 9.99 s。两组基础保留率均为 33.3%。[DSTP 表 4](../../../MLLM/raw/papers/efficiency/context-compression/DSTP.pdf#page=14) | 等后端、精度和批量测 encoder、压缩器、prefill、decode、总时间。同步交付质量和生成长度，吞吐另测。 |
| 8　细节恢复 | VisionTrim 同一 64 槽条件下，向原 token 增补文本引导表示，TextVQA 由 52.6 到 56.0。附录图 7 展示年份 18→12，也有品牌仍答错的例子。[表 7](../../../MLLM/maintenance/research/visual-token-compression-research/pdfs/06-hybrid/2026-ICLR_VisionTrim__R2-ICLR-10011500.pdf#page=8) · [图 7](../../../MLLM/maintenance/research/visual-token-compression-research/pdfs/06-hybrid/2026-ICLR_VisionTrim__R2-ICLR-10011500.pdf#page=15) | 在相同题目列出两臂都对、都错、错→对、对→错。净提升用全部样本作分母，原正确项保留率以原正确项作分母。 |

## 2026–2027 选题与基线决策

以下是可被结果推翻的选题条件（`workspace-inference`）。只把已核材料能界定的问题列入表中；新颖性、代码可用性与收益仍待各自验证。

| 研究问题 | 能辨别解释的最小协议 | 何时放弃当前解释 |
| --- | --- | --- |
| 同图多问中，公共视觉表示加少量按问补充槽能否兼顾细节和复用？ | 以 VisionZip 的全图共享分支、CDPruner 的按问选择、固定随机补充为参照。总入口槽数相同，配对相同图片问题，按每图问题数报告准确率和摊销延迟。 | 按问补充相对随机没有稳定的成对净收益，或编码虽复用而总耗时随问题数始终更高。 |
| 在强压缩下，OCR 损失主要来自截去的方向还是下游难以读取？ | 以 Fourier 作统一低通基线，按 Braco 设计在同一保留子空间换坐标，再对比相同总槽数的局部补充分支。保持训练数据和模块一致；分开看探针、任务正确率与训练曲线。 | 换坐标只改善早期收敛，最终 OCR 持平，则解释限于优化速度；同预算局部补充若只改探针分，应收窄任务收益结论。 |
| 何时值得在解码中重读图像？ | 固定 prefill 选择器和初始集，比不补读、固定时刻补读、DSTP 触发补读。匹配或记录累计额外视觉 token×步，分别测短事实题和长答案。 | 等额外计算的固定补读即可达到同样质量；或真实请求收益只由答案长度变化解释。 |
| 单一预算的精调能否替代联合预算训练？ | 平均池化同时做直接接入、dense 同暴露续训再池化、单预算带池化训练和多预算联合训练；按每图块预算复测 MMBench 与 DocVQA。可再用 MQT 的嵌套查询检查结论是否依赖池化。 | 排序随任务或预算翻转时，只报告适用区间；额外数据已解释的恢复应归给数据暴露。 |

对应的 2026 一手比较各有用途。Braco 表 1 提供同平台重训的接口对照，HTC-VLM 检查槽数与实际信息路径，PPE 检查位置编码，Information-Horizon 与 EmbedLens 分别提供逐层删除和输入集合删除。新选题先选匹配干预位置的一个主对照，再用其余论文检查边界。论文年份和相同的 nominal K 都不足以决定谁是实验对手。[Braco 表 1](../../../MLLM/raw/papers/efficiency/context-compression/Braco.pdf#page=7) · [五篇映射与固定原件](overlap-map.json)

## Batch 3 独立审计与纠错链

**实质审查。** 审查者从独立上下文读取交付物，再打开本地原 PDF 核对表头、配置、单位、比较对象及页码。以下各行的改动均回到其所列原页或上游脚本复核。无需复现实验即可核对表中数字；这些数字保留论文所报的测量口径。

七篇重点抽查的原页如下，页码均从各自 PDF 首页起算。

| 原件 | 独立复核范围 | 核心判据 |
| --- | --- | --- |
| S040 FastV | 主文 pp.8–10、12，补充 p.3 | 注意力质量与随机入口测速的 K 值分别核对。 |
| S036 Fourier Compressor | pp.8、10–13，算法 1、表 2–5、图 5 | 分开核对无参算子、训练过的权重、Qwen 的平均长度和 LLaVA 的固定长度。 |
| S041 VisionZip | pp.3–5、7，补充 p.2 表 6 | 54+10 的槽位配比、直接接入与仅调 projector 的相对分逐项回读。 |
| S044 LLaVA-PruMerge | pp.4–8，补充 p.1 算法 1 | 图像 LoRA、视频免训练、表 2 roofline 估算均按各自配置记录。 |
| S053 LLaVA-Mini | pp.5–6、9、22，表 6、12–14 | 在等槽和相近 FLOPs 下分别比较。表 12 同时移动预融合和压缩位置。 |
| S051 Rescuing Your Pruning | pp.4–6、8、10、17–18，表 1–3、附录 A | 四状态 ATR 以原 dense 归一化；按原表核实 LLM 阶段延迟与整机 TTFT。 |
| S033 DeepSeek-OCR | pp.5–6、9–11，表 1–3 | Fox 的 64 / 100 个视觉位置、文本长度分档与转写 precision，和 OmniDocBench 的编辑距离分别核对。 |

| 审查对象 | 原记录或易混读法 | 原始证据与修订 | 状态 |
| --- | --- | --- | --- |
| S033 · Fox | 锚点和综述使用文本/视觉之比，限制说明却把文本 token 长度写成分母。 | 表 2 的倍率是参考转写 token 数 ÷ 64 或 100 个视觉 token。页面按真值文本长度分档，转写 precision 另列，已统一三处措辞。[p.10 表 2](../../../MLLM/raw/papers/efficiency/context-compression/DeepSeek-OCR.pdf#page=10) | verified |
| S040 · FastV | 用表 4 实测时延解释表 1 的 K=2 质量。 | 13B、K=2、删 50% 的质量与理论量留在表 1。A40 单选测速使用 K=0 随机入口删减，另列 0.539→0.341 s 与同组 82.0→80.5。表 1 的 FLOPs 单位按表头记为 B。[p.10 表 1](../../../MLLM/raw/papers/efficiency/context-compression/FastV.pdf#page=10) · [p.12 表 4](../../../MLLM/raw/papers/efficiency/context-compression/FastV.pdf#page=12) | verified |
| S051 · 3.49× 的归属 | 既有综述把 3.49× 概括成 LLM 压到 10% 后的加速。 | 原表 E70+P10 同时采用 encoder ToMe 和 projector AIM，此时 LLM 阶段 24.38 ms（3.49×），TTFT 138.61 ms（1.54×）。单独 P10 时分别为 25.15 ms（3.38×）和 154.54 ms（1.38×）。两组已独立登记。[p.10 表 3](../../../MLLM/raw/papers/efficiency/context-compression/Rescuing-Your-Pruning.pdf#page=10) | verified |
| S036 / S037 / S039 / S041 / S044 / S046 · 图表链接 | 范围标签曾指向单页；PruMerge 的式 4 写在前一页。 | Fourier 的质量锚点指向表 3；QueCC 图 2、3、4 分别指 p.5、6、7；HTC 图 2 和算法 1 分指 p.4、5；VisionZip 图 3 指 p.3，54+10 的组成补到独立补充 p.2 表 6；PruMerge 式 4 定位到主文 p.5（印刷 22861）；FastVLM 的表 6 与测速环境分指 p.7、p.8。[VisionZip 补充表 6](../../../MLLM/raw/papers/efficiency/context-compression/S041-supplements/VisionZip-supplement.pdf#page=2) · [PruMerge 式 4](../../../MLLM/raw/papers/efficiency/context-compression/LLaVA-PruMerge.pdf#page=5) | verified |
| 17 条贡献角色、238 条 benchmark 使用记录 | 上游 schema 接受自由文本，但构建脚本会按 role 分组。长篇说明作 role 会拆散同类。 | 贡献角色采用四会库已有词表，方法 13 条、混合贡献 3 条、分析诊断 1 条。benchmark 的主评测/辅助角色单列，原有用途与表号说明保存在 evidence_note。校验器现从 473 条实际记录取得这两套词表。[上游分组逻辑](../../../MLLM/maintenance/research/visual-token-compression-research/scripts/build_views.py) | verified |
| 原件指纹 | 若直接复用来源登记哈希，会错认当前带批注的本地 PDF。 | 提取器分别保存登记和实测 SHA；S036 / S037 页数仍为 17 / 18。重叠项 Braco 的 26 页逐页提取文本一致，文件 SHA 不同，两库身份映射保留此区别。[重叠映射](overlap-map.json) | verified |
| S043 / S052 · `venue` 大小写统一 | 17 篇增量中同时存在 `NEURIPS`（S038）与 `NeurIPS`（S043、S052），按 `venue` 拼表分组时会分裂。 | 对齐四会库全大写规范，将 S043 与 S052 统一为 `NEURIPS` 并同步更新 `research_id`、逻辑路径与索引表；在校验器锁定规范 `VENUE_VOCAB` 白名单。[22 篇索引](INDEX.md) · [校验脚本](scripts/validate_classic.py) | verified |
| S051 · `08` 桶口径与前缀清理 | S051 原在 `08-analysis-benchmark` 下对 `compression_location` 等 5 轴填了具体值，拼表按非 `na_non_compressor` 过滤时会混入方法分母；另有 6 条 `mechanism_note` 带冗余 `primary-paper｜` 前缀。 | 核对四会库 94 篇 `08` 桶均对除 `task_coverage` 外的 12 轴填 `na_non_compressor`，故将 S051 对齐该口径并在校验器锁定 `08` 桶不变量；评测涉及的位置、算子与成本仍保留在 `mechanism_note`、`updated_modules` 与基线锚点中，并清理 6 条冗余前缀。[结构化记录](papers.jsonl) · [校验脚本](scripts/validate_classic.py) | verified |

**结构审查（2026-11-29）。** 独立复跑 `python -B knowledge/classic-vtc/scripts/validate_classic.py` 返回 0 error。17 个增量身份各出现一次，全部通过 13 轴枚举、原件路径、实测 SHA-256、字节数、页数及定位格式检查。对 473 个库内 PDF 重新计算哈希，并以规范化标题补查跨版本重叠，增量命中数为 0；另有 5 条已知映射。17 条记录共含 62 个基线锚点及 238 条 benchmark 使用记录（218 条 main、20 条 auxiliary）。抽改输入的反例验证亦覆盖非法枚举、失效原件指针、越界页码、篡改字节数/页数/SHA，以及故意制造的库内同名/同 SHA。

**写入边界。** 前后逐项对照 MLLM 全部 25,490 个文件的相对路径与 SHA-256，一致。`2026-vtc-landscape.md` 两次 SHA-256 均为 `0bf8be1fc2a52f5765333a5758bf9b5e1cf34bb400133c4bc65d7d928c3a9089`。从当前 AGENTS.md 移除新增入口行后，字节哈希与任务开始时一致。索引的 22 个编号、笔记和主 PDF 链接均已核对。
