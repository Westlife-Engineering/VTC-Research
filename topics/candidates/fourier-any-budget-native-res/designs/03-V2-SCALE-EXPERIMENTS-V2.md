# 两级多卡验证协议 · 路 1 V2

**状态**：Tier 2 静态设计，`not-run`。以 Qwen2.5-VL-7B 做可证伪的 Pilot，整套主实验由自然文档证据、端到端成本和训练可比性共同决定。以下命令均为 `unverified`，估算均须在授权硬件上用实际吞吐替换。

## 固定资产与接口

2026-12-01 只读查询模型/数据仓库 revision、配置和文件清单，未下载权重或数据。候选 runner 尚待实现。下表链接锁定快照。

| 资产 | 用途及静态状态 |
| --- | --- |
| Qwen2.5-VL-Instruct [3B](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) · [7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) · [32B](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct/tree/7cfb30d71a1f4f49a57592323337a4a4727301da) | 3/7/32B 同家族差中差。每个宿主分别训练同一套跨预算权重；初始模型、适配参数、冻结范围和模板头随机种子在同规模各臂配平。 |
| Qwen3-VL-Instruct [8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/config.json) · [32B](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct/tree/0cfaf48183f594c314753d30a4c4974bc75f3ccb) | 跨架构复核。8B 的三路视觉索引为 8/16/24，主路语言宽度 4096，36 层、8 个 KV 头、head dim 128。32B 读取各自 config，不能复制 8B 数值。 |
| Transformers 4.57.3 `47b0e478f324b54f177ea7998a0791870fdd0324`；[Qwen 参考训练入口](https://github.com/QwenLM/Qwen3-VL/blob/96588727e44c78b25ba03ea03b8e12f7e64fd0da/qwen-vl-finetune/qwenvl/train/train_qwen.py) · [ZeRO-3 配置](https://github.com/QwenLM/Qwen3-VL/blob/96588727e44c78b25ba03ea03b8e12f7e64fd0da/qwen-vl-finetune/scripts/zero3.json) | 继承 [V1 固定原生符号](03-FIRST-PROBES.md)，另核 `train()` 的 2.5/3 分支、LoRA 与 Trainer 入口。指定 SHA 的官方脚本可参考。候选需另接真实频谱投影、逐页游标、KV hook 与 scorer；版本间兼容未验证。 |
| [LLaVA-OneVision-Data](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-Data/tree/7ca5e5bf8b2006d5dfa0549756198474f0897f63) | 只取可溯源训练配置。按原始图像/文档分组去重，再与所有开发、封存集排重，记录 config、split、行 ID、图像与标签哈希。公开集合总条数不作为此切片已就绪的证据。 |
| [DocVQA / InfographicVQA](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA/tree/539088ef8a8ada01ac8e2e6d4e372586748a265e) · [TextVQA](https://huggingface.co/datasets/lmms-lab-encoder/textvqa/tree/9c0699cd19768ac5ab97568f6b3cbac4c0062884) · [OCRBench v1](https://huggingface.co/datasets/echo840/OCRBench/tree/92a54bd1384387c178d5a07140a2d85e0a3d12e1) | Doc/Info 分别选原配置 validation、ANLS；TextVQA 用多标注官方口径，OCRBench 按官方任务分项计分。每题保留单位、同输入密集模型结果和两方向翻转。 |
| [RefCOCO](https://huggingface.co/datasets/lmms-lab/RefCOCO/tree/a5dff0b3194715fda69b2d6a0d2aaafb41eaa407) · [GQA](https://huggingface.co/datasets/lmms-lab-encoder/GQA/tree/a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8) · [MuirBench](https://huggingface.co/datasets/MUIRBENCH/MUIRBENCH/tree/4c393cffc985c77d28de3b9045e2e5186920df80) | 分别报框 IoU≥0.5 命中、普通问答准确率、多图 MC 准确率。坐标从原图映射，经指定评测规范解码。同图多问、多图配套问题为一簇。 |
| [MMLongBench-Doc](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/tree/2ff6aa9237fc777b6627dc57a486e9225ac5fb86) · [作者评估入口](https://github.com/mayubo2333/MMLongBench-Doc/blob/d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384/run.sh) | 仓库含 PDF 与证据页，页码已修订。HF 名为 `train` 的这一份评测数据整份封存；单页、跨页、不可答分列。原入口调用答案抽取服务，固定抽取器、版本、提示、温度与失败率后才称官方协议；无外部服务时离线盲评另列。 |
| [MP-DocVQA 作者说明](https://huggingface.co/datasets/rubentito/mp-docvqa/tree/71b580bef5684dc1669270f64e37e8f9ea826df2) · [实际领取入口](https://rrc.cvc.uab.es/?ch=17&com=tasks) · [SlideVQA](https://huggingface.co/datasets/NTT-hil-insight/SlideVQA/tree/e780ea258d734958befbfaed19fa059584642ca8) · [SlideVQA 官方 scorer](https://github.com/nttmdlab-nlp/SlideVQA/blob/0d4168a935d60b0b218097205a02fb1133c8bead/evaluate.py) | MP-DocVQA HF 卡仅 README，真实包须由门户取得并固定 hash，与单页 DocVQA 重叠的原页须跨任务排重。SlideVQA 发布为 gated；作者函数 `evaluate_f1_em_qa` / `evaluate_f1_em_es` 分开评分，页号自 1 计。50–100 页用真实长 PDF 分桶，MP-DocVQA 最多 20 页，不以复制页面凑长度。 |
| [统一 lmms-eval 任务树](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/05842777298da5a9b2e1aea3a50518e79a420786/lmms_eval/tasks) | 固定 prompt、原始评分脚本、解码种子/长度、逐样本 ID 后对齐。资源为 `requirements-listed`；远程元数据可见，目标机器权重、数据、权限与实际日志均未核实。 |

## 训练数据与不可见信息

首选 [DocAttriBench 作者数据快照](https://huggingface.co/datasets/aimagelab/DocAttriBench/tree/184aecba09fdc4563fa93378656aea947f5c643a)，配置 `doclingmatix/train`。作者数据卡列 139,632 条，字段含 query、answer、image_path、source_dataset、归一化 bbox 和类型，框由 MAPPET／模型自动归因。规划取 50,000 条可解析、有有效证据框的指令；先按真实来源文件、原始图像、文本/hash 及近重复页面归组，查余量再固定 manifest。构造干扰页时用其它同切分来源，另标“合成多页训练轨迹”。模型只在教师损失中见真框，推理不传真页、真框、答案、未读频谱或高分 OCR。不得将框自动标签当成人工金标。若 50k 不能满足可追溯、去重条件，暂停该训练协议；训练集合与 MMLongBench-Doc、MP-DocVQA、SlideVQA、RefCOCO 等自然评估集做跨来源排重。数据卡的容量只说明候选池大小。通用语言保持的 OneVision 配方仅属独立扩展，须同臂更换并重新对齐样本及成本。

开发集从独立来源保留自然多页题，人审页/框与模板目标对齐，重复表头、局部字形、跨页合并和不可答各有标记。同模板多锚或同图多问，以文档为最小拆分单位。封存测试不调阈值；报告覆盖到的页数桶（1、2–19、20–49、50–100）和实际原生槽数量。未覆盖桶标缺数。每臂记录与 dense、另一臂配对的对→错/错→对、按图/文档簇 bootstrap 的区间，另外报告证据命中仍答错的情形。

**实现缺口。** 官方参考 trainer 的 LoRA 分支冻结基座后挂 q/k/v/o，训练时置 `use_cache=False`。主 Pilot 可冻结 ViT、训练新的读出/模板头与语言 LoRA；这个宿主会更新。若联合开放 merger 或 ViT 中后层，则须自定义参数组并逐项断言梯度；Qwen3 深层特征读出亦需新接线。训练时可用相同固定轨迹的常规 causal SFT；在推理适配器上另测物理 KV。代码状态对官方入口为静态已核，对候选实现为 `unchecked`。[固定实现](https://github.com/QwenLM/Qwen3-VL/blob/96588727e44c78b25ba03ea03b8e12f7e64fd0da/qwen-vl-finetune/qwenvl/train/train_qwen.py)

## Tier-P　两张 80 GB 卡，先试能否否决主方法

**P0，先问模板是否有用。** 配对原生特征，先训一个共同的小模板头，取自然开发题的全读模板定位结果作为代理上限。测试所有合法锚的 FP64 全读与各整数前缀（含半对、DC、Nyquist、页边与空页）；正界必须包住真实分差，计入浮点误差后的安全边距。对照含优化局部原格相关及紧界、Walsh 双界、Haar 残差、Lanczos 缩图、固定 DC 的随机正交基和学习查询。同一真实文档切片做候选页召回、正确证据排名、认证覆盖率和实际时间。跨页比较用两页的单锚上下界，并单列多跳与不可答文档。登记两类相反的人工页，仅用于检查信息访问与符号。

**预登记的决定规则（workspace-inference）。** P0 的有标注自然题全读证据页召回至少 80%，穷举检查不出现越界；在有效非空、非平手自然题中，至少 20% 可在读至 25% 槽前认证正确的全读代理排名。以至少 90% 完整代理召回为共同工作点，相对最强空间/Walsh 对照，付费槽中位数或实际路由时间至少改善 10%。P0 的代理门通过才进入 P1。完整代理排错、只在空页或合成例满足、区间普遍拖到全读，记录失败原因。不得以更换模板/放宽分母后在同一封存集追认结果。

**P1，50k 指令的共同 SFT。** 五个主臂依次为 Fourier、保留父节点并可追加局部原格的空间残差、逐档空间池化、优化 Walsh、固定 DC 的快速随机正交基。随机臂使用锁种子的实正交变换和与其相符的模板投影；保留 DC 后可在零均值空间用预固定 Givens/蝶形正交层实现，记录实现、混合深度和种子。冻结原生视觉塔，BF16 语言基座加 rank-16 LoRA（q/k/v/o）、等容量读出和模板头，各跑同一 50k 一轮。指定页数 \(P\) 时用 8P 个概览槽，另加 0/64/192/448/960 个实际槽，按段分配、页长不足则记录实现的实际 K。页/指令标记、问题、推理、答案均占语言位置。控制**每臂所有实际训练位置平均 512**，p95 ≤1024、逐例上限 1536；以实际分布验证，超上限不截掉真证据再报原任务分。五臂共享同数据序、像素、预算抽样和训练次数。低像素原生对照另以最快视觉塔作端到端参考，学习前缀与低像素的完整匹配训练见 S。P1 结论限于已经同训过的对照。

**质量和时延门。** 主判据在自然多页共同证据命中率不退化（证据页召回差的一侧 95% 下界 ≥0）的条件下，至少有一项成立：（a）相同端到端时间下答案高 ≥2 个百分点；（b）答案非劣界 −1 pp 下，完整请求 p50 降 ≥15%。p95 延迟增幅上限 10%。比较对象预定为开发集最强空间方案，在封存集冻结；同时公开其余各臂与读字、定位、通用 VQA、长 CoT 的单项退化。文档簇 bootstrap 给出配对的 95% 区间，正式主检先验锁定两条择一成功路径：对 (a)/(b) 各用 Bonferroni 单侧 97.5% 界（整体 α=0.05），路径内部所有共同门均须过界；探索性任务的 95% 区间另标。置信精度不足时仅报未定；只改平均数或样本少而区间跨阈值记“未定”，预算没有自动顺延。先导以约 128 道分簇开发题比 5 臂×5 档；冷/热计时先在 48–64 份文档的两个工作点跑，包含真实长页与短页，并按实际可评数公开。封存集规模由开发集的簇方差预定，先导没有统计力时不启动 S。

**路径正确性与归因锁。** ① 短档直接回答，② 固定相同旧 KV 只处理追加段，③ 从零按与②相同的完整轨迹 prefill，④ 全部证据前置再提问。②与③强制相同的请求标记、输入、位置、mask、权重、历史文本和 DeepStack 注入；在每层 hook 检查旧槽实际 Q/K/V 投影或写入数为 0，记录旧缓存物理写计数、hash 与末步 logits。固定后端时以 FP64/FP32 小模型先标定数值误差，在 BF16 上以冷/冷复算抖动和预注册容差分开报告；hash 相等本身不能证明省掉计算。B/C 不能访问不同的已生成文本再比较。端到端自由解码另算。⑤ 固定路由轨迹换 reader，固定 reader 换 router，并设相同表示兼任两者的空间臂；任何交叉额外读取、路由侧信息与模板图访问全部计费，明示“oracle 诊断”或“可部署”。每档与双专训的对比留到 S-wide。

**P 的费用（estimate）。** 50,000×512＝25.6M 实际训练位置/臂，冻结基座 LoRA 近似 \(4\times7.6\mathrm B\) FLOPs/位置；每卡有效 55–75 TFLOP/s 假设，另加 20% 头/运行余量，单臂约 **3.46–4.72 GPU·h**，五臂 **17.3–23.6 GPU·h**。两张同型卡各跑一臂，三波，慢臂上限 5 小时。P0、缓存准备、正确性与评估最多另占 8 小时墙钟，两卡预留 **≤46 GPU·h／≤23 小时墙钟**，硬停 24 小时。单张卡仅承诺 P0 和 smoke，不承诺完整五臂。实测首段若超出单臂 5 小时或评估预算，冻结结果并记“不可按方案验证”，不得删主对照后宣布通过。

**静态显存与存储（estimate）。** 7B/8B BF16 权重约 16–18 GB，适配参数/优化器约 0.4–1.5 GB，短序列微批 1 的激活约 10–20 GB，临时缓冲约 8–16 GB，预估合计约 35–56 GB/卡。在 BF16 GQA 下 \(2Lh_{kv}d_h b\) 给出 7B 每物理槽 57,344 B（28 层、4 KV 头、128 宽）；8B 为 147,456 B（36 层、8 KV 头）。100 页×8 槽仅是视觉概览，不含问题、新段、输出和分配粒度。按最多 50k 唯一页、均 512 个原生格、3584 维 BF16 暂存一次，约 184 GB；预留 250–350 GB 临时存储，实际按去重页/维度与中间缓存数重算。所有臂同享冻结特征时，原图提取的绝对成本及摊销另报。推理冷启动始终重新计入完整的 ViT，另报同页后续问答命中率和读取带宽。

## Tier-S　按完整对照计费

资源假设为同一硬件组的 4–8 张 A100/H100 80GB，启动条件是 P1 的自然题门槛通过、资产可访问、必要运行获授权。每臂仍为 50k，平均 1024 语言位置（51.2M），BF16、微批每卡至多 1、梯度累积、activation checkpointing、FlashAttention、分桶，序列上限 4096，按有效标签算损失。开放 ViT 最后四层的适配器、merger 与语言 rank-32 LoRA；各臂相同初始化与 trainable manifest。短输出报固定 32/128 token 计时；长 CoT 按自然长度及固定 256/1024 输出对照，超限/提前结束单列。训练序列上限与 50–100 页冷推理分开。

| 矩阵 | 训练任务与能回答的问题 | 成套费用（estimate） |
| --- | --- | --- |
| S-core | 6 臂（Fourier、可追加空间残差/局部精读、空间池化、Walsh、随机正交、学习查询）× Qwen2.5 的 3/7/32B 与 Qwen3 的 8B，一种子，共 24 个完整训练。先问同家族 3/7/32B 的表示差值，8B 作架构复核。 | **354–631 A100 GPU·h**，含下述 20% 开销。8 卡满载理想约 1.8–3.3 天，拓扑、排队和不满载会上浮。 |
| S-wide，包含 core | 5 个宿主（再加 Qwen3-32B）×8 臂（再加同训原生降像素、同频率子空间/顺序控制）；7B 的 6 核心臂再跑一独立种子。7B 的 Fourier 与最佳空间臂各训低/中/高三专档，另将相同总曝光分流给三档专训。共 58 次作业，约合 54 次同曝光完整臂。 | **886–1,562 A100 GPU·h** 或 **443–781 H100 GPU·h**（后者另假设该拓扑每卡持续 100–160 TFLOP/s），含 20%。两套范围是替代硬件估算，不能相加。8 H100 的理想墙钟约 2.3–4.1 天。 |
| 归因与外部方法 | 共享三个 K 比每档给足 50k 的专训，又比全家族合计 50k 的分流专训，记录分档更新与发布权重总量。原版 Braco、EPIC、Sparsity Forcing 按其公开权重/原协议评分，列出初始化/样本、目标、算力和宿主；能同宿主移植的同配方重实现另留经费。 | 上述矩阵不含额外 RL 训练、外部论文的端到端重训或额外 DeepStack 消融；必须随主张另列。Sparsity Forcing 单一 7B 配方已报 883 A100 GPU·h，不能藏进数百小时核心矩阵。 |

**估算公式。** 以模型参数 \(n=3,7.6,8,32\) 十亿计，对每个完整 S 臂用 \((4+2f)(n\,10^9)\times51.2\,10^6 +(0.3\text{–}0.7)\,10^{18}\) FLOPs。取按参数加权的激活重算比例 f=0.5；P 的短序列假设不做完整块重算，若不成立重新计价。后项是视觉/注意力/桥接/路由的工作量占位（要求冻结视觉前段复用或另收整塔重跑成本）；以 50–80 TFLOP/s/A100 的待测有效吞吐换算，各臂依次约 **3.71–8.16、7.80–14.70、8.15–15.27、29.49–49.40 GPU·h**。core = 1.2×6×四项和；wide = 1.2×[8×(四项和＋第二个32B)＋14×7B]。20% 是缓存/评测/重启余量，五种模型的短跑必须校准各自拓扑。长文档 ViT 重于此假设时按实际成本重新判门。S 的 7/8B 预计 40–63 GB/卡；32B 的 BF16 权重约 64–68 GB，总分 4 卡保留约 16–17 GB/卡，参数聚合 3–7、适配参数/优化器 0.5–2、激活 14–28、通信/分配器 8–14 GB，合计约 42–68 GB/卡。峰值 allocated 目标 <72 GB，reserved 与设备整机占用另报。切勿把 4 卡峰值直接按比例换算至 8 卡。常规全参 Adam 状态在 32B 约 512 GB（按 16 B/参数），该矩阵采用分片 LoRA。

**公平核验。** 冻结同一图像/文档列表、像素桶、相同物理与有效 token、每档监督答案位置、步数、数据顺序、采样、教师和生成轨迹方案。性能归因要求总有效 FLOPs 偏差 ≤5%、同型设备上的训练 GPU·h 偏差 ≤10%，实际测量计教师前向、生成、筛选和失败重试。另作等成本训练前沿（只能用有价值的计算），不可同时配平时把等曝光与等成本分表并撤回三重匹配的因果说法。SFT、同教师 KL、同奖励 GRPO 各允许双方获得相同训练；奖励可为正确性减实际新增槽/时间的固定代价，按题组设正确性门；同步记每题 rollout、实际生成 token 与 reference/teacher 次数。固定预算（强制停/继续）与模型自选停止分别评分，不能用 RL 的总增量替代表示效应。比例、预算、种子或缺数据造成的退出在日志留痕。

### 复议后的预算优先级和运行合同

整个 P 为 1.28 亿个实际训练位置。若 2 卡共用 24 小时且平均长度 512，端到端至少约 741 个实际位置/卡/秒；留 20% 时间给缓存、校验和评估，训练段门槛约 926 个位置/卡/秒。这只是总量下界。五臂排三波，最慢的完整臂仍要满足 5 小时门槛。全套并行必须计未满载时间；遇 OOM、缺数据或时间不足时停止并保留已完成的臂，不能去掉优胜空间基线。128 例在 paired disagreement=15% 时、若先近似作独立样本，95% 半宽约 6.7 pp；达到约 ±2 pp 需约 1,441 个独立单位，文档内相关还会扩大区间。正式 S 按开发数据方差规划，必要时约 1,500–2,000 个有效独立单位或更多；自然集合不足则报告原始区间，保留“未定”。

**若总额度只有数百 A100 GPU·h，先检验 7B，再谈规模。** 把本来投给扩展机型的额度挪给 7B 同训原生缩图、最强空间臂、随机基复验、一个预定外部对照（首选同宿主移植 EPIC）；先固定余量再增配。例：两臂 7B（EPIC 式弱压缩教师的空间与频谱）如果教师另加一次与学生等长的前向，可在 7B 单臂 7.8–14.7 h 基础按实测教师开销另加，预算另外列项。发布权重系统比较与等成本移植分开。声称超过 Braco、EPIC、Sparsity Forcing 中哪一项，就须对该项完成可比实验；若同一预算无法承担，减少主张，完整主实验维持暂缓。两种专训、额外种子与昂贵后训练分别公开支出。P、S 不默认共用 checkpoint，只有模型、输入、配方和统计重复完全一致才可扣除重复费用。

命令为未来实现约定。下列 `spectral_vqa` 模块与 `pilot.yaml` / `scale.yaml` 当前均待实现、封存与审核，未在目标机器执行（`unverified`）。位置/特征 sanity 需在开启昂贵训练前通过。日志以外部运行根的 `<run_id>/` 收纳 input manifest/hash、config、commit、采样轨迹、逐样本预测、计时、显存与 profiler、stdout/stderr，按运行记录实际命令和退出状态。

```bash
# unverified · 候选 runner 接线后的 P0、P1 单臂与 S 单臂示例
python -m spectral_vqa.audit --config pilot.yaml --task full-read-and-prefix --split natural-dev
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 -m spectral_vqa.train --config pilot.yaml --arm fourier --seed 17
CUDA_VISIBLE_DEVICES=1 torchrun --standalone --nproc_per_node=1 -m spectral_vqa.train --config pilot.yaml --arm spatial-residual --seed 17
torchrun --standalone --nproc_per_node=4 -m spectral_vqa.train --config scale.yaml --model qwen25-32b --arm fourier --seed 17
python -m spectral_vqa.evaluate --config scale.yaml --task paired-qa-and-kv --split sealed --timing cold,warm
```

实际 `pilot.yaml` 应校验 50k manifest、随机种子、7B 固定 SHA、LoRA r16、BF16、每臂 1 epoch、按原图划分及统一更新数、五档和训练长度分布；`scale.yaml` 再校验 r32、四层视觉适配、ZeRO-3、长输出分桶和 FLOPs 统计。复现随机演化、全参数 Adam、动态长 CoT、外部 API 评估或未计价的全频教师均不得默认为已在上列时数内。

### 各臂实际读取什么

以下为预先指定的主实现；优化实现可在开发集选各自更快者，封存时冻结。每次新进入语言序列的 \(d_s\) 维向量恰计一物理槽。保留过的父槽、请求、位置指示和文本继续占真实 KV。另报每个算子在语言侧之外读取的格数、字节与时间。

| 对照 | 固定读出与预算规则 |
| --- | --- |
| 优化 Walsh | 在与 Fourier 完全相同的有效原生 \(H,W\) 格上起步；从相同非环绕支撑 \(H',W'\) 各向零填至最近的二次幂 \(2^{\lceil\log_2 H'\rceil},2^{\lceil\log_2 W'\rceil}\)。正交归一的二维可分离 FWHT，将单轴行按符号变化次数（sequency）排列，再按两轴归一化 sequency 的半径、横纵索引排序，首项为 DC。各预算只读此前缀，过长或填充造成的额外变换/内存如实计入。同裁剪的 Fourier 加同量二次幂补零另作敏感性检查。每个 Walsh 系数更新每个锚时用实际模板投影；可在开发集考虑更快的矩形积分图、完整每窗低阶 Walsh 和全图卷积/FFT，单独报每个候选窗的读写、计算与资格，禁止把独立窗特征视作仅付一次全页观测。 |
| 可追加空间残差和局部原格 | 原生矩形建确定性树，按长轴从中点二分，奇数多出一格给右/下，正方形横轴优先；空子块不建。先读根均值，分裂追加按子块面积归一的一个正交 Haar 差分（两子均值可由父与差恢复），父留在 KV。固定基线按深度、原图左上坐标破平；按题版本可用仅已读的证据与公共模板优先分裂未决支撑，记录节点选择及指示成本。同一个空间 checkpoint 在训练流中按固定种子 1:1 抽取树分裂或直接格两种轨迹，每样本只训一次；测试分别计时并报告二者，额外专训版本另计。后一种按候选局部支撑逐个追加原生格，用逐格紧界；与块残差同台选开发集最强空间臂，若开放格以外还读原图/原生特征须显式计价。不向 LLM 免费加入重建出的两个子均值。独立一档 M³/平均池化按每档重建池化格，记录需要重算的旧槽，只进独立预算曲线。 |
| 随机、学习查询及原生降像素 | 主随机臂保留 DC，零均值子空间用固定生成器/种子 17 的正交旋转与预定盲顺序，第二种子 29 独立复核；小页用显式正交矩阵对读出、总能量和翻转顺序做精度检查。学习臂用一列有序查询、仅查询原生视觉网格；查询之间采用固定因果 mask 或均独立 cross-attend，各 K 只截右端。与各臂相同的 K 抽样/右截训练、头宽与可训参数上限，禁止按最终 K 重算前几个查询。原生降像素按原长宽比抗混叠，每档实测成像尺寸、ViT 入口格与 decoder 槽；整除约束不能精确配 K 时列实际相邻工作点，不补空槽凑预算。 |

**外部配方的固定版本。** 首选移植 EPIC 的 TCD＋DART 变体。按正式 PDF §3.3 Eqs.4–8 的学生压缩课程与同一步弱压缩教师，读取相同图像/文字、教师输出停梯度，以 (1−λ)×答案 CE＋λ×输出分布 KL 训练，复现参考 λ=0.7；DART 的去重选择器、层位与保留率按原文 §4.1 和 App.D 固定并记录移植差异。LCD 为 §3.4 的另一变体，另开行。两臂分别用相应空间裁减与频谱表示，共享相同教师调用/曝光并测真实工时。原版 LLaVA 665k、8×A100×12.2 h 的发表结果与这套 7B Qwen 的受限移植分表。移植核验不足时只称“EPIC 式 TCD”对照。[EPIC 正文与目标](https://proceedings.neurips.cc/paper_files/paper/2025/file/6518f9339196e172fa0ceef48a85543a-Paper-Conference.pdf#page=5) · [成本与配方](https://proceedings.neurips.cc/paper_files/paper/2025/file/6518f9339196e172fa0ceef48a85543a-Paper-Conference.pdf#page=19)
