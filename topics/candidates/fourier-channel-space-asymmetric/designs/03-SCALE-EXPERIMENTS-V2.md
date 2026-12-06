# 高分辨率早压 · 两级多卡验证协议

**状态**：Tier 2 静态设计。文献 partial；宿主 Qwen3 路径继承 core-path-verified，新增双支实现 unchecked，资源 requirements-listed，执行 not-run，latest run n/a。所列显存、时间与 GPU·h 均为 estimate；训练适配器、实际机群与数据本地可达性尚待验证。消费算力前另行授权。

## 静态资产与执行边界
固定上游 Transformers v4.57.3、模型和视觉/文本配置见[方法账本](../literature/02-SCALE-METHODS-AND-VERDICT-V2.md)。挂接点是 vision block 7 输出、8/16/24 的中间特征、image features/occupancy、text model 的三次加法，以及生成时 rope_delta 与 cache_position 的更新。Qwen2.5 的 window_index 先反排回原图，再在粗格上构建窗口与 RoPE。Qwen3 单图 N 的 varlen 边界按页分隔。每项独立计时，对齐首步 logits 与增量生成。[Qwen3VLModel.get_image_features/get_rope_index、Qwen3VLTextModel._deepstack_process](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py) · [Qwen2.5 视觉窗口及语言路径](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)

| 用途 | 锁定资产与拆分 |
|---|---|
| 文档适配 / 留出 | 训练来自 DocVQA 原 train 的图与问答，可用 WDS 的原 split；评测使用带答案 val。去重键优先采用 UCSF document ID，核同页图哈希和跨镜像重复。原资源的 test 无公开真值，排除出本地计分。官方规则 ANLS×100；同页全部问题同属一组。[train 快照](https://huggingface.co/datasets/pixparse/docvqa-wds/tree/a09d124cfd875bb0f02c15b284f45a114fa32ca1) · [val 固定修订](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA/tree/539088ef8a8ada01ac8e2e6d4e372586748a265e) |
| OCR / 定位 | OCRBench v1 test 按官方任务规则聚合，原总分及按可用题数的百分比分开。RefCOCO UNC 用原 COCO train2014 图配 referring expression 与 bbox；按 image_id 还原实际原图，COCO xywh 转 xyxy，统一归一化再算 IoU≥0.5。核实原 split 标识后分别报 testA/B，不使用“看圈生成描述”的反向任务文件。原照多不足 1M，处理器放大要标明，只作定位护栏；不能证明原生高分细读。[OCRBench](https://huggingface.co/datasets/echo840/OCRBench/tree/92a54bd1384387c178d5a07140a2d85e0a3d12e1) · [RefCOCO 标注快照](https://huggingface.co/datasets/jxu124/refcoco/tree/9fba8200c5326e996f789191f095bd464ef1d09e) · [原版 REFER](https://github.com/lichengunc/refer) |
| 通用与幻觉 / 多页 | GQA exact match；POPE 报 F1、yes 比例、原三分组及每图完整问题。MMLongBench-Doc 按文档分组，保留原页序、答案所需页、无答案题与全输入页；公开封装叫 train 的评测集仅用于留出。分别报全文档、预定页数子集与跨页题，禁止利用真值选页。若使用 judge，锁版本、提示与失败处理，规则型部分分列。[GQA](https://huggingface.co/datasets/lmms-lab-encoder/GQA/tree/a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8) · [POPE](https://huggingface.co/datasets/lmms-lab-encoder/POPE/tree/4db1276663dfa5eb8ad16a52d24c31a09e470896) · [MMLongBench-Doc](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/tree/2ff6aa9237fc777b6627dc57a486e9225ac5fb86) |

评测共同基点为 [lmms-eval 固定提交及任务目录](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/05842777298da5a9b2e1aea3a50518e79a420786/lmms_eval/tasks)。同一输入的源像素、实际 H×W、pad、G/K/各 tap 源数、高分原图哈希、question_id、预测 ID/长度和推理配置写入清单。每臂使用独立进程和缓存键，断言 ID 唯一且预测与标签一一对应。

## Tier-P · 先用 1M–2M 像素让强对照有充分胜算
主宿主 Qwen3-VL-8B。假设已具备双支实现、环境、资产和 80GB 卡，1 卡可做正确性与计时检查，完整对照优先 4 卡并行跑独立臂，目标 1–2 天。原始数据按源像素分层，1M–2M 主分析用真实高分页面且不放大，固定源图跑两档输入；精确规则方格用于算术与系统校准。真实纵横比在 processor 的原比例整除格上配对：先找两策略出口可精确同 K 的候选尺寸；其余图分别跑最近两边的等比例缩图，报真实 K 和质量–实测时延包络，不能将插值曲线当作逐图严格等 K 成绩。自适应边界不得丢页边缘。

| 训练臂（11 个作业） | 区分哪项收益 |
|---|---|
| 1 个 DCT；3 个保 DC 的随机 AC 正交基 | 同组初始化、同秩表、同 7/15 个模式与约束。每个随机基单独适配相同 downstream，报告每臂及开发集预锁强者。 |
| 2 个可学空间分析臂（DCT 初始化、常规空间初始化）；1 个 UHD-WTC 风格的逐通道聚合臂 | 固定同一分叉、通道预算、后段宽窄张量、独立子地址和 taps。允许可学的有符号局部打包直接替代频带分析，加入宽支/窄支两侧的强局部重采样，确保非频域对照也能走同一地址。列有效参数和 profiler FLOPs，主归因目标差 ≤5%，超限则补匹配宽度或按系统臂结论。 |
| 原生 resize 同 K；另训开发集对齐真实 TTFT 的最强 resize；原生高分 dense | 三者使用同样的宿主适配额度和数据。dense 既作质量上界参照也计入训练成本；原发布未训状态作零训练系统锚。iso-TTFT 先在 timing dev 按相同后端实测 resize 八个像素 cap，在每个输入档选中位请求时间 ±5% 内、按开发集 0.5×DocVQA ANLS百分制+0.5×高分定位百分制最高的 cap；同分取 p95 小者，再同分取较小 cap；再锁该档到留出。若无重叠，用 bracketing 实点报 Pareto，不宣称等时。 |
| 1 个从训练开始关闭三个 tap 的 DCT | 另在相同权重推理时置零/按页内受约束置换侧路、固定选块；用同 K 同主投影对照独立定位与被使用的细节。推理消融不计一次完整训练。 |

每训练臂 3072 图问样本、有效 batch 16、192 步，数据顺序/分辨率/DPI/预算表与种子锁定。主要训练数据可由 2048 份 DocVQA train 问答、512 份 RefCOCO train 表达、512 份通用 VQA train 问答构成；取足唯一来源与许可，核 train 身份，COCO 同图跨任务全局隔离。窄支与新 projector 训练，后段宽塔/LLM 采用同 target 的轻适配，Qwen3 例如仅后 19 层视觉 qkv/out 和语言 q/v 的 rank-8 LoRA，前八层冻结；优化器、有效参数清单、步数及训练图文 token 总量一并公布。适配全套参数若超预算则所有 matched 臂同步缩阶。单独记录有效可训参数及真实 GPU·h。

**天然高分定位的阳性样本**用 ScreenSpot-Pro 的真实桌面截图及目标框，报告官网定义的点落框率，文字/图标分开；RefCOCO 单列 IoU@0.5。首选按 screenshot 文件名聚类，排除重复截图跨 split 和多个目标同图泄漏。固定原图的 1M/2M 输入，记录目标在两档的像素高与邻近目标间距，必要时声明情景为 GUI 而非文档。文档另在可核的原生高分 DocVQA 页预盲标相邻词/字段的定位题，双人标预期框且裁决分歧，再出冻结版本与哈希；未建成前不冒充现成基准。VQA train 取官方 VQAv2 v2.0 Train2014 的问题与标注配 COCO 原图，排除与全套验证、POPE、RefCOCO 留出图像重叠。[ScreenSpot-Pro 固定修订](https://huggingface.co/datasets/TIGER-Lab/ScreenSpot-Pro/tree/710340f16b943d995d9422f52cfe3476444e6964) · [VQAv2 官方下载与拆分](https://visualqa.org/download.html)

### 留出、统计与拨卡门槛
训练、调参（约 200 份原文档/截图）、计时校准与最终测试依源文档/截图/COCO image_id 去重。锁定近似 **1400 个留出实例**的计划上限：600 个有答案的高分 DocVQA、300 个 OCRBench v1 原题、300 个 ScreenSpot-Pro 原生高分定位、100 个原尺寸 RefCOCO、100 个 2–4 页挑战。另取 128 个 GQA 和 128 个 POPE 问题作小样本护栏（POPE 以整图题组取最接近的数）。自然 OCRBench 题先筛真实原图，档内不足时报告实际数，保留全套原题的独立结果；未经同意不补以人工放大图。多页挑战须保护答案所需页且完整提供预定页集，天然 2–4 页与摘页题分列；完整长文档留 Tier-S。公开榜上训练污染难以彻底追溯，应记录宿主训练披露，配对比较只主张相对改动。

训练前锁 dense、三种随机、两种一般空间、WTC、两种 resize 的命名与胜者选择。开发集只用一次，分别确定“随机组强者”“空间组强者”“等时 resize 强者”；随机组和空间组按端点分别取开发集两档等权均值最高的臂，同分取 p95 更低、再取预登记序号；等时 resize 各档用事先锁定的同一复合规则，留出须复核 p50 的 ±5%。公布所有臂及各端点选中的对手。留出张量、提示、生成长度上限、样本 ID/配对与评分互相一致。主决策用每页/每文档配对 cluster bootstrap、固定 10000 次，按任务分层；在每个实例上先对 1M 与 2M 两个配对差各取 1/2 后求和，两个 cap 随同一源簇一起重采样，分档估计另报；对六个优越性 p 值用 Holm 控制整组 0.05，下界采用保守单侧 Bonferroni 99.1667% 同时界，对护栏独立报告配对区间。数据不足或 bucket 太稀时只预注册效应，不为此编造检验力。

- 主要质量端点为 DocVQA ANLS×100 和原生高分定位点落框率×100。对三个锁定对手，各端点均须观察到至少 **+2 点**，且家族校正后的单侧下界 >0。另报细小字 OCRBench 相对同 K 的增益/回退、水平/斜字、低对比、留白页和同块多目标的逐例转移。若文档定位诊断与 GUI 趋势相反，只在得到支持的任务上主张收益。
- 对真机计时，候选相对已适配 dense 的 1M 和 2M 暖请求 p50 均至少快 15%，配对区间能排除无加速；p95 不得劣于 dense。与 resize 的主比较在实测 p50 的 ±5% 带，单列 p95，其相对回退超过 10% 视为部署成本问题并暂缓。原生 dense、GQA/POPE、RefCOCO、自然生成长度作护栏；Pilot 预警线为一般理解或幻觉/定位比同预算空间强者点估计退 >2 点，回读错误并禁止带着回退直接扩卡。Tier-S 再以各护栏差值 95% 下界 >−2 点正式验非劣。
- 若六项及延迟门槛均通过、护栏合格、模型可实装，才申请 Tier-S。若已有效的对照使任一关键差值单侧上界 <+2（同样用单侧 Bonferroni 99.1667% 家族上界），或强空间/随机臂的双侧家族同时区间整体落在预注册 ±2 点等效带内（每项双侧置信度 99.1667%），停止相应频域主张；排查读出失效或训练未收敛后再决定是否终止配置。若差异跨门槛、实测没有等时配对或高分来源不足，结论为暂缓，先补该项。单独赢过 dense 的速度不能替代三对照证据。

此规模偏向筛查大效应。二元配对在方向不一致率 20%、独立样本 600/300 下，双侧 5%、80% power 的粗 MDE 为 5.1/7.2 个百分点；页内相关、多重检验可进一步增大 MDE。ANLS 为连续分数，以盲开发集的页级配对差方差重估。若只预期两个百分点，Pilot 很可能得出不确定，不能把无显著差异解作等效。

### 资源、时钟和静态可行性
- 8B BF16 加视觉塔预留约 18 GB 权重，训练时关闭 KV、microbatch=1、前 8 块 no_grad、后段按块激活检查点，答案位置算 CE。2M 的视觉块输入保存量举例：候选后 19 层约 19×2(CD+Nw)=0.062 GB；dense 后19层约 0.359 GB。此数只含入层特征。另计前缀临时量、语言层输入、MLP/QKV、损失、Adam 状态和分配器。保守示意允许 0.1B 可训 ×16 B≈1.6 GB 的参数/grad/优化器状态，在冻结权重之上计费；先以实际 trainable param/峰值替换。FA 若回退到完整矩阵，仅 2M 的一层 Qwen3 视觉分数就约 2.15 GB。每卡峰值阈值取 **68 GiB**，需分别检查 allocated/reserved、梯度正确、FA2/SDPA 分派与 padded 行数。
- 检查单页与多页、奇数边格、无可分裂块、图文混排、B>1 不同页数、序列增量续写。对边缘块按可用位置减均值后再做零 pad；只从完整四子格中选择，取 G_eff=min(G,完整块数)，每父块至少一个槽，K=C+3G_eff。静态给定坐标做一次基向量注入，核查侧路聚合、广播与三路形状。全零侧路应只改增量特征，正文/图像顺序与缓存位置保持一致。若 fallback，复测实际耗时；无法通过则退回路线复议。
- **Tier-P 合计 116 GPU·h 预算情景。** 8 个结构臂（含关 tap）×4，2 个 resize×4，1 个 dense×8，训练计 48；smoke/profile 12；覆盖开发和两档留出的评测 48；重试余量 8。4 卡物理下限 29 h，安排 32–48 h，各臂一张 80 GB 卡独立跑。2 卡理想下限 58 h，1–2 卡在两天内只做正确性或部分证据，不能交付整个矩阵。3072 张样本在每臂 4 h 的最低吞吐 0.213 张/s，dense 的 8 h 下限 0.107 张/s；16 个配置×(约1656锁测+200开发)×2档，约59392个请求；48 GPU·h 上限平均 2.91 GPU-s/请求，额外 cap 定标与分段 profiling 计入共同的12 GPU·h，长回答另核。先跑 30–50 个有效样本/步段校准训练速度与高分长输出，若预算不成立，禁止删掉强对照来宣称通过。
- 子任务记录墙钟、GPU·h、峰值、TFLOPs、更新参数、真实输入像素/页数、每页 K 与每层 KV、D2H/H2D、首样/预热 p50/p95、置信区间、TPOT、自然输出长度与任务分。每档先做 20 次热身，同一批输入各臂轮换顺序，至少 100 个配对请求、重复 3 轮；缓存命中/未命中分开。真实同步请求测量为主，CUDA event 分段允许重叠，分段和与端到端之差单列。

## Tier-S · 4–8 卡完整主表

在 Pilot 过门后申请单一 GPU 型号的 4–8 张 A100/H100 80GB。分别画**同训练算子表**和**原系统质量–成本前沿**。前者固定宿主、数据曝光、损失、步数、搜索和可训模块，记录所有臂真实参数/FLOPs；后者按最佳可用配方比较 native dense/resize、UHD v3、PixelPrune、Glance-ETD，按任务适用性加 RVLM 或多页 DocPrune。引入外部发布权重前检查资源和各自训练配方，缺失的复现行显式留空。外部论文数据单列标 primary-paper，不当作本机主表测量。

| 宿主 | 训练与对照 | GPU·h 估算 |
|---|---|---:|
| Qwen3-8B | 14 个训练作业，Pilot 的11臂，加通道恒等、同参数非正交秩≤4、共享固定选块 DCT；普通空间的相同固定选块先作匹配推理干预，若要分离训练与路由，再训练第15臂。每臂 12288 曝光、batch32、384 步。 | 13×16+32 dense=240；额外第15臂 +16 |
| Qwen2.5-7B | 从独立7B宿主开始，DCT、8B开发集按两任务各半的复合效用锁定的一种随机和一种空间/WTC代表、两档 resize、dense；6144 曝光、192 步；无三路 taps。 | 5×12+24=84 |
| Qwen3-32B | 同上述六个代表臂，仅对该代表作7B/32B迁移结论；6144 曝光，4卡为一训练组。8B 在同样6144处另存 checkpoint 作曝光匹配。使用32B原宿主重建 h=5120 的读出；8B→32B 另作标注清楚的视觉权重热启动敏感性，超预算时只报同方法跨规模。 | 5×64+128=448 |
| 公共开销 | 40 smoke/profile、80 评测、36 余量 | 156 |
| 单训练种子小计 | 基础矩阵 928；补固定路由配对训练则 944 | 928–944 |
| 跨训练种子确认 | 8B 取 DCT、等时 resize，加两个端点锁定的1–2个随机和1–2个空间胜者，去重共4–6臂。每臂加两个配对训练种子，训练8–12次×16 GPU·h，复评16–24 GPU·h（每臂4）。其余宿主保留单种子条件性结果。 | +144–216 |
| **完整主表** | **含配对固定路由和两个端点全部8B胜者复种；赢家重合取下沿、完全不同取上沿** | **1088–1160 GPU·h** |

主档 8B 每臂 16 GPU·h 下限为 0.213 张/GPU-s；7B 为 0.142，32B 四卡组为 0.107 张/墙钟秒，dense 对应下限减半。预算由样本数和吞吐门槛反推；不预设 8 卡比 4 卡线性快。按含复种的完整 1088–1160 GPU·h，8 卡理想下限约5.67–6.04天，安排约6–8天；4卡理想下限约11.33–12.08天，安排约12–15天，仅为排程估测；一开始用实际 token/s、步时与通信比例代换。32B 假设冻结 BF16 基座 FSDP4、仅适配更新、reshard、activation checkpoint；约 68 GB 总权重均分时每卡约17 GB，再加每层 all-gather 峰、通信 bucket、梯度/优化器及长文档激活，仍需测 <68 GiB。不同 GPU 拓扑分表，同宿主每臂 TP 与硬件完全一致。32B 多卡推理另报通信段、模型并行策略和 reserved 峰；禁止将 8B 的绝对 ms 或每卡显存比例外推到 32B。

1M/2M 与两页样本按 45%/45%/10% 抽取，单权重训练预算前缀同批标签按相同 schedule 随机选择；4M、4/8 页只在留出评测，另单报跨分辨率、跨页外推。实际每页面积和整请求总面积均报告。按真字高、笔画方向、同父块是否跨子格、选块命中、留白 vs 真密排、自然照片分别报 ANLS、OCR、point-in-box/IoU 和 GQA、POPE；计原错变对及原对变错。自然生成及定长32/128两种时钟；主表给 warm TTFT p50/p95、decode、总时长、峰值和实际物理预算。训练资源也按各臂实际 FLOPs/曝光列账。依照 Pilot 已锁阈值扩大样本和重复种子，护栏正式用非劣区间，避免换任务或换分母。

**估算的可执行边界。** 当8B先导主机实测过慢、低秩窄支不收敛、无法维持 hard pack、8B侧路接口失败或32B多页显存超限，先查具体 kernel、回退后端与 sharding，按同配方重新测全部受影响臂。仍超限则将该级标 blocked 并回路线裁决。前两级的多卡数是申请容量，不是已预订资源。

### 命令及证据保存
以下均为 **unverified**。第一条为上游 CLI 入口检查；后两条为待开发 runner 的命令接口草案，所列 runner、配置和数据清单必须在获准执行后实现/生成。目前不能按其直接开跑。

```bash
python -m lmms_eval --help
torchrun --standalone --nproc_per_node=1 train_v2.py --config pilot-q3-8b.yaml --arm dct --manifest split-lock.json --seed 41
torchrun --standalone --nproc_per_node=4 train_v2.py --config scale-q3-32b-fsdp.yaml --arm spatial-dct-init --manifest scale-split-lock.json --seed 41
```

运行时每臂写至外部 run root 的独立目录，保存模型与代码 SHA、冻结/可训参数表、样本与配置哈希、实际命令、每步时间/显存、backend trace、逐 ID 预测、bootstrap 种子、逐请求时间与 profiler 原件。核实全臂齐全、训练曝光匹配、独立地址和续写正确后才能写入 local-measurement。
