# E007 · 从 Vanilla LLaVA-1.5-13B 独立训练 Fourier-64 和 Fourier-256

2026-12-10 · Tier 2 静态方案 · gpu39 · 执行 `not-run`，所有训练、恢复和评测命令均为 `unverified`。数据、软件与硬件状态见末节。

**目标**：交付两套能在独立进程中按同一协议加载的 13B 权重增量，逐档量化直接压缩造成的损失、微调补回的题和新增错误。每次新训练从**同一份官方 Vanilla 完整权重**取语言模型和原始 projector，加载同一 CLIP，重新初始化 LoRA、优化器和随机数状态。压缩在第一个样本前生效，贯穿训练、保存前探针及本档评测。只有同一逻辑 Run 的恢复可以读其断点。

| 新训练 | 进入 projector 前的图像特征（每图） | 进入 LLM 的视觉槽 | 独立产物 |
| --- | --- | ---: | --- |
| F64 | 24×24 → 保留左上 8×8 频带 → 8×8 iDCT，`reserve=8` | 64 | F64 Run 的 `step-0256/bundle/` |
| F256 | 24×24 → 保留左上 16×16 频带 → 16×16 iDCT，`reserve=16` | 256 | F256 Run 的 `step-0256/bundle/` |

[发布资产逐文件锁](assets.lock.json) · [首轮参数](recipe.json) · [实际训练脚本](train.py) · [数据制备](DATA.md) · [环境与训练实现审计](TRAINING.md) · [评测接口](BENCHMARK.md)

## 拍板清单 · 仅使用 gpu39

**建议先批准到免训练 OCRBench 诊断为止**。用现有 Vanilla 和评测缓存做 5 × 3 题冒烟，通过后跑 5 × 1,000 题。交回逐题差、显存峰值、耗时及失败日志，再决定是否投入 665K 制备和训练。所有阶段均受各自的磁盘、卡数、墙钟与轮次上限约束。以下为待执行方案，代码修改仅经静态核查。

### 一、必须修（不修就跑不通或极易废卡时）

| # | 决定 | 放行条件 |
| --- | --- | --- |
| 1 | [训练循环](train.py) 允许 FP16 偶发溢出。unscale 后裁剪设 `error_if_nonfinite=False`，比较更新前后 scale，跳步时冻结 scheduler、步号和样本游标，回放同一窗口。 | 冒烟注入一次非有限梯度，核对权重、矩量和 LR 未前进，再确认恢复成功。连续 5 次失败熔断，非有限指标写 JSON null。 |
| 2 | gpu39 单卡 NF4 + FP16、PagedAdamW8bit、可扩展显存段、单套环境。 | 每次启动查无其他计算进程且卡上空闲 ≥10.5 GiB，扣除阶段新增峰值后磁盘仍余 ≥15 GiB。无卡则排队，空间不足先缩减本次暂存。实测分配器和峰值见 [TRAINING](TRAINING.md)。 |
| 3 | [bench.py](bench.py) 与重载探针共用 FP16 autocast，FP32 projector 经同一生成入口计算。 | 标准臂及探针逐一核实输入、视觉槽与生成，适配臂额外验公开的 `PeftModel.generate`、KV 和重载结果。 |
| 4 | 制备训练集前先验源。优先已有文件，再试 C3 分包和保留书号的 OCR-VQA Parquet，整合版 665K 作备选。 | [DATA](DATA.md) 已核元数据与部分范围响应。逐源实取候选、核原始键、字节及解码、统计缺失和传输量后才冻结路线。自写 ZIP64 取图器排最后。此项只阻塞训练数据阶段。 |

### 二、强烈建议（决定微调效果与卡时性价比）

| # | 决定 | 依据与下一步 |
| --- | --- | --- |
| 5 | 先跑 V576、D256、D64，再跑 D256、D64 各乘 `reserve/24` 的诊断臂。 | 首轮只跑 OCRBench。若直压差距很小或缩放已补回大部分损失，先复核新增训练的收益空间。探针独立报告，正式两档始终用官方幅值。 |
| 6 | 两档固定 projector LR 1e−4、LoRA LR 2e−4、r=8。 | 这是跳过对齐阶段的小样本试验值。以 256 条 dev 在 0/64/256 步的答案 token 平均 NLL 诊断。若震荡或恶化，先核对掩码和梯度，再单独对照 2e−5。若平稳但学习不足，再评估提高至 5e−4、扩至 8K–16K 或 r=16/32，每轮仅改一项并重做资源核算。 |
| 7 | 取消固定子类增分门槛。 | OCRBench 与 GQA 各自报告全量净恢复率、配对区间及退化，200 题场景文字子类只作诊断。见 §5。 |
| 8 | 冻结清单前先统计 665K 标注。 | 比较原始、单图、长度过滤、每图一条、最终样本的来源、轮次和监督 token 占比。专查书封过采、TextCaps 描述与多轮 VQA 流失。若明显偏移，复核分层配额后共同冻结两档。 |

### 三、顺手优化

- 训练和评测共用 `e007-llava-13b-finetune/env`。安装控制临时目录与缓存，只清理由本次创建且可重建的临时文件。
- 只读大权重首验全 SHA-256，以后复核文件身份和锁。小文件、训练清单及增量包仍完整校验。
- 单图无 padding 时正文 ID 0 有效。`--verify` 只产外部日志。warmup 第一次成功更新使用峰值的 1/8。

## 1. 论文到底给出了什么

以下为 `primary-paper`，页码按对应 PDF。v1、v2 为 2025 年预印本 *Fourier-VLM: Compressing Vision Tokens in the Frequency Domain for Large Vision-Language Models*，v3 于 2026-05-18 修订为 *Fourier Compressor: Frequency-Domain Visual Token Compression for Vision-Language Models*。作者仓标 ECCV 2026，实验表以 arXiv 对应版本为准。[版本历史](https://arxiv.org/abs/2508.06038) · [作者仓 README](https://github.com/whyisverysmart/Fourier-Compressor/tree/3e30ffa8dd24fde54f1326cacf217529344f6a16)

| 逐版查阅 | 训练、附录和结果边界 |
| --- | --- |
| [v1 §4.3，PDF pp.5–6](https://arxiv.org/pdf/2508.06038v1#page=5) · [附录 A 表 6，p.10](https://arxiv.org/pdf/2508.06038v1#page=10) · [表 1](https://arxiv.org/html/2508.06038v1#S3.T1) | 正文写对齐约 2 小时，4 张 Ada6000 48G；指令阶段约 25 小时，4 张 A100 40G。附录 A 给出两阶段超参，附录 B 展开变换。表 1 的 13B 压缩结果限 144。 |
| [v2 §4.3](https://arxiv.org/html/2508.06038v2#S4.SS3) · [附录 A 表 6](https://arxiv.org/html/2508.06038v2#A1.T6) · [表 1](https://arxiv.org/html/2508.06038v2#S3.T1) | 按 HTML 章节与表号复核。正文把第一阶段卡名写为 RTX 6000 Ada，时长、两阶段配方及所查 LLaVA 图像行与 v1 一致。两版都没有把上述用时绑定到某个 13B 预算。 |
| [v3 PDF pp.6–7，图 4、算法 1](https://arxiv.org/pdf/2508.06038v3#page=6) · [pp.8–9 §5.1 表 2](https://arxiv.org/pdf/2508.06038v3#page=9) · [p.10 表 3](https://arxiv.org/pdf/2508.06038v3#page=10) | 训练表移到正文，§4.3 改为复杂度。正文写先对齐压缩特征，再指令微调。表 3 的 7B F64/F256 在 GQA 为 60.4/62.7，13B F144 为 62.7。13B Vanilla 63.3 属表注所说转引基线（`secondary-relay`）。这些数字只定位原表。 |

| Fourier-LLaVA 论文阶段 | 数据及暴露 | 冻结与更新 | 优化参数 |
| --- | --- | --- | --- |
| 特征对齐 | LLaVA LAION/CC/SBU 558K，1 epoch | 冻结视觉塔与 LLM，仅训两层 MLP projector | batch 256，LR 1e-3 |
| 视觉指令微调 | LLaVA-1.5 mix665K，2 epochs | 冻结视觉塔，更新 projector 和语言侧 LoRA，r=128、α=256 | batch 256，语言侧 LR 2e-4，projector LR 2e-5 |
| 两阶段共同 | 每阶段均有压缩 | 算子无可训练权重 | AdamW、cosine、warmup ratio 0.03 |

**证据边界**。作者给 7B 的不同预算发布了不同权重，13B 只列 Fourier-144。三版所查段落和公开仓均未交代逐预算的父 checkpoint、训练顺序、逐档数据顺序、精度、LoRA 精确目标清单或 13B-64/256 的训练日志。分档发布只能证实分档交付。E007 的独立初始化由本实验明确规定。可选的官方 Fourier-144 仅作外部评测参考，须单列来源和协议。[作者模型表](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/README.md#model-weights) · [官方 144 参考快照](https://huggingface.co/whyisverysmart/Fourier-LLaVA-v1.5-13B-144/tree/afdc9c9e4fa12d31a00af2eda7ffb8467a3317fe)

**本轮问题**（下文设计均为 `workspace-inference`）。Vanilla 本身已有多模态对齐和指令训练。对每个预算，从该完整模型直接做一次小规模压缩感知 SFT，跳过重新对齐。它回答追加训练能恢复多少质量。训练数据暴露、低秩更新与 projector 更新共同变化；若要分离专属预算训练的作用，另需匹配曝光的 576 续训对照。原论文训练量、预算专属对齐与未量化精度的效果保留为开放问题。[Vanilla 模型卡 Training dataset](https://huggingface.co/liuhaotian/llava-v1.5-13b/blob/901a44b9113dea67b976e71f58d4e372cf9de81a/README.md#training-dataset)

## 2. 锁定模型、代码和数据

### 同一底座的身份检查

2026-12-10 静态查阅。锁文件中小 JSON 按字节重算 Git blob ID 与发布元数据比对，SHA-256 记入锁。大文件指纹取 LFS 元数据。gpu39 的 `~/vtc-runs/e007-llava-13b-finetune/assets-vanilla/{verify.json,verify-sha256sum.log}` 已记录 Vanilla 完整校验，9 项与锁一致。脚本首次建立本地验签记录时全量校验，之后 ≥256 MiB 文件仅在路径、设备、inode、大小、mtime、ctime 和期望摘要均匹配时复用。`E007_REHASH=1` 强制全验。HF 直连超时时通过 hf-mirror.com 核对相同 revision。所需 Vanilla 9 文件合计 26,095,349,469 字节，约 24.30 GiB。

- **Vanilla** `liuhaotian/llava-v1.5-13b@901a44b9113dea67b976e71f58d4e372cf9de81a`。三片 PyTorch bin，索引 407 键，第三片包含 `model.mm_projector.{0,2}.{weight,bias}`。只读完整快照，禁用独立 projector 覆盖。索引不含视觉塔，40 个历史 rotary inv_freq 在新实现中为非持久 buffer。加载白名单只容许这些旧键多出；缺失、形状冲突或其他意外键立即失败。[索引](https://huggingface.co/liuhaotian/llava-v1.5-13b/blob/901a44b9113dea67b976e71f58d4e372cf9de81a/pytorch_model.bin.index.json) · [文件元数据](https://huggingface.co/api/models/liuhaotian/llava-v1.5-13b/revision/901a44b9113dea67b976e71f58d4e372cf9de81a?blobs=true)
- **模型类**。发布配置为 `model_type=llava`，固定 LLaVA 源码注册 `llava_llama`。直接调用原版 `LlavaLlamaForCausalLM.from_pretrained`，检查 40 层、40 个 Q/KV 头、hidden 5120、intermediate 13824、独立词表头、词表 32000。原版 tokenizer 为 slow、legacy=false，pad 配置为空，显式取 unk=0，BOS=1、EOS=2。[配置](https://huggingface.co/liuhaotian/llava-v1.5-13b/blob/901a44b9113dea67b976e71f58d4e372cf9de81a/config.json) · [原版类与注册](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/language_model/llava_llama.py)
- **视觉路径**。外置 `openai/clip-vit-large-patch14-336@ce19dc912ca5cd21c8a653c79e251e808ccabcd1`。RGB 均值补方，336 单图，倒数第二层去 CLS。图像 FP16，特征 `[1,576,1024]`，官方 `compress_square` 内部 FP32 正交 DCT-II、低频裁切与小网格 iDCT，再转 FP16。保持官方幅值与行优先顺序。projector 1024→5120→5120，中间 GELU，输出 `[1,B,5120]`。每图计数点为替换唯一图占位后的 LLM 输入，所有层使用同一 B。[CLIP 快照](https://huggingface.co/openai/clip-vit-large-patch14-336/tree/ce19dc912ca5cd21c8a653c79e251e808ccabcd1) · [官方插点](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/llava/monkey_patch.py#L21-L31) · [变换](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/compress.py#L37-L70)

### 训练入口选择

上游 Fourier 提供变换、LLaVA 类补丁与推理示例。原版 LLaVA 的 [pretrain.sh](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/v1_5/pretrain.sh) 从 Vicuna 对齐，[finetune_lora.sh](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/v1_5/finetune_lora.sh) 另载预训练 projector、LoRA 128/256、1 epoch、每卡 16、ZeRO-3、BF16/TF32，[train_mem.py](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/train/train_mem.py) 指定 FA2。照搬会改变初始化、轮次与设备要求。E007 的 [train.py](train.py) 复用其图像、对话、监督和多模态拼接代码，显式实现单卡循环、两组优化器、适配器导出与续跑。[上游各符号、依赖版本和 ZeRO-3 备选](TRAINING.md)

### 首轮训练样本

按 [DATA.md](DATA.md) 取已锁 `llava_v1_5_mix665k.json` 的 **4,096 条单图训练对话 + 256 条独立 dev**。先排全量评测同源图，再按 COCO、GQA、OCR-VQA、TextVQA 图像目录、VG 分层，每个跨库图组一条，保留多轮答案。固定 seed 42 和同一文件序。首轮用于检验训练闭环与可观察恢复信号；4,096 可整除有效 batch 并提供 256 次更新。dev 保留给排错，不按 benchmark 选步。冻结前核查训练、dev、两库评测间的源 ID、别名、像素、近重及裁图父图。归属不清的评测题只作描述，披露覆盖和历史暴露。

训练限制含图占位的原始长度 ≤769，故两档最长分别 832、1,024。图像、用户、系统与 padding 标签均为 −100。只监督助手答案及模板终止符。两臂按样本校验有效标签序列相等；超限和空监督在共同清单阶段排除。准备阶段按需取图，558K 只作复现参考。冻结四个 JSON 数组和图像哈希前先核对数据来源可用性。

## 3. 首轮配置与路线选择

**免训练诊断与数据验收通过后，先用单卡 NF4 QLoRA 试 F256 的长样本，然后在相同清单上试 F64**。gpu39 有 10 张共享 2080 Ti，每张 11 GiB。每个进程只暴露一张实际空闲卡，两个任务独立排队。单卡先消除多卡参数汇聚、CPU offload 与 PCIe 通信的不确定性。F256 必须走完长样本、反向、真实更新和重载，不能用 F64 的成功替代。卡数影响调度，各预算从 Vanilla 开始的条件相同。

| 项 | 两臂共同的首轮默认值及依据 |
| --- | --- |
| 环境 | Python 3.10.18、torch 2.5.1+cu118、torchvision 0.20.1+cu118、Transformers 4.40.2、PEFT 0.10.0、Accelerate 0.30.1、bnb 0.43.3。单进程单卡，SDPA，关闭 TF32、BF16，实际 kernel 留证。 |
| 量化及精度 | 仅 40 层 LLM 的 280 个线性层 NF4 + double quant，FP16 compute。CLIP、embedding、独立 lm_head 和 norm 冻结 FP16，projector 与 LoRA 参数 FP32，FP16 autocast。梯度检查点非重入，训练 cache 关。 |
| 参数 | 每层 q/k/v/o 与 gate/up/down 七处 LoRA，r=8、α=16、dropout=0.05、bias=none、B 矩阵初始为零。沿用论文 α/r=2，降低 r 控制单卡状态量。全量更新 MLP 权重和 bias。可训练共 62,760,960 个参数。 |
| 目标和批量 | microbatch 1，累积 16，有效 batch 16，1 epoch，256 次 AdamW 更新。每个窗口以全部有效答案 token 为分母对交叉熵加权，语言与视觉臂使用同一监督。 |
| 优化 | `bnb.optim.PagedAdamW8bit`，LoRA 峰值 LR 2e−4、projector 1e−4，β=(0.9,0.999)，ε=1e−8，weight decay 0。cosine，warmup ceil(0.03×256)=8。GradScaler 初值 1024，全局梯度 unscale 后 clip 1.0。loss 非有限或仅范数归约溢出时主动降 scale 并重试。 |
| 选择 | 两档固定导出第 256 步，64/128/192/256 步存断点。禁止从 smoke、吞吐短跑或另一个预算继承参数。每臂 holdout 只评冻结的最终产物。 |

**资源账**（`estimate`）。NF4 线性权重约 6.10 GiB，冻结的其余语言权重 0.61 GiB，视觉塔约 0.57 GiB，FP32 可训练参数与梯度约 0.47 GiB，8-bit 双矩约 0.117 GiB，未舍入小计约 **7.86 GiB**。原 FP32 双矩方案约 8.21 GiB。分页可能引入主存迁移。加载、分配器、量化元数据、激活重算、解量化、logits、交叉熵和生成缓存均需实测。FP16 底座仅语言及 projector 权重就约 24.30 GiB。若单卡复现 OOM，先核误升 FP32、意外量化范围、内核和其他进程，保留原错误及峰值。在原科学条件下仍失败，提请改用两臂统一的 4 卡 FP16 LoRA + ZeRO-3，micro 1、累积 4、全局 16。需单独实现分布式归约与分片保存。两臂和直推参考同步切精度。[显存分项和 ZeRO-3 配置](TRAINING.md)

gpu39 于 2026-12-10 下载后只读检查时，`/home` 约余 **56 GiB**，`/` 约余 13 GiB。当时有一张卡空闲，其他九张繁忙，启动时重新选卡。Vanilla 已在盘。665K 标注约 0.96 GiB，每个完整训练断点约 0.35 GiB，两档共八份约 2.81 GiB，另计环境、试跑、评测输出、暂存和图片。分别记累计网络字节、缓存与解压峰值、最终占盘，按实际配额和实测样本体积重算。流式读取可能扫描大量未选中行，不能由最终抽样大小推断下载时间。[Datasets 流式访问](https://huggingface.co/docs/datasets/v3.6.0/stream)

- 权重只读入口 `~/vtc-assets/models/liuhaotian/llava-v1.5-13b`，指向 `~/vtc-assets/cache/hf-hub/models--liuhaotian--llava-v1.5-13b/snapshots/901a44b9113dea67b976e71f58d4e372cf9de81a`。CLIP 同根 `models/openai/clip-vit-large-patch14-336`。
- 数据根 `~/vtc-assets/training/llava-v1.5-665k`。大文件、重载包、逐题输出和日志在仓外。每次任务先记录 GPU UUID、占用、驱动、磁盘、授权软硬上限、Run ID 和代码差异，满足每卡独占当前训练进程。只在授权内调整实际卡号。

## 4. 可执行入口与试跑验收

### 先跑免训练诊断

按 [TRAINING.md](TRAINING.md) 建一套环境，按 [首轮命令](BENCHMARK.md#gpu39-评测入口) 执行 [bench.py](bench.py) 的 OCRBench 冒烟和全量。用 [score.py](score.py) 逐臂确认完整率、峰值、吞吐与配对记录。正交二维变换下常数特征的幅值系数为 24/reserve，即 1.5 和 3。实际图像具有被截弃的高频成分，需核投影前 RMS 和同题分差才能判断缩放敏感性。测试集仅用于报告和是否继续的决策，超参及步数按预注册配置与独立 dev 确定。

### 训练前置条件

按 [DATA.md](DATA.md) 冻结输入后使用 [train.py](train.py)。以下 Bash 分阶段使用，均为 **unverified**。每次在 E007 目录执行，`E007_FREE_GPU_UUID` 由执行时按空闲 GPU 确定，`E007_RUN` 逐次指定为包含 UTC、gpu39 和 UUID 的仓外逻辑 Run 路径。新训练和吞吐测试各自分配 Run。独立进程重载验收和断点续跑在同一逻辑 Run 下新建 attempt。新训练输出目录必须不存在。`--verify` 不创建 attempt 目录。两档共用数据冻结时登记的 `E007_DATASET_SHA256`（dataset_manifest.json 文件哈希），脚本在加载模型前校验该清单及本次输入。

```bash
set -euo pipefail
export E007_PY="$HOME/vtc-envs/e007-llava-13b-finetune/env/bin/python"
export PYTORCH_CUDA_ALLOC_CONF=backend:native,expandable_segments:True
export E007_ASSETS="$HOME/vtc-assets"
export E007_DATA="$E007_ASSETS/training/llava-v1.5-665k"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
run_e007() {
  local budget="$1" mode="$2" attempt="$3"
  shift 3
  local root="${E007_RUN:?set a unique run root}"
  mkdir -p "$root"
  test ! -e "$root/$attempt.log"
  CUDA_VISIBLE_DEVICES="${E007_FREE_GPU_UUID:?select an idle GPU}" "$E007_PY" -u train.py \
    --budget "$budget" --mode "$mode" --assets-root "$E007_ASSETS" \
    --dataset-sha256 "${E007_DATASET_SHA256:?set frozen manifest hash}" \
    --data "$E007_DATA/E007/v1/$mode.json" --images "$E007_DATA/images" \
    --out "$root/$attempt" "$@" 2>&1 | tee "$root/$attempt.log"
}
```

### A. 冒烟和恢复

先对 F256 执行以下三次调用。再为 F64 换一个 Run 根，将三个预算参数均设为 64。每档共 64 条样本，四个窗口第一条的原始长度均为 705–769，F256 展开后为 960–1,024。连续运行至 4，另从 2 续到 4，最后从完整断点只读回放。短跑沿用正式 256 步日程。

```bash
run_e007 256 smoke continuous
run_e007 256 smoke resumed --resume "$E007_RUN/continuous/step-0002"
run_e007 256 smoke reload --verify "$E007_RUN/continuous/step-0004"
```

1. 模型载入前按 §2 核验快照，记录镜像、实际模块路径与补丁。独立记录两档起始 projector、LoRA A/B 的张量摘要，核对同种子、同初始化、B=0。检查 CLIP 冻结，实际进入 compressor 的特征为 FP16，量化层及 optimizer 名单正确。检查 direct 与 fresh LoRA 在 eval 模式下同输入输出相符。
2. 观察每步最大展开长度、目标数、loss、grad norm、学习率、scale、峰值。第 1 步两组 LR 分别为 2.5e−5 和 1.25e−5，脚本要求两组各有非零梯度参数且权重真实变化，日志 `checked_updates=2`。第 3 和第 4 步必须在 Adam 状态已分配时仍能处理长样本。冻结模块如有梯度、掩码错位、连续 5 次非有限窗口、OOM 均按失败保留日志。
3. `--verify` 核对同一预算、模式、代码、配置、数据、权重和保存状态，读回 560 个 A/B 张量及 4 个 projector 张量。以数据首条第一轮答案前的 prompt 强制生成两步，只用于检查 prefill 与一次缓存 decode。核 40 层 KV 长度与贪心 ID，原始 logits 需在 atol=rtol=1e−3 内。另核连续与恢复两条路径第 3/4 步的输入序、LR、scale、loss、模型张量及最终探针。优先逐位一致，出现差异记录最大偏差并复查同环境重复性，未解释前暂停扩大。
4. 另做拒绝测试，给 F64 指定 F256 断点、给适配臂缺失 projector 副本或错误文件指纹，均须在更新或正式生成前失败。只操作本次临时副本。通过本节只表示 `smoke-passed`。

### B. 吞吐与预算

分别分配独立 Run，按自然长度的相同 256 条运行。每条命令独立执行，逐次设定新的 `E007_RUN`；时间、磁盘与轮次以获批范围为准。

```bash
E007_RUN="${E007_T256_RUN:?set F256 pilot root}" run_e007 256 throughput pilot
E007_RUN="${E007_T64_RUN:?set F64 pilot root}" run_e007 64 throughput pilot
```

每档 16 步，前 2 步预热，接下来的 14 步按 CUDA 同步后的墙钟计时。脚本每步 `seconds` 含读图、预处理、前反向与优化，另记加载、启动哈希、保存、验证和重试开销。对每档 B 分别报告 steps 3–16 的中位数、P90、最大显存、目标 token/s、样本/s，以及 CPU RSS、实际设备 UUID、并发情况。计入训练时间的稳态吞吐 `q_B=224/sum(seconds[3..16])`。首轮每档墙钟估算：

```text
T_B = 启动与校验 + 实测前两步 + (4096−32)/q_B + 4×单次保存与探针 + 3×256 条 dev 前向 + 终态验收
```

用按步 P90 另算保守情景。训练期间按实际长度分布滚动复估。两档串行时间相加，并行按各自实测吞吐与排队时间计算。评测耗时按五臂两任务实测的小样吞吐单列。没有实测吞吐前，墙钟和 GPU·h 留空。此处不作推理加速结论。

### C. 两档正式训练与交付

两次调用分别绑定新的正式 Run，权重和数据锁相同，目录独立。分别在自己的 Run 下完成以下操作。正式训练命令不带 `--resume`。仅中断时从同 Run 最后一个完整且校验通过的 step 目录恢复，例如 `run_e007 64 train attempt-02 --resume "$E007_RUN/attempt-01/step-0128"`。

```bash
E007_RUN="${E007_F64_RUN:?set F64 root}" run_e007 64 train attempt-01
E007_RUN="$E007_F64_RUN" run_e007 64 train reload --verify "$E007_F64_RUN/attempt-01/step-0256"
E007_RUN="${E007_F256_RUN:?set F256 root}" run_e007 256 train attempt-01
E007_RUN="$E007_F256_RUN" run_e007 256 train reload --verify "$E007_F256_RUN/attempt-01/step-0256"
```

每 64 步以临时目录写完再原子改名。最终交付目录 `step-0256/bundle/` 含 `adapter/adapter_config.json`、`adapter/adapter_model.safetensors`、`projector.safetensors` 与 `manifest.json`。projector 键为局部名 `0.weight/0.bias/2.weight/2.bias`。随包记录底座 revision、budget、mode、step、代码和数据 SHA、各文件哈希。评测使用原始底座按同参数重新量化、应用本档 Fourier、挂载未合并 LoRA 并严格恢复 projector。单独的 `state.pt` 和 `checksums.json` 用于同 Run 续跑及重载验收，包含优化器、调度器、AMP、随机状态、游标步数及探针。保留原始快照访问路径及两套已验收增量的持久副本和回读指纹。

## 5. 最小评测和决策

五臂分别在 OCRBench v1 test 全 1,000 题与 GQA balanced testdev 全 12,578 题运行，共 10 个任务单元。两个预算共用匹配精度的 Vanilla 参照。每臂每任务新进程，单图 batch 1、同 NF4/FP16、同 tokenizer 和图像处理、`vicuna_v1`、greedy、cache 开、同一评分器与 ID 顺序。OCRBench 最多 128 个新 token，GQA 最多 16。详情、原生提示和lmms-eval 命令见 [BENCHMARK.md](BENCHMARK.md)。

| 角色 | 臂 | 底座与新增权重 |
| --- | --- | --- |
| V | `vanilla-576` | Vanilla，原生 encode_images |
| D64 / D256 | `f64-direct` / `f256-direct` | Vanilla 原始 projector，仅启用对应 Fourier |
| A64 / A256 | `f64-adapted` / `f256-adapted` | Vanilla + 各自最终 bundle，训练与评测预算相同 |

每档按相同原始问题 ID、真值、图像及提示对齐 V、D、A。输出八种三元正确性组合，列出 V−D 初始损失、A−D 净收益、V−A 剩余差距（pp）。在 V 对且 D 错的题上计算被 A 修复的比例，另列 V、D 都对而 A 错的比例。报告 D→A 全部错转对与对转错、分子分母和空答案。零分母记 NA。按源图成组 bootstrap 10,000 次，seed 42，给配对差的 95% 区间。

**按预算、按任务独立判断**。主报净恢复率 `R=(A−D)/(V−D)`。若 V−D≤0 或其配对区间触零，R 记 NA，直接解读 A−D。每次按图重采样同时计算三臂和比值，遇非正分母报告次数并标区间不稳定。A−D 区间全正为净改善，全负标退化，跨零为方向未定。两库结论分列，区间只覆盖抽题变异。另报可核无新增重叠的子集、未核覆盖及历史暴露。Scene Text-centric VQA 200 题与 Irregular Text Recognition 50 题用于定位错误。质量下降仍交付通过加载验收的增量和负结果。[OCRBench v7 PDF p.15 表 5](https://arxiv.org/pdf/2305.07895v7#page=15)

标准矩阵 67,890 题次。首轮 5,000 题次中，三个标准 OCR 臂通过身份、配置、逐题及评分器核验后复用 3,000 题次，后续新增 64,890 题次，全程共 69,890 题次，另计冒烟和失败重试。任一复用条件改变则补跑对应单元并重算预算。

## 6. 静态审查与执行边界

| 对象 | Literature | Code | Resources | Milestone / latest run |
| --- | --- | --- | --- | --- |
| Fourier、LLaVA、QLoRA | partial，章节如上与训练附录 | 上游关键路径 core-path-verified | requirements-listed | E007 not-run / n/a |
| 两个 Vanilla SFT 臂 | 同上 | 本地脚本静态审查，运行 unverified | requirements-listed，Vanilla 已验，待核环境、bnb 和长样本峰值 | not-run / n/a |
| 558K / 665K | partial，数据卡和论文训练部分 | 发布文件 docs-browsed，筛选工具待实现 | 558K 参考，665K 标注、图源与四份清单待落地 | not-run / n/a |
| OCRBench / GQA | partial，见数据与评测附录 | 原生任务与 E002 core-path-verified，bench.py 与 score.py 已编写，联调待验 | gpu39 的 CLIP 三文件和评测三份 parquet 已重算 SHA-256，与锁一致，13B 生成待验 | not-run / n/a |

- **实质审查**。原草稿误用适配权重初始化 → 研究者确定从 Vanilla 分别训练 → 回查三版和上游分片索引，训练锁仅含官方 Vanilla 与外置 CLIP，两个 budget 强制隔离（静态 verified）。早期计时和 7B 分数不作为 13B 预期。原生 launcher 的 Vicuna、额外 projector 和一轮配置与论文及本任务均有差异，改由共用加载器实施。
- **结构审查**。独立审校发现额外同名权重可能抢占快照、首次验收只看无缓存输出 → 已增加文件冲突检查、两步生成与 KV 验证。复核又发现断点缺少逻辑 Run 约束、两档训练输入仅事后核对，已补 Run 根路径和 ID 校验、冻结数据清单及输入文件哈希校验。正式评测还须核 `mode=train`、step 256 与两档同一训练文件指纹。跨预算、实际重载、数据排除和单卡显存均为 pending-check。
- **本轮复核**。独立静态复查确认 lmms-eval 注册与生成参数、bnb 分页阈值。原验收依赖人工指定路径且缺少幅值记录，现已绑定重载日志、校验实际 Arrow revision、补录 projector 输入 RMS 与 dtype，并补齐逐题验收与配对统计入口（revised-pending-recheck，原生输出联调待验）。自查用模拟溢出与 1,000 行乱序合成记录验证跳步、首步 LR、逐题对齐、缩放检查、配对区间和覆盖子集。
- **留证与下一步**。执行前按 [复现规范](../../../../../protocols/reproducibility.md) 分配 Run ID，记录父 Run、attempt、命令、解析配置、源码版本与完整 diff、环境、原始日志、样本锁、验收、峰值和 GPU·h。当前 [仓库校验器](../../../../../tools/repository.py#L193) 尚无 training 类型，先在仓外保留准确的训练 manifest，正式登记前补齐类型支持。失败、未完成、重评分和恢复记录分别留存。确认数据、环境、试跑范围及 gpu39 的卡数、磁盘、墙钟、轮数上限后进入 Tier 3。
