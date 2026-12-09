# E007 · Fourier–LLaVA 13B 的 64／36-token 微调

2026-12-10 · Tier 2 · 计划草案。目标机为 gpu39（10 × RTX 2080 Ti，11 GiB/卡，实际可用卡数和磁盘待查）。先验证 64 档能否稳定微调并改善同预算的表现，再决定 36 档和扩大训练量。

## 1. 论文配方和公开资产

**Fourier Compressor: Frequency-Domain Visual Token Compression for Vision-Language Models**（ECCV 2026 Spotlight 据作者仓库，以下取 arXiv:2508.06038v3）。已核 v3 §4.2/Fig. 4、§5.1/Table 2、§5.2/Table 3，以及 v1/v2 §4.3、附录 A/Table 6。官方实现是 CLIP → 无参数 DCT、低频裁剪、iDCT → projector → Vicuna。两阶段训练均使用压缩算子。论文 13B 图像结果和作者公开权重都只有压缩后的 144 档。64、36 在表 3 的多预算行属于 7B。 [v3 算子](https://arxiv.org/html/2508.06038v3#S4.SS2) · [v3 PDF p.9 表 2](https://arxiv.org/pdf/2508.06038v3#page=9) · [v3 PDF p.10 表 3](https://arxiv.org/pdf/2508.06038v3#page=10) · [作者仓库](https://github.com/whyisverysmart/Fourier-Compressor) · [公开权重](https://huggingface.co/collections/whyisverysmart/fourier-compressor)

| 论文阶段 | 数据与训练量（primary-paper） | 更新模块（primary-paper） | 主要超参（primary-paper） |
| --- | --- | --- | --- |
| 视觉特征对齐 | LAION-CC-SBU 的 LLaVA 558K BLIP caption 子集，1 epoch | 两层 MLP projector，冻结视觉塔和语言模型 | batch 256，LR 1e-3 |
| 视觉指令微调 | LLaVA-1.5 混合指令 665K，2 epochs | projector + LLM LoRA，冻结视觉塔 | batch 256，LoRA r=128、α=256，LoRA LR 2e-4、projector LR 2e-5 |

两阶段均用 AdamW、cosine schedule、warmup ratio 0.03（primary-paper）。v1/v2 §4.3 给出的历史用时为约 2 小时（4×48 GB RTX 6000 Ada）和约 25 小时（4×40 GB A100）。这些段落未注明对应模型尺寸或预算。已查论文段落未报告 13B-144 的确切训练精度、LoRA target 列表、启动命令、逐档起点或 64／36 的 13B 用时。 [v1 PDF p.10 附录 A](https://arxiv.org/pdf/2508.06038v1#page=10) · [v2 §4.3](https://arxiv.org/html/2508.06038v2#S4.SS3)

**训练数据（资产元数据，查阅 2026-12-10）。** 558K 的训练标注为 `blip_laion_cc_sbu_558k.json`，图像另取数据卡列出的 `images.zip`。数据卡要求图像遵守原始许可。665K 的 `llava_v1_5_mix665k.json` 是混合标注（revision `011f884bcf152693aca1d531d067f31e748bea02`，单文件 1,029,887,963 bytes，SHA-256 `ce959ce6e23073ee1cd1a8a2ef1c633768c10d4174327b8b2dc7113b91af6cf8`）。原版 LLaVA README 描述为约 150K 生成指令加约 515K 学术任务数据。图像来自 COCO train2017、GQA、OCR-VQA、TextVQA、Visual Genome，需要分别准备。665K 是小规模指令适配的抽样来源，558K 留给两阶段复现。下载前补齐图像源版本、许可、体积和 gpu39 缓存盘清单。图像缺失按来源计数。 [558K 数据仓与文件](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain/tree/70f9d1e5e1a697fe35830875cfc7de1dd590d727) · [558K 数据卡](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain#dataset-details) · [665K 发布提交及文件指纹](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/commit/011f884bcf152693aca1d531d067f31e748bea02) · [LLaVA 数据准备](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/README.md#visual-instruction-tuning)

## 2. 训练入口和 gpu39 路线

| 上游 | 已检查的入口及用途 |
| --- | --- |
| Fourier 官方代码 `3e30ffa8dd24fde54f1326cacf217529344f6a16` | `integrations/llava/monkey_patch.py::apply_to_llava` 覆盖 `LlavaMetaForCausalLM.encode_images`。将同一个算子接入 SFT 前向，保留内部 FP32 DCT/iDCT 与回转输入 dtype。24×24 CLIP patch 网格用 reserve=8 或 6，每图实际送入 LLM 64 或 36 个视觉 token。公开树未找到专用训练 launcher。 [插点](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/llava/monkey_patch.py#L21-L25) · [算子](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/compress.py) |
| 原版 LLaVA `c121f0432da27facab705978f83c4ada465e46fd` | `scripts/v1_5/pretrain.sh` 和 `finetune_lora.sh` 是起点。后者用 Vicuna-13B-v1.5、预训练 projector、r=128/α=256、BF16/TF32、ZeRO-3 和 1 epoch，`train_mem.py` 指定 FlashAttention 2。E007 从完整 Fourier-144 checkpoint 续训，须保留其 projector 初始化。 [对齐脚本](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/v1_5/pretrain.sh) · [LoRA 脚本](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/v1_5/finetune_lora.sh) · [训练入口](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/train/train_mem.py) |
| LoRA / QLoRA / DeepSpeed | 原始 LoRA（ICLR 2022，arXiv:2106.09685v2，PDF p.4 §4.1）提供冻结主权重、更新低秩矩阵的定义。QLoRA（NeurIPS 2023，arXiv:2305.14314v1，PDF pp.4–6 §§3–4）给出 NF4、双量化、分页优化器，及语言模型全线性层的消融。官方 QLoRA 仓只作量化训练参考，保留原生 LLaVA 图文数据路径。ZeRO-3 用于 16-bit 底座的参数分片候选。 [LoRA](https://arxiv.org/pdf/2106.09685v2#page=4) · [QLoRA](https://arxiv.org/pdf/2305.14314v1#page=4) · [QLoRA 实现](https://github.com/artidoro/qlora) · [ZeRO](https://www.deepspeed.ai/tutorials/zero/) |
| QueCC `bdedebdf8f4bf7a48c916357ec1dc5dc2720b606` | 已读作者仓的训练说明及 `scripts/v1_5/finetune.sh`。它展示如何把另一种压缩器接入 LLaVA 图文两阶段训练。其 7B 脚本和算子只供工程对照。 [作者仓](https://github.com/locuslab/llava-token-compression/tree/bdedebdf8f4bf7a48c916357ec1dc5dc2720b606) · [训练脚本](https://github.com/locuslab/llava-token-compression/blob/bdedebdf8f4bf7a48c916357ec1dc5dc2720b606/scripts/v1_5/finetune.sh) |

- **首选 QLoRA。** 使用官方 `whyisverysmart/Fourier-LLaVA-v1.5-13B-144` 完整权重（与现有 E006 本地锁记录一致，HF revision `afdc9c9e4fa12d31a00af2eda7ffb8467a3317fe`）。只量化冻结的 LLM 主干到 NF4，计算用 FP16，CLIP 冻结，projector 保持可训练且不量化。候选配置为 microbatch 1、梯度检查点、梯度累积、SDPA 或 eager，先验证单卡。LoRA 列出 attention 和 MLP 实际 target 清单，排除视觉塔、projector、LM head。首轮 rank/α、序列上限和优化器留待实现配置锁定，论文 r=128/α=256 作为参考。 [官方权重集合](https://huggingface.co/collections/whyisverysmart/fourier-compressor) · [NVIDIA Tensor Core 精度表](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/05-appendices/compute-capabilities.html) · [bitsandbytes CUDA 支持](https://huggingface.co/docs/bitsandbytes/main/en/installation#nvidia-cuda)
- **备选 FP16 LoRA。** gpu39 单卡放不下 13B 半精度底座。按 13.3B 参数 × 2 字节估算，整模约 26.7 GB（24.9 GiB，仅权重），训练另计激活、LoRA、优化器与通信峰值。FP16 + ZeRO-3 可候选，必要时测 CPU offload 与宿主内存。单卡 QLoRA 跑通才考虑用多卡 DDP 提吞吐，逐卡仍保留一份量化模型。各路线先测实际空闲 PCIe 拓扑、峰值和稳定吞吐。 [既有体积估算](../../designs/reproduction-playbook.md)
- **代码核查重点。** 原版 `train.py::train` 有 k-bit/PEFT 路径及 projector 跳过量化设置。其 `tune_mm_mlp_adapter` 分支会先冻结整模，再只开 projector。组合臂需显式核对 projector 与 LoRA 的参数清单、梯度和权重变化。原生 k-bit 路径会把 projector 转为计算 dtype。首选路线保留可训练 projector 和 LoRA 参数为 FP32，并用 FP16 autocast，验证 GradScaler、反向与实际优化器更新。LLaVA 视觉塔可随输入图像返回 FP32 特征，试跑需确认进入 DCT 的特征已显式转为 FP16，内部变换仍用 FP32。训练目标沿用 LLaVA 的答案 token 自回归交叉熵，核查图像位置及提示的 ignore mask、长样本的有效监督。分别保存 LoRA、projector 和恢复所需的训练状态，在新进程校验重载及断点续训。 [k-bit 与 LoRA 入口](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/train/train.py#L728-L812) · [冻结与保存](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/train/train.py#L842-L914) · [视觉塔输出 dtype](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/multimodal_encoder/clip_encoder.py#L41-L52) · [PEFT AMP 说明](https://huggingface.co/docs/peft/main/en/developer_guides/troubleshooting#valueerror-attempting-to-unscale-fp16-gradients)

## 3. 分阶段验收

| 阶段 | 工作与验收 |
| --- | --- |
| A · 静态锁定 | 固定模型、视觉塔、算子、源标注和图像文件清单。按源图分组抽取 665K 的训练与 dev 子集，保留抽样 seed、来源构成、缺图和解码统计。用源数据集图像 ID 和解码图像指纹查 OCRBench、GQA testdev 交叉重叠，重编码样本补查近重复。从训练与 dev 移除命中的图像及所有关联问答，记录无法核验的来源。 |
| B · 64 档试跑 | 固定 144 初始化，先在新进程验证未经训练的 144／64 前向，再做 64 的少步训练。放行标准为实际 LLM 视觉槽数正确，loss、梯度有限，只有计划模块发生更新，重载能恢复输出，断点能续跑。短测峰值显存、宿主 RAM、每秒样本、数据读取及保存开销，稳态吞吐按实际训练规模复测。先有实测再按“样本数 × epoch ÷ 稳态吞吐 + 保存和评测用时”定墙钟。 |
| C · 64 档质量 | 同权重未适配 144 提供参考。主要比较同一初始化的 **64 直接推理** 与 **64 续训后推理**，评测用相同精度、图像、提示、解码和评分器。QLoRA 主对比两臂使用相同量化底座。只有要归因于“64 预算本身参与了训练”时，加入相同数据、更新步数、LoRA 目标和超参的 144 续训臂，并在 64 槽评测。核对两臂在视觉槽插入及截断后仍保留相同的有效答案 token。 |
| D · 36 档与扩展 | 64 验收后，再从同一 144 起点独立训练 36，配 36 直接推理对照，避免 64→36 多一次训练暴露。若小规模适配收益稳定，再议更大子集、FP16 对照或论文式两阶段。 |

质量优先沿用 OCRBench v1 的 50 道异形文字和 200 道场景文字问答，分别报告错→对、对→错及分母。旧切片已经用于 7B 分析，只作冻结的配对诊断，超参选择只看独立 dev。OCRBench 的 200 道场景问答中，TextVQA 和 OCRVQA 各占 50 道（primary-paper），两者也在 665K 的图像来源里。给出重叠过滤的覆盖率和配对分母，来源无法核实的结果留作描述性诊断。如果需要确认泛化，再预先冻结独立样本。GQA balanced testdev 检查通用 VQA 是否退化，验收复用固定评分器。训练前锁定主要指标、最小有意义的收益及可接受退化幅度。 [E002 数据锁](../E002-llava-fourier-budget-sweep/datasets.lock.json) · [E002 评测协议](../E002-llava-fourier-budget-sweep/PLAN.md) · [OCRBench arXiv:2305.07895v7，PDF p.15 表 5](https://arxiv.org/pdf/2305.07895v7#page=15)

## 4. 当前边界与后续交付

- **Literature `partial`**，已查上列章节和对照开源入口。**Code**，Fourier 算子及 LLaVA 上游关键路径为 `core-path-verified`（静态），E007 训练入口待实现。**Resources `requirements-listed`**，gpu39 环境、训练图像和可用资源未核。**Execution milestone `not-run`**，**latest run `n/a`**。
- 下轮补训练/评测配置、训练与 dev 清单、可运行入口及锁文件。每个 Run 留运行命令、实际软件和设备、有效 batch、暴露样本、梯度与峰值、adapter/projector 哈希、原始预测、逐题分数与失败记录。先锁定 gpu39 的卡数范围、磁盘、墙钟和可执行范围，再进入 Tier 3。
- 独立静态审查（2026-12-10）：原生 k-bit projector 精度与联合更新 → 核到转换位置，补 FP32 可训练参数和实际优化器步验收。OCRBench 与 665K 来源交叉 → 核到 OCRBench 表 5，补训练与 dev 排除规则及覆盖边界。运行行为仍待试跑确认。
