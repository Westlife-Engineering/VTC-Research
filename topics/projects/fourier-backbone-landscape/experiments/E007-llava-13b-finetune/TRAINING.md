# E007 · 训练技术附录

2026-12-10 · Tier 2。训练入口见 [train.py](train.py)，模型与数据见 [资产锁](assets.lock.json) 和 [DATA.md](DATA.md)，正式配置见 [recipe.json](recipe.json)。以下源码核查为静态，所有安装、环境验收、显存和备选配置均为 `unverified`。

## 1. 初始化与上游依据

- 64 和 256 各开新进程，从 `liuhaotian/llava-v1.5-13b@901a44b9113dea67b976e71f58d4e372cf9de81a` 加载原始 LLM 和 `mlp2x_gelu` 的四个 projector 张量，再以相同种子单独创建 LoRA。原始索引有 407 键，其中 40 个是旧版 `self_attn.rotary_emb.inv_freq`，4 个属于 projector，CLIP 权重另载。Transformers 4.40.2 将 `inv_freq` 注册为非持久化 buffer。锁住源 shard 哈希，加载检查只允许这些旧 RoPE 键出现在 `unexpected_keys`，要求 `missing_keys`、`mismatched_keys` 和 `error_msgs` 为空。LoRA 默认初始化为 A 随机、B 为零，projector 从本臂载入的原始参数开始参与梯度更新。 [固定模型配置](https://huggingface.co/liuhaotian/llava-v1.5-13b/blob/901a44b9113dea67b976e71f58d4e372cf9de81a/config.json) · [固定 shard 索引](https://huggingface.co/liuhaotian/llava-v1.5-13b/blob/901a44b9113dea67b976e71f58d4e372cf9de81a/pytorch_model.bin.index.json) · [LlamaRotaryEmbedding](https://github.com/huggingface/transformers/blob/4fdf58afb72b0754da30037fc800b6044e7d9c99/src/transformers/models/llama/modeling_llama.py#L96) · [PEFT LoraLayer.reset_lora_parameters](https://github.com/huggingface/peft/blob/8221246f2f48b665c853605e1d0ddaf1d0ce39c9/src/peft/tuners/lora/layer.py)
- 固定 CLIP `openai/clip-vit-large-patch14-336@ce19dc912ca5cd21c8a653c79e251e808ccabcd1`，`pad` 预处理，取第 −2 层并去 CLS，得到每张图 24×24、通道宽 1,024 的 patch 特征。官方 Fourier 补丁接在 CLIP 和 projector 之间，`compress_square(reserve=8/16, norm="ortho")` 在 FP32 中做 DCT、保留左上低频方块并做 iDCT，然后恢复输入 dtype。CLIP 保持 FP16、冻结、eval，输入图张量显式 FP16，因为 `CLIPVisionTower.forward` 会将输出转换回图张量 dtype，而 `compress` 的输入契约是 FP16/BF16。每条样本只有一个图像位，拼接长度为 `L_raw − 1 + K`，所以共享 `L_raw ≤ 769` 由 256 档的 1,024 上限决定，64 档最高 832。projector 输出长度与送入 LLM 的视觉槽位均需实查，视觉槽标签全部为 −100。 [CLIPVisionTower](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/multimodal_encoder/clip_encoder.py) · [apply_to_llava](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/llava/monkey_patch.py#L4) · [compress_square](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/compress.py#L6) · [多模态拼接](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py#L140)
- `primary-paper` Fourier 作者所述 LLaVA 配方先做 558K 对齐，再做 665K SFT，Stage 2 为 2 epoch、全局 batch 256、LoRA r/α=128/256，LLM/projector 学习率分别为 2e−4/2e−5。论文 13B 的压缩结果为 144 档，256 与 64 两行属于 7B。E007 采用已经完成原始指令微调的 vanilla 13B、训练样本目标 4,096、1 epoch、全局 batch 16、r/α=8/16，回答同一基础模型在指定预算下短程适配后的质量变化。 [Fourier Compressor，ECCV 2026 Spotlight 见作者仓库](https://github.com/whyisverysmart/Fourier-Compressor/tree/3e30ffa8dd24fde54f1326cacf217529344f6a16) · [arXiv:2508.06038v3 PDF p.8–9 §5.1/Table 2](https://arxiv.org/pdf/2508.06038v3#page=8) · [PDF p.10 Table 3](https://arxiv.org/pdf/2508.06038v3#page=10)
- `primary-paper` QLoRA 的 NF4、双量化和覆盖 transformer block 全部线性层提供此处的量化/插入依据。作者代码的文本实验使用 BF16 计算、paged AdamW，13B Guanaco 启动脚本使用 r=64、α=16。E007 用 FP16 计算、分页 8-bit AdamW 矩量、FP32 LoRA 与 projector 参数。LLaVA 自带 13B LoRA 启动脚本从 Vicuna 13B 与预对齐 projector 起步，用 BF16、ZeRO-3、r/α=128/256 和 665K。其 `train.py::train` 量化加载同时传 `load_in_4bit/load_in_8bit` 和 `quantization_config`，此组合在 Transformers 4.40.2 抛错。E007 使用独立循环，复用 LLaVA 的模型和数据处理。 [QLoRA，NeurIPS 2023 正式版 PDF p.3–5 §3](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=3) · [PDF p.18–19 App. D.2–D.3](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=18) · [QLoRA qlora.py / get_accelerate_model](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L289) · [Guanaco 13B](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/scripts/finetune_guanaco_13b.sh) · [LLaVA finetune_lora.sh](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/v1_5/finetune_lora.sh) · [Transformers from_pretrained](https://github.com/huggingface/transformers/blob/4fdf58afb72b0754da30037fc800b6044e7d9c99/src/transformers/modeling_utils.py#L3076)

## 2. 量化、梯度与模型持久化

| 项目 | 配方与运行时验收 |
| --- | --- |
| NF4 范围 | `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=["mm_projector","lm_head","vision_tower"])`，作为唯一量化参数传给 `from_pretrained`。4.40.2 对 NF4 同样使用这份 skip 列表，显式列表替代自动排除项。构建后核对 40 层各 7 个 `bnb.nn.Linear4bit`，分别为 q/k/v/o 和 gate/up/down，共 280 个。它们的 `Params4bit` 保持冻结且有有效 `quant_state`，embedding、RMSNorm、LM head、projector 和 CLIP 使用常规参数。 [Bnb4BitHfQuantizer](https://github.com/huggingface/transformers/blob/4fdf58afb72b0754da30037fc800b6044e7d9c99/src/transformers/quantizers/quantizer_bnb_4bit.py#L255) · [替换规则](https://github.com/huggingface/transformers/blob/4fdf58afb72b0754da30037fc800b6044e7d9c99/src/transformers/integrations/bitsandbytes.py#L140) |
| 参数与计算 dtype | 先冻结模型，再显式将 LoRA A/B 和 projector 保存为 FP32，并开放这两组梯度。冻结的 embedding、LM head、RMSNorm 保持 FP16。PEFT 0.10.0 的 `prepare_model_for_kbit_training` 会把非 `Params4bit` 的所有 FP16/BF16 参数升至 FP32，本入口直接执行冻结、选定参数上转及非重入梯度检查点。bitsandbytes 0.43.3 的 `Linear4bit.set_compute_type` 在首次前向遇到 FP32/BF16 输入时会采用输入 dtype，`forward` 会将输出转回输入 dtype。验收覆盖 FP16 多模态拼接、首层及后续层激活和实际 `compute_dtype`，并保证 projector 在线性层 FP16 autocast 下运行。 [PEFT prepare](https://github.com/huggingface/peft/blob/8221246f2f48b665c853605e1d0ddaf1d0ce39c9/src/peft/utils/other.py#L75) · [bnb Linear4bit](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/2e03d3440f5bcc57fd9d6ee4d7ff1b7bc10589e7/bitsandbytes/nn/modules.py#L424) |
| 参数计数 | 280 对 A/B 共 560 个张量，`40 × 8 × [4 × (2 × 5120) + 3 × (5120 + 13824)] = 31,293,440` 个 LoRA 参数。两层含 bias 的 projector 有 `1024 × 5120 + 5120² + 2 × 5120 = 31,467,520` 个参数。总计 62,760,960 个 FP32 可训练参数。优化器只收这两组，各组学习率固定于配方。 [LLaVA projector builder](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/multimodal_projector/builder.py) |
| 计算图与归约 | `use_cache=False`，非重入梯度检查点，model train 且 CLIP eval，FP16 autocast 和动态 GradScaler。先计算 16 个样本中因果移位后全部有效监督 token 数 `S`，再对各样本反传 `mean_loss × n_i/S`，unscale 后做全局范数裁剪 1.0。Llama 上游生成全词表 logits 后转 FP32，交叉熵忽略 −100。 [LlamaForCausalLM.forward](https://github.com/huggingface/transformers/blob/4fdf58afb72b0754da30037fc800b6044e7d9c99/src/transformers/models/llama/modeling_llama.py#L1165) |
| AdamW 实现 | 主路径使用 `bitsandbytes.optim.PagedAdamW8bit`，版本 0.43.3，两个固定学习率组，β=(0.9,0.999)、ε=1e−8、weight decay 0，固定 `min_8bit_size=4096`、`block_wise=True`、`percentile_clipping=100`。构造器将 8-bit 和分页选项传给 `Optimizer2State`。这两个选择分别影响矩量 dtype 和内存分配，参数本身及梯度仍为 FP32。 [PagedAdamW8bit](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/2e03d3440f5bcc57fd9d6ee4d7ff1b7bc10589e7/bitsandbytes/optim/adamw.py#L251) · [Optimizer2State.init_state](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/2e03d3440f5bcc57fd9d6ee4d7ff1b7bc10589e7/bitsandbytes/optim/optimizer.py#L423) |
| 页与核 | `Optimizer8bit.get_state_buffer` 对单张量元素数 ≥100,000 的矩量调用 `get_paged`，以 CUDA managed memory 分配，注册到该进程的 GlobalPageManager，并随当前参数的更新预取；普通小张量矩量在参数所在 CUDA 设备。以当前张量形状计算，564 个参数张量都达到 4,096 个元素，均有 uint8 双矩量；其中 120 个 LoRA 矩阵和 2 个 projector 权重符合分页条件，共 244 个分页矩量。 `block_wise=True` 按每 2,048 元素保留一对 FP32 absmax，并共用两张 quantization map。分页迁移和单参数 CUDA 同步会影响吞吐，需用真实更新测时。 [分页分配与逐参数更新](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/2e03d3440f5bcc57fd9d6ee4d7ff1b7bc10589e7/bitsandbytes/optim/optimizer.py#L257) · [get_paged 和 prefetch_tensor](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/2e03d3440f5bcc57fd9d6ee4d7ff1b7bc10589e7/bitsandbytes/functional.py#L187) |
| 导出 | 按预算保存 PEFT adapter 与完整 projector，重载核对模型和配方身份、张量及同输入 logits。LLaVA 的 `maybe_zero_3` 在检查 `ds_id` 前导入 DeepSpeed，单卡保存走仓内 PEFT 和 torch/safetensors 路径。 [PEFT save_pretrained](https://github.com/huggingface/peft/blob/8221246f2f48b665c853605e1d0ddaf1d0ce39c9/src/peft/peft_model.py) · [LLaVA maybe_zero_3](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/train/train.py#L115) |

### FP16 溢出与学习率

GradScaler 初值 1,024。对某个窗口，保存窗口起点 RNG 与数据位置；累积梯度后，`unscale_` 每次尝试只调用一次。有限梯度做裁剪，`scaler.step(optimizer)` 与 `scaler.update()` 按此顺序执行。单优化器配置下，`update()` 后 scale 下降表明检测到溢出并跳过 optimizer step。也可通过 optimizer step post-hook 直接记录是否调用了底层更新，`PagedAdamW8bit.step` 返回值为 `None` 时两种情况都可能发生。发现 overflow 时用降低后的 scale 恢复同一批 16 条输入和窗口起始 RNG，清掉旧梯度再计算。有效步数、scheduler、样本游标、checkpoint 边界只在实际更新后推进。单窗口累计 5 次 overflow 熔断，保留样本 ID、失败位置、scale、损失和显存；若前向精度下 loss 本身非有限，记录并停止。 [PyTorch 2.5.1 GradScaler](https://github.com/pytorch/pytorch/blob/a8d6afb511a69687bbb2b7e88a3cf67917e1697e/torch/amp/grad_scaler.py#L355) · [bnb optimizer step](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/2e03d3440f5bcc57fd9d6ee4d7ff1b7bc10589e7/bitsandbytes/optim/optimizer.py#L257)

前 8 个**成功更新**的 LR 因子依次为 `1/8, 2/8, …, 8/8`，以 LoRA 2e−4、projector 1e−4 为峰值，首次 optimizer step 使用 LoRA 2.5e−5、projector 1.25e−5。随后走 256 步配方的 cosine 部分。若用 `LambdaLR`，初始化时即计算索引 0 的因子；显式记录实际更新前的两组 LR 和恢复时的 scheduler 索引。溢出重试使用同一 LR 因子。 [PyTorch 2.5.1 LRScheduler](https://github.com/pytorch/pytorch/blob/a8d6afb511a69687bbb2b7e88a3cf67917e1697e/torch/optim/lr_scheduler.py#L74) · [Transformers cosine 实现](https://github.com/huggingface/transformers/blob/4fdf58afb72b0754da30037fc800b6044e7d9c99/src/transformers/optimization.py)

### 分页优化器断点

bnb 0.43.3 的 `load_state_dict` 按参数组顺序匹配并将 `state1`、`state2` 等移动到参数设备。普通 Torch 载入张量既没有原 CUDA UVM 分配，也未登记页管理器。已加载的状态非空后，下次 `step` 会跳过惰性初始化。直接调用上游 `load_state_dict` 会改变矩量驻留路径，使重载显存峰值和后续吞吐失去可比性。 [load_state_dict、to_gpu 与 step](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/2e03d3440f5bcc57fd9d6ee4d7ff1b7bc10589e7/bitsandbytes/optim/optimizer.py#L156)

1. 在成功更新边界同步 CUDA，保存状态树中每个张量的独立普通 CPU 副本（`detach().cpu().clone()`）。同时记录有序参数全名、所在组、形状、dtype、量化及分页配置、当前 LR、optimizer step、scheduler、GradScaler、CPU/CUDA/Python/NumPy RNG 和数据游标。
2. 新进程用 `map_location="cpu"` 读回并校验键、形状、dtype、顺序和组配置。对已存在于保存状态中的每个参数调用固定版 `optimizer.init_state(group, p, group_index, param_index)`，建立原版 CUDA 与 UVM 缓冲、页管理器登记及 Q maps。原地复制保存的 `state1/state2/qmap/absmax` 张量，恢复 Python step 值。只针对原 `get_state_buffer` 创建的页核验 `is_paged`、`page_deviceid` 及管理器中对象身份；保留新建的缓冲句柄。恢复实际组 LR 和 scheduler/scaler，确保预取前同步。采用公共 `load_state_dict` 再生分页会先在 GPU 上产生一份普通矩量副本，当前实现优先直接从 CPU 状态填充。 [Optimizer2State.init_state](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/2e03d3440f5bcc57fd9d6ee4d7ff1b7bc10589e7/bitsandbytes/optim/optimizer.py#L423)
3. 在两档的短跑中比较连续 4 步与 2+2 续跑。核对 load 后尚未更新的矩量内容、分页标记、step、LR、scale 和数据位置，再比剩余各步同窗口的 loss、最终权重、固定输入 logits 及两条执行路径的显存。验收需覆盖实际 paged 参数和普通 CUDA 矩量，避免标记丢失的恢复被误判为可用。

## 3. 主路径环境

gpu39 目标是 RTX 2080 Ti（SM 7.5）。Torch wheel 自带 CUDA 11.8 用户态运行库。核对驱动版本、`torch.version.cuda`、`torch.cuda.get_device_capability()`、bnb CUDA 动态库和实际 SDPA 内核行为。bnb 0.43.3 发布文档列出 CUDA 11.0–12.5 与 NF4/FP4 所需 GPU 代际，`cextension.py::get_cuda_bnb_library_path` 通过 Torch CUDA 版本选 `libbitsandbytes_cuda118.so`，`BNB_CUDA_VERSION` 会覆盖选择。 [Torch 官方 cu118 wheel 命令](https://pytorch.org/get-started/previous-versions/) · [bnb 0.43.3 安装表](https://huggingface.co/docs/bitsandbytes/v0.43.3/en/installation#cuda) · [CUDA loader](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/2e03d3440f5bcc57fd9d6ee4d7ff1b7bc10589e7/bitsandbytes/cextension.py#L26)

LLaVA 上游包声明固定 Torch 2.1.2、Transformers 4.37.2、Accelerate 0.21.0，直接安装会改动配方版本。沿用 E002 的仓外源码路径注入方式。已静查该 LLaVA 版本的 `llava.train.llava_trainer` 从 `transformers.trainer` 导入的 `is_sagemaker_mp_enabled`、`get_parameter_names`、`has_length`、`ALL_LAYERNORM_LAYERS`、`logger` 在 4.40.2 都存在，对 `LazySupervisedDataset` 的实际导入仍要验收。训练与生成沿用 E002 的固定本地 CLIP 路径和 `cache_position` 兼容模块。Fourier 基础包只依赖 Torch，LLaVA 路径使用基础包。 [LLaVA 包约束](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/pyproject.toml) · [LLaVATrainer imports](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/train/llava_trainer.py#L7) · [Transformers Trainer](https://github.com/huggingface/transformers/blob/4fdf58afb72b0754da30037fc800b6044e7d9c99/src/transformers/trainer.py) · [Fourier 包约束](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/pyproject.toml) · [E002 兼容模块](../E002-llava-fourier-budget-sweep/llava_compat.py)

训练、数据处理和评测共用 `~/vtc-envs/e007-llava-13b-finetune/env`，运行根为 `~/vtc-runs/e007-llava-13b-finetune`。用 E002 的 cu118 环境准备脚本加载已锁定的 `lmms-eval`、Fourier 与 LLaVA 源码；默认指向现有的 `~/vtc-envs/fourier-llava/src/LLaVA`。E002 脚本的 Python 自动安装只锁主次版本，先以现有 3.10.18 解释器创建 E007 venv，或用已经验证的 uv 安装该补丁版本并预建同一目录，再调用 E002 引导。 `LlamaTokenizer(legacy=False)` 从 SentencePiece 模型读取 protobuf。 [E002 环境引导](../E002-llava-fourier-budget-sweep/prepare_env.sh) · [E002 cu118 依赖](../E002-llava-fourier-budget-sweep/requirements-cu118.txt) · [LlamaTokenizer.get_spm_processor](https://github.com/huggingface/transformers/blob/4fdf58afb72b0754da30037fc800b6044e7d9c99/src/transformers/models/llama/tokenization_llama.py)

以下从 E007 目录执行（`unverified`），先按 §4 核对实际磁盘与缓存预算。

```bash
set -euo pipefail
export FOURIER_ENV="$HOME/vtc-envs/e007-llava-13b-finetune"
export FOURIER_RUNS_HOME="$HOME/vtc-runs/e007-llava-13b-finetune"
export LLAVA_SRC="${LLAVA_SRC:-$HOME/vtc-envs/fourier-llava/src/LLaVA}"
export VTC_ASSETS_HOME="${VTC_ASSETS_HOME:-$HOME/vtc-assets}"
export TMPDIR="$FOURIER_ENV/tmp"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME BNB_CUDA_VERSION
mkdir -p "$TMPDIR" "$FOURIER_RUNS_HOME"
if [[ ! -x "$FOURIER_ENV/env/bin/python" ]]; then
  e007_boot_python="${E007_PYTHON_31018:-$HOME/vtc-envs/fourier-llava/env/bin/python}"
  "$e007_boot_python" -c 'import sys; assert sys.version_info[:3] == (3, 10, 18)'
  "$e007_boot_python" -m venv "$FOURIER_ENV/env"
fi
export E007_PY="$FOURIER_ENV/env/bin/python"
"$E007_PY" -c 'import sys; assert sys.version_info[:3] == (3, 10, 18)'
FOURIER_ENV_CHECK=static FOURIER_TORCH_BUILD=cu118 \
  bash ../E002-llava-fourier-budget-sweep/prepare_env.sh
"$E007_PY" -m pip install 'bitsandbytes==0.43.3' 'tokenizers==0.19.1' \
  'protobuf==4.25.3' 'safetensors==0.4.5' 'Pillow==10.4.0'
"$E007_PY" -m pip check
"$E007_PY" -m pip freeze --all > "$FOURIER_RUNS_HOME/pip-freeze.txt"
"$E007_PY" - <<'PYTHON'
import torch
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
from llava.train.train import DataArguments, LazySupervisedDataset
from fourier_compressor.integrations.llava import apply_to_llava
from lmms_eval.models.simple.llava import Llava

assert torch.__version__ == "2.5.1+cu118" and torch.version.cuda == "11.8"
PYTHON
```

### CUDA 分配器

单卡 GPU 入口在进程启动前设 `PYTORCH_CUDA_ALLOC_CONF=backend:native,expandable_segments:True`。Torch 2.5.1 的 CMake 在非 Windows CUDA 的 `c10_cuda` 构建启用 driver API，分配器依赖驱动提供 `cuMemAddressReserve`、`cuMemCreate`、`cuMemMap` 和 `cuMemSetAccess` 等虚拟内存 API。Linux cu118 的编译分支支持调用这些接口，是否能对 gpu39 的实际驱动和卡建立映射须以分配烟测判定。确认 native 后端、进程无 unsupported 警告，并在一次实际 CUDA 分配后用 allocator snapshot 核对 expandable 段。驱动返回失败时保留环境、错误和峰值，在授权范围内以新进程切回默认 native allocator，并将两次记录分开。 [2.5.1 c10_cuda CMake](https://github.com/pytorch/pytorch/blob/a8d6afb511a69687bbb2b7e88a3cf67917e1697e/c10/cuda/CMakeLists.txt#L69) · [CUDAAllocatorConfig](https://github.com/pytorch/pytorch/blob/a8d6afb511a69687bbb2b7e88a3cf67917e1697e/c10/cuda/CUDAAllocatorConfig.h#L25) · [native allocator 与限制](https://github.com/pytorch/pytorch/blob/a8d6afb511a69687bbb2b7e88a3cf67917e1697e/c10/cuda/CUDACachingAllocator.cpp#L260)

该选项减少变长样本的 CUDA 分配碎片，可增加首次映射开销。bnb managed pages 独立分配，峰值同时记录 PyTorch allocated/reserved 和进程 GPU 驻留。单卡数据输入在 CPU，避免通过 CUDA IPC 向子进程传递这些段中的张量。PyTorch 2.5.1 普通 `cudaDeviceEnablePeerAccess` 路径无法为 VMM 段启用对等访问，跨进程 IPC 也受版本和内核限制，四卡 ZeRO-3 首次验收沿用默认 native 分配器。 [ExpandableSegment 限制和映射实现](https://github.com/pytorch/pytorch/blob/a8d6afb511a69687bbb2b7e88a3cf67917e1697e/c10/cuda/CUDACachingAllocator.cpp#L330)

进 GPU 前记录 `pip check`、导入位置、`ldd --version`、`nvidia-smi` 和资产哈希。按授权仅暴露选定的空闲设备，运行 `python -m bitsandbytes` 并校验 `bitsandbytes.cextension.lib.compiled_with_cuda`。模块层先试 FP16 SDPA 和 bnb NF4 反传，再进 [PLAN.md](PLAN.md) 的模型级冒烟。模型级保留冻结检查、两组训练梯度范数、长样本的显存峰值和断点重载证据。SDPA 标志用于选 API，性能记录跟踪实际 backend 与是否回落。

## 4. gpu39 资源预算

### 单卡显存

下表基于锁定 LLaVA 配置和源码计算，单位 GiB，均为 `estimate`。训练参数和梯度各占 4 bytes/element。矩量按两个 uint8 数值、每个 2,048 元素块的两个 FP32 absmax 与共享量化表估算；首次成功更新后矩量完整。QLoRA 论文 §3 的双量化块尺寸为 64 和 256，对本表采用约 4.127 bits/weight 的理论平均量。实际 CUDA 分配含量化张量对齐、字典、小 buffer 和工作区。 [模型配置](https://huggingface.co/liuhaotian/llava-v1.5-13b/blob/901a44b9113dea67b976e71f58d4e372cf9de81a/config.json) · [QLoRA PDF p.4–5](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=4) · [bnb MatMul4Bit](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/2e03d3440f5bcc57fd9d6ee4d7ff1b7bc10589e7/bitsandbytes/autograd/_functions.py#L490)

| 项 | 基础假设 | GiB |
| --- | --- | ---: |
| 冻结的 NF4 线性层 | 12,687,769,600 个权重 × 4.127 bit | 6.10 |
| 冻结的 embedding、head、RMSNorm | 328,094,720 个参数 × FP16 | 0.61 |
| 冻结 CLIP ViT-L/14-336 | 约 304M 视觉模型参数 × FP16 | 0.57 |
| LoRA 和 projector 权重及梯度 | 62,760,960 × (4 + 4) bytes | 0.47 |
| AdamW 8-bit 矩量、块统计和量化表 | 全部驻留 GPU 的上界，约 0.117 GiB，其中约 0.083 GiB 矩量可分页 | 0.12 |
| 以上小计 | 假设矩量全驻留，无激活、分配器余量及 CUDA 上下文 | 7.86 |
| 40 层 checkpoint 边界残差 | `40 × seq × 5120 × 2` bytes，seq=832/1024 | 0.32 / 0.39 |
| 单个最大 bnb 临时解量化矩阵 | `5120 × 13824 × 2` bytes，正/反向按当前线性层估算 | 0.13 |
| 单份 FP32 全词表 logits | `seq × 32000 × 4` bytes，seq=832/1024 | 0.10 / 0.12 |

另有 CLIP/DCT 临时量、RoPE、SDPA、单层重算、交叉熵、autocast 暂存、CUDA context 和分配器碎片。若 SDPA 走 math 路径，单份 `40 × 1024²` FP32 attention 矩阵约 0.16 GiB。单卡启动要求显存空闲至少 10.5 GiB（10,752 MiB）且卡上无其他计算进程。根据实际 GPU UUID 启动、每臂各自进程，分别记录加载、首次成功更新、稳定阶段及长样本的 allocated/reserved 峰值与 `nvidia-smi` 进程显存。进程和设备采样用于补充观察 bnb UVM 驻留及 Torch 分配器之外的开销。两臂共有 8,192 个训练 microbatch，墙钟预算由试跑的稳定 step 时间与冻结长度分布推算，另加准备、保存、溢出重试和评测。

### 缓存和落盘

- gpu39 的 `/home` 按当前回报约余 56 GiB，执行前重新读取 `df -h`、`df -i` 和可用用户配额，并按实际挂载位置检查环境、资产与运行根。每个执行阶段开始前，`/home` 可用空间应覆盖**该阶段新增峰值 + 15 GiB 保留空间**。旧 Run、共享缓存与并行任务的变化以临近启动的记录为准。实际新增量达到该阶段额度时暂停继续写入。Vanilla 约 24.30 GiB 的快照已下载，验收时核对本地链接、锁定 revision 与全文件哈希；只使用单份现有 blob。CLIP 和评测 parquet 同样按固定 revision 优先复用已验证缓存，历史可用记录见 [DATA.md](DATA.md)。
- 共用 `~/vtc-assets/cache/hf-hub` 和 `~/vtc-assets/cache/hf-datasets`。模型软链接指向已验哈希的 Hub snapshot；评测 Arrow 产物单独记录 revision 路径及增量占用。E002 准备脚本把 wheel 缓存写在 E007 环境目录，`TMPDIR`、下载暂存和训练运行目录均放 `/home` 自己的仓外路径。训练标注按 0.96 GiB 计，图像按 4,352 张 × 0.1–1 MiB 暂估 0.43–4.25 GiB，另外计入候选补取、索引、Arrow 和临时文件。按 [DATA.md](DATA.md) 只收所需图像与可验证来源。完整训练数据归档约 60 GiB，超出现有空余后再保留 15 GiB 的范畴。
- 续跑断点内，FP32 adapter/projector 张量约 0.234 GiB，8-bit 矩量加块统计约 0.117 GiB，其余 scheduler/scaler/RNG/探针和归档元数据另计。每个完整断点约 **0.35 GiB**，两臂各留 64/128/192/256 共 8 份，预计 **2.81 GiB**。按实际保留的冒烟、断点重试和额外导出数量累加，单次原子写入至少预算一份完整临时断点。环境包、wheel/解压暂存与评测原始输出单独量测，若在同阶段创建则同时计入新增峰值。
- 执行过程保存各阶段起止可用空间、资产缓存命中与新增字节数、Run/attempt 路径、完整 `pip freeze --all`、实际 CLI、源哈希和补丁差异。用已存在、已授权的同一份缓存避免重复写入，只处理本任务产生且可复现的临时文件。 [仓库复现约定](../../../../../protocols/reproducibility.md)

## 5. GPU39 FP16 ZeRO-3 备选

如单卡在固定配方的长样本上 OOM，备选为 gpu39 的 4×2080 Ti，world size=4、每卡 batch=1、梯度累积=4、全局 batch=16。以 FP16 stage 3 分片完整冻结主干和训练参数，AdamW 继续使用两组 LR、FP32 master 参数及 moments。PEFT 参数和 projector 的模型副本在备选中为 FP16。两臂从同一 vanilla revision 全新初始化并使用同一备选精度，直接臂也要用相同的 FP16 底座做匹配质量评测。NF4 与 FP16 运行各自保留证据和配置身份。 [LLaVA 官方 ZeRO-3 示例](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/zero3.json) · [DeepSpeed ZeRO-3](https://www.deepspeed.ai/tutorials/zero/)

按 LLaVA FP16 原权重约 24.30 GiB 估算，4 rank 的均匀静态 shard 约 6.08 GiB/rank，单个 16-bit 最大独立权重（embedding 或 head）约 0.31 GiB，被 gather 时叠加 shard 常驻。在按每 rank 另备一份 FP16 CLIP（约 0.57 GiB）估算的情况下，仍须计入 bucket、临时 gather、激活和通信缓冲。两张 11 GiB 卡单靠分片连 FP16 LLaVA 权重也放不下。默认仅本机 GPU 互联，无 NVMe/CPU offload，现场按实际 rank 峰值及 NCCL 连通性验收，显存与速度不按卡数线性外推。

备选使用独立 DeepSpeed 配置，环境准备另待授权，额外候选 `deepspeed==0.14.5`（`eb07d41f959bda6c76b106c1c1c40493720b2fb8`）。用 `DS_BUILD_OPS=0 "$E007_PY" -m pip install 'deepspeed==0.14.5'` 准备备选依赖，验收 `python -m pip check` 和 `ds_report`。使用 Torch launcher `python -m torch.distributed.run --standalone --nproc_per_node=4` 驱动专用入口。该版本 DeepSpeed 自带 Elastic agent 的备用端口逻辑把 PyTorch 2.5.1 返回的整数当作 socket，因此用 torchrun 自己的 rendezvous。PyTorch AdamW 已在 DeepSpeed ZeRO 的受支持优化器清单中，用客户端优化器可避免 FusedAdam JIT。 [DeepSpeed Elastic agent](https://github.com/microsoft/DeepSpeed/blob/eb07d41f959bda6c76b106c1c1c40493720b2fb8/deepspeed/elasticity/elastic_agent.py#L45) · [Torch 2.5.1 get_free_port](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/elastic/utils/distributed.py) · [ZeRO 支持的优化器](https://github.com/microsoft/DeepSpeed/blob/eb07d41f959bda6c76b106c1c1c40493720b2fb8/deepspeed/runtime/zero/utils.py#L43)

裸循环用显式值（`unverified`）；下面 bucket 与工作集字段的单位是参数元素，待容量冒烟验证。

```json
{
  "fp16": {"enabled": true, "loss_scale": 0, "initial_scale_power": 12, "loss_scale_window": 1000, "hysteresis": 2, "min_loss_scale": 1},
  "bf16": {"enabled": false},
  "train_micro_batch_size_per_gpu": 1,
  "train_batch_size": 16,
  "gradient_accumulation_steps": 4,
  "gradient_clipping": 1.0,
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": false,
    "contiguous_gradients": true,
    "reduce_scatter": true,
    "reduce_bucket_size": 16777216,
    "stage3_prefetch_bucket_size": 16777216,
    "stage3_param_persistence_threshold": 10000,
    "stage3_max_live_parameters": 250000000,
    "stage3_max_reuse_distance": 250000000,
    "stage3_gather_16bit_weights_on_model_save": false
  }
}
```

1. 设置 `LOCAL_RANK` 设备并初始化 NCCL。先创建并持续持有 `transformers.integrations.HfDeepSpeedConfig`，然后用 FP16、相同 revision 和补丁加载模型。4.40.2 的普通 FP16 路径会在 `from_pretrained` 中启用 `deepspeed.zero.Init`，应省去 `device_map`、量化配置和 `low_cpu_mem_usage=True`。CLIP 可在同一上下文中从锁定本地权重加载，核查实际是否已分片，避免对整个已分片模型调用 `.to()`。每 rank 确认启用 stage 3、原 projector 四键载入、分片设备正确。参数在分片后用 `ds_shape`/`ds_numel` 或 gather 核对。 [HfDeepSpeedConfig](https://github.com/huggingface/transformers/blob/4fdf58afb72b0754da30037fc800b6044e7d9c99/src/transformers/integrations/deepspeed.py#L62) · [Transformers 加载分支](https://github.com/huggingface/transformers/blob/4fdf58afb72b0754da30037fc800b6044e7d9c99/src/transformers/modeling_utils.py#L3529)
2. 注入新 LoRA，冻结清单与单卡相同，projector 保持可训练。用两组 `torch.optim.AdamW(..., foreach=False, fused=False)` 及同一 cosine 调度交给 `deepspeed.initialize`。保持非重入 checkpoint、cache 关闭及 CLIP eval，把多模态拼接和模型调用置于同一次 `engine.forward`，使 ZeRO-3 hooks 覆盖实际访问。每个全局 16 样本窗口按固定顺序配给 4 rank，先 all-reduce 监督 token 总数 `S`。按默认 DP 梯度取平均语义，各 rank 每个 microbatch 调用 `engine.backward(loss_sum * world_size / S, scale_wrt_gas=False)` 和 `engine.step()`，以免重复除累积步数。冒烟核对丢弃、重复、overflow、归约与时序，并比较同一 16 样本窗口对参考 token 加权损失与梯度。 [DeepSpeedEngine.backward/step](https://github.com/microsoft/DeepSpeed/blob/eb07d41f959bda6c76b106c1c1c40493720b2fb8/deepspeed/runtime/engine.py#L1968) · [Stage 3 梯度归约](https://github.com/microsoft/DeepSpeed/blob/eb07d41f959bda6c76b106c1c1c40493720b2fb8/deepspeed/runtime/zero/stage3.py)
3. 在 optimizer-update 边界，由各 rank 同步保存各自续跑状态。候选做法是 `engine.save_checkpoint(..., exclude_frozen_parameters=True)`，重载时先建同一锁定底座和新 engine，验收跨保存点数据游标和状态等价。推理导出时所有 rank 按相同顺序用 `deepspeed.zero.GatheredParameters` 仅收集 LoRA 和 projector，rank 0 保存。以原 FP16 base、同一预算接入 adapter 和 projector，验收重载 logits。保存路线与主路径的 FP32 adapter 配方身份分别记录。 [ZeRO-3 checkpoint](https://github.com/microsoft/DeepSpeed/blob/eb07d41f959bda6c76b106c1c1c40493720b2fb8/deepspeed/runtime/engine.py#L3100) · [GatheredParameters](https://github.com/microsoft/DeepSpeed/blob/eb07d41f959bda6c76b106c1c1c40493720b2fb8/deepspeed/runtime/zero/partition_parameters.py)

**状态。** 上游相关路径为 `core-path-verified`（静态），gpu39 依赖、GPU 及资产为 `requirements-listed`，正式训练 `not-run`，latest run `n/a`。备选方案需单独实现和验收，现有入口服务单卡 QLoRA。
