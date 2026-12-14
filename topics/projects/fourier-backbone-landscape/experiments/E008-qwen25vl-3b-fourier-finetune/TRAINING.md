# E008 训练实现与验收

## 固定源码

| 组件 | 固定版本与已核查入口 |
| --- | --- |
| Qwen2.5-VL-3B-Instruct | 训练从 `66285546d2b821cf421d4f5eb2576359d3770cd3` 开始。模型、官方 Fourier 权重和处理器文件的校验见 [models.lock.json](models.lock.json)。 |
| Fourier | `3e30ffa8dd24fde54f1326cacf217529344f6a16`。处理器按 `compressed_placeholder_count` 展开图槽。模型补丁先调用视觉塔，再以 `compress_visual_output(..., update_grid_thw_inplace=True)` 压缩 merger 后的特征并写回网格。算子将 FP16/BF16 特征转成 FP32 后做正交 DCT-II，保留矩形低频块，逆变换后转回输入 dtype。 [Processor](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/qwen_vl/processor_patch.py) · [Visual helper](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/qwen_vl/helpers.py) · [Model patch](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/qwen_vl/monkey_patch.py) · [DCT](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/dct.py) |
| Transformers | tag `v4.51.3` 解析到 `5f4ecf2d9f867a1255131d2461d75793c0cf1db2`。已比对 gpu39 overlay 与上游的 Git blob：Qwen modeling 为 `eb455444e5cbdaedb013b4bbd3de64de35093bc1`，processing 为 `e07642a1bf9d8242e0de7e517948cc1854727c63`，Trainer 为 `727c2ca7fefffa8c5255bc3999bf145e02a557d3`。 [Qwen vision forward](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L495) · [Position IDs](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L1509) · [LM and loss](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L1778) |
| PyTorch 与分布式 | gpu39 overlay 使用 Python 3.10、`torch==2.5.1+cu118`、`torchvision==0.20.1+cu118`、`transformers==4.51.3`、`tokenizers==0.21.4`、`accelerate==1.10.1` 和 `deepspeed==0.16.4`。Accelerate 转发 Trainer 的当前累积边界，DeepSpeed 在边界执行 optimizer step。CPU offload 由 Python 分组构造 `DeepSpeedCPUAdam`；无 offload 用 `torch.optim.AdamW`。gpu39 CPUAdam JIT 使用 CUDA 11.8 和仓外配套 GCC。 [Accelerate engine wrapper](https://github.com/huggingface/accelerate/blob/v1.10.1/src/accelerate/utils/deepspeed.py) · [DeepSpeed Stage 3](https://github.com/microsoft/DeepSpeed/blob/v0.16.4/deepspeed/runtime/zero/stage3.py) |

## 图像、位置与梯度

[训练模型](fourier_training.py) 为固定版原生 Qwen 模型的本地训练子类。视觉塔始终接收 processor 产生的原始 `image_grid_thw` 和全部图像 patch。原生视觉塔在 merger 后恢复空间顺序。每图按 vision merge size 2 得到空间网格 `H/2 × W/2`，分别保留 `max(floor(side × ratio), 1)`。ratio 2/3 对应每轴保留比，各图最终视觉 token 由两轴相乘，时序维保留。DCT/iDCT 对每张图像独立执行。改写使用拼接和堆叠，既不修改 FFT 中间量也不修改输入网格。

collator 扩展压缩后的图槽，按每行、每轮出现顺序拼接图像。模型将视觉特征通过 `masked_scatter` 注入图槽，并把单独计算的压缩网格传入原生 `get_rope_index`，语言塔因此使用与官方推理补丁相同的 mRoPE。纯文本 rank 在训练时用一个 56×56 形状的零输入通过视觉塔，并以零权重连接到文本 embedding，保持 ZeRO-3 各 rank 的视觉参数 gather 和梯度路径一致。

[collator 和 Trainer](train.py) 使用原生 Qwen chat template、PIL RGB、Transformers slow image processor 与 fast Qwen tokenizer。像素边界默认 200704–1806336。4.51.3 的 `from_pretrained` 先构建原始 `size` 再覆盖 `min_pixels/max_pixels`，`preprocess` 在缺省 `size` 时从这两个属性取真正边界。入口将两处值同步并随 processor 导出。 `--preflight` 对完整 manifest 用相同 `smart_resize`、网格和 tokenization 核对序列长度，超长或异常样本带行 ID 报错。 [固定版图像处理器](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L379)

所有 assistant 轮的文本和 `<|im_end|>` 监督 loss。系统、用户、图槽、assistant 角色头、轮间换行以及 padding 标签为 `-100`。若 tokenizer 将角色后的换行与回答开头空白合成一个 token，保留包含回答字符的整个 token。按 Qwen 的 causal shift 从前一个 hidden state 预测当前目标，只投影需要监督的位置，经 FP32 交叉熵计算。Trainer 汇总整个累积组全部 rank 的 assistant 目标数作为分母。实际模型全参参与训练，reentrant gradient checkpointing 用于视觉及语言层，训练时关闭 KV cache。

Trainer 4.51.3 用全局样本数计算每个 rank 的最后一组累积长度，在非整除清单和断点续跑中可漏掉尾部。每 epoch 用少于一个全局 batch 的无监督虚拟行补齐，保留每条真实样本一次。虚拟行拥有一个有效 EOS 输入，标签全部为 `-100`。整组有真实目标，纯虚拟局部 rank 的 loss 取零。启动记录同时报告真实行数与虚拟行数。 [固定版 Trainer 循环](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/trainer.py#L2500) · [目标计数](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/trainer.py#L5238)

## 分布式探针

[run.sh](run.sh) 启动独立 torchrun 进程组并生成 ZeRO-3 配置。`--probe --max-steps N` 只在锁定样本上做有界更新，每 rank 将 JSON 事件写到 `probe-rank-NN.jsonl`。逐 rank 记录 step 起止、各微批序列长度和样本数、原始和压缩视觉 token、assistant 监督 token、CUDA peak allocated/reserved、三个代表参数的局部梯度范数、全局反缩放和裁剪后的梯度范数、每组 LR、FP16 loss scale 前后值以及 overflow。非有限梯度记录为 `null` 并保留 overflow 状态。三个区块的代表参数分别为 `visual.patch_embed.proj.weight`、`visual.merger.mlp.2.weight` 和 `model.layers.0.self_attn.q_proj.weight`。用 DeepSpeed 的 `safe_get_local_fp32_param` 对本地 master 分片固定位置取最多 512 个值，记录每个区块的更新最大绝对差。0.16.4 的该 API 读取 `fp32_partitioned_groups_flat` 中相应的切片，optimizer offload 时位于 CPU，无 offload 时位于当前 GPU。成功更新须对应非零 LR、无 overflow、有限梯度和真实 FP32 参数变化。局部纯文本 rank 可以有零视觉梯度。探针时长含训练和稳定性观测的设备同步开销，计时边界从当前 step 首个已取微批前到优化 step 结束，用于训练速率估算。 [FP32 master API](https://github.com/microsoft/DeepSpeed/blob/v0.16.4/deepspeed/utils/tensor_fragment.py#L269) · [分片读取](https://github.com/microsoft/DeepSpeed/blob/v0.16.4/deepspeed/runtime/zero/stage3.py#L2352)

## 数值检查与导出

[verify_training.py](verify_training.py) 的 `parity` 子命令用原始 tokenizer/processor 和小型随机初始化 Qwen 对照固定版官方补丁。gpu39 CPU 上三档均通过。FP16/BF16 的算子前向及输入梯度、模型 BF16 完整 logits、mRoPE position IDs/deltas、原图网格保留和压缩图槽均逐元素相同。覆盖有奇数轴、长方形、1×1 夹紧、时间切片、单图、多图、两轮 assistant、纯文本和无监督虚拟行。只投影监督位置的 loss 与原生完整 logits loss 最大绝对差为 `1.91e-6`，ViT、merger 和 LLM 的采样梯度均有限且非零。这些是本地小模型实现检查，真实模型的分布式结果以各探针记录为准。

```bash
base="$HOME/vtc-assets/models-by-rev/Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b8"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python verify_training.py parity --base "$base" --ratio 2/3
```

正式入口每隔 `--save-steps` 保存 Trainer 状态与 DeepSpeed 分片，保留最近 `--save-total-limit` 份。续跑须用完整 checkpoint，并保持初始权重、训练数据、rank 数、批量和科学参数。所有 rank 参加最终 16-bit 聚合。主 rank 对序列化前的每个聚合集张量记录形状、dtype 和连续小端字节的 SHA-256，写出 safetensors 与 processor，再逐张量回读比对。共享的 `lm_head.weight` 可由原生 Qwen 随 `model.embed_tokens.weight` 一起恢复，前提是聚合集里两者数值一致。通过后将 `weight-fingerprints.json` 与临时目录一起原子发布为 `export/`。导出 config 的 architecture 为原生 Qwen 类，另含 `fourier_compression` 的 ratio、norm、位置和代码 commit。推理加载原生类与 processor 后显式应用同一固定版 Fourier 补丁。 [数值验收实现](export_weights.py) · [DeepSpeed 16-bit 聚合](https://github.com/microsoft/DeepSpeed/blob/v0.16.4/deepspeed/runtime/engine.py#L3693)

独立导出命令重做全量 safetensors 指纹比对，核对 processor 像素边界、chat template 与 tokenizer 词表，并检查 ViT、merger 和 LLM 各一个完整参数张量的有限性及对底座的变化。加 `--generate` 令原生 Qwen 严格加载导出，应用官方补丁并令固定图像生成最多两个 token。CPU 小模型验收通过 56 个张量的分片导出、原生加载和官方补丁生成；翻转单个权重字节后验收在对应键失败。完整 3B ZeRO-3 导出和正式权重重载仍待单独验收；两卡小模型的 ZeRO-3 结果见本页末尾。

```bash
python verify_training.py export --base "$base" --export "$out/export" \
  --ratio 2/3 --precision fp16 --require-update --generate --device cpu
```

## 训练入口选择与 gpu39 重放

官方 Qwen 历史入口（2025-08-08 前最后一次修改该文件的提交）也用 HF Trainer。其 set_model 分别控制 vision、MLP 和 LLM，第 95/178 行默认要求 FlashAttention-2，第 143–159 行使用 slow tokenizer、packed 或普通 datamodule。它没有 E008 的 post-merger 网格与占位符契约。E008 选定固定 Transformers 的本地子类以保留 Qwen block 和 SDPA，同时让位置、loss、两种学习率和最大长度核查都能逐项测试。原版 4.51.3 在未提供 position_ids 的常规 forward 中先调用 visual，再调用 get_rope_index；预先算位置会绕过该更新。写回调用者的 grid 还会让下一次 forward 在已压缩尺寸上再次套比例。块级 checkpoint 重算本身是否触发异常取决于持有的张量；本次原版 DCT（含原地写）和独立网格输入在实测视觉反传成功。采用非原地实现以支持多次复用原始输入。[Qwen 官方入口](https://github.com/QwenLM/Qwen2.5-VL/blob/dda092435b49d083cbadd8984ac0abdcfbfca09d/qwen-vl-finetune/qwenvl/train/train_qwen.py#L71-L178)

本轮在 gpu39 保留原环境，只将额外 Python 包安装到 `~/vtc-envs/e008-train/site`。系统 GCC 7.5 低于 PyTorch 对扩展编译的 GCC 9 要求；用户目录内的 conda-forge gxx_linux-64 11.4.0 编译 CPUAdam，1024 个 FP32 元素的一步检查得到 1.0→0.9900000095。解释器退出时旧 CPUAdam 析构器报 TypeError，训练进程另有实测。现场环境、编译、构建与冻结记录在 `~/vtc-runs/E008/prescreen-20261211/{env.sh,compiler.log,cpuadam.log,environment.freeze.txt,overlay.log}`。同机复验可执行：

```bash
source "$HOME/vtc-runs/E008/prescreen-20261211/env.sh"
python -c 'import torch, transformers, accelerate, deepspeed; print(torch.__version__, transformers.__version__, accelerate.__version__, deepspeed.__version__)'
```

SM75 单卡上按原生视觉注意力形状（FP16，16 heads，9216 patch，head dim 80，布尔 mask）和语言注意力形状（1219 positions，16 heads，head dim 128，causal）调用 SDPA。PyTorch profiler 两者均记录 efficient-attention forward/backward，输入梯度均有限。此为独立内核探针；端到端吞吐仅取未开 profiler 的 ZeRO 实测。本机 FP16 autocast 下官方与训练版 DCT 在 96×96、30×46 原始 patch 网格的前向和输入梯度逐元素相等。原始日志见 FEASIBILITY-SMOKE。

### gpu41 overlay 安装配方

复核 `nvidia-smi -L`、`nvidia-smi topo -m`、`df -h /home`、主机可用 RAM 以及八张实际空闲卡。在有新授权的执行机按下列步骤复用 E007 经验证可导入的 PyTorch/torchvision 和已锁定的独立 Fourier 源；不向 E007 的环境内装包。若另建独立环境，选择与该机驱动兼容且支持 Ampere BF16 的 PyTorch，记录 CUDA 变体及完整 freeze。正式训练之前接通本地锁定资产与源图目录。历史 E007 的 nvcc 11.1 不代表 cu124 CPUAdam JIT 成功，采用无 offload 的 AdamW 先实测；若需 offload 单独匹配工具链并复验 CPUAdam。

```bash
set -euo pipefail
base_python="${E007_PYTHON:?gpu41 上已验收且含 torch 的 Python 绝对路径}"
overlay="$HOME/vtc-envs/e008-train/site"
mkdir -p "$overlay"
"$base_python" -m pip install --no-cache-dir --no-deps -t "$overlay" \
  transformers==4.51.3 tokenizers==0.21.4 accelerate==1.10.1
DS_BUILD_OPS=0 "$base_python" -m pip install --no-build-isolation --no-cache-dir --no-deps \
  -t "$overlay" deepspeed==0.16.4
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}" PATH="$(dirname "$base_python"):$PATH"
python -c 'import transformers, deepspeed, accelerate, torch; from transformers import Trainer,Qwen2_5_VLForConditionalGeneration; assert transformers.__version__=="4.51.3"; assert torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, accelerate.__version__, deepspeed.__version__)'
```

根据实际环境补齐 DeepSpeed 的 hjson、ninja、py-cpuinfo 等依赖，并复核固定 Fourier 源文件。gpu41 在一次实际 step 中记录 GPU UUID、BF16 dtype、SDPA、视觉/位置轨迹、三个 master 更新、逐卡峰值、内存、更新耗时和可恢复 checkpoint，按实际测得的 sec/update 重算卡时。gpu39 的时长不能直接按显存、设备数或 GPU 型号比例换算到 gpu41。

`local-measurement`，2026-12-12。另外在 gpu39 的 8、9 号卡用 4,960,160 参数的随机小 Qwen 走真实 ZeRO-3、FP16、两 rank、相同通用 fixture 和短分辨率的断点链。连续 3 步与从第 2 步断点恢复到第 3 步，两份导出的全部 56 个张量指纹逐项相同；官方补丁重新加载后均生成 [198, 198]。相对小模型起点，采样的 ViT / merger / LLM 张量分别有 4559 / 3105 / 144 个元素发生变化。首个恢复尝试揭示 4.51.3 在 torch 2.5.1 用 weights_only=True 读取 NumPy RNG 状态却没有启用其用于 torch 2.6 的 NumPy allowlist；修正为仅在加载 RNG 状态时使用同一受限集合并按 NumPy 主版本选择 core。首个兼容改法在 NumPy 1.x 取错命名空间，这一失败也已留档。D/tinyresume01.log、tinyresume02.log、tinyresume03.log 和 tiny-evidence/ 依次记录错误与复验，临时模型、checkpoint、export 已清理。真实 3B 断点及导出随后在 gpu41 单独验收，见本文末节。

正式入口由 rank 0 在 optimizer-updates.jsonl 保留每个同步边界的 overflow、scale 和未裁剪全局范数。DeepSpeed 跳过更新时 Trainer 已经消费对应样本，故正式作业在该次 overflow 或非有限范数时立即失败。恢复时从最近完整、已经验收的 checkpoint 重放未提交的样本并核对步号。预筛保留动态降档事件供诊断。该正式回调已做 CPU 模拟，通过正常、overflow 与非有限三条分支；真实 3B 的有界验收见本文末节。

## gpu41 迁移环境与完整 3B 闭环实测

`local-measurement`。从 `~/vtc-envs/e008-train/env.sh` 加载只读 overlay。基础 Python 为 3.10.18、torch 为 2.5.1+cu124、torchvision 为 0.20.1+cu124。overlay 为 Transformers 4.51.3、tokenizers 0.21.4、Accelerate 1.10.1、DeepSpeed 0.16.4、nvidia-ml-py 13.620.70 和 PyArrow 25.0.1。复用 E007 的基础 Python 与依赖，DeepSpeed 安装记录中所有编译 op 均为 false。`pip-freeze.txt`、`overlay-pip-list.txt`、`overlay-imports.log` 均在 `~/vtc-runs/E008/gpu41-migration-20261211T174455Z-ac56a43a-3c6b-42e5-a150-b25c5d47134d`。

训练起点 `Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b821cf421d4f5eb2576359d3770cd3` 和官方参照 `whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67@efa34af7f4a8a63503d700e5e8595235960f8a67` 均通过 `check_assets.py`，并保存全文件 SHA-256。安装版 Fourier 的固定 Python 文件和源归档锁定成员均匹配 `3e30ffa8dd24fde54f1326cacf217529344f6a16`，CPU `verify_training.py parity --ratio 2/3` 通过。3090 实际 Qwen 注意力函数探针记录视觉上限图与语言 padding 走 BF16 Efficient，语言 causal 走 BF16 Flash，梯度有限。Profiler 单独运行。

真实清单在 8 卡、微批 4、累积 4、workers 4、纯 GPU AdamW 与 50M 子组上使用固定三步调度。第 2 步完整保存，独立 torchrun 恢复后只记录第 3 步，汇聚导出 824 个张量。CUDA `verify_training.py export --ratio 2/3 --precision bf16 --require-update --generate --device cuda` 通过，生成 token ID 为 `[19576, 151645]`。相对初始权重，被抽查的 ViT、merger、LLM 张量分别有 32,383、1,215,454、41,840 个 BF16 元素变化。证据位于 `~/vtc-runs/E008/gpu41-migration-20261211T174455Z-ac56a43a-3c6b-42e5-a150-b25c5d47134d/8-real-minimal/` 的 `save-step-2/`、`resume-export/` 和 `checkpoint-export-receipt/`。GPU 占位恢复后清理了重建所需的大文件，保留断点元数据、张量指纹与验证日志。占盘见 [DATA.md](DATA.md)。

## 视觉块对角 SDPA 修复与高阶卡复用备注（2026-12-12）

源码审计发现，固定版 `transformers==4.51.3` 的 `Qwen2_5_VLVisionSdpaAttention.forward` 未按 `cu_seqlens` 切分，而是对整个微批拼接后的全部视觉 patch 分配 `[1, L, L]` 稠密布尔掩码并逐窗填充（`mb4` 分桶时 `L=29,044`，单层掩码约 843 MB），将 28 层 64-patch 局部窗口注意力的扫描规模放大至 $O(L^2)$。

- **修复实现**：[fourier_training.py](fourier_training.py) 新增 `_block_diagonal_sdpa` 与 `patch_block_diagonal_vision_sdpa`，在 `FourierQwenForTraining.__init__` 仅对训练实例生效（不修改原生推理类）。实现按 `cu_seqlens` 将等长窗口聚合为无掩码（`attn_mask=None`）批处理 `F.scaled_dot_product_attention`，不依赖外部 `flash-attn` 编译即可在 Ampere/Hopper 上原生走 FlashAttention 内核。
- **已验收范围（`local-measurement`，2026-12-12，gpu41 CPU）**：
  - 单层对照原生 `Qwen2_5_VLVisionSdpaAttention`：单块 `[48]` 前向/梯度最大差 `1.192e-7 / 1.192e-7`；均匀窗口 `[64×4]` 为 `1.863e-7 / 2.086e-7`；混合变长窗口 `[64,32,64,16,48,32]` 为 `2.682e-7 / 4.172e-7`。
  - 完整小模型 `verify_training.py parity` 覆盖全部三档（`3/4`、`2/3`、`1/2`）均返回 `parity: passed`。
- **未验证边界**：该补丁尚未在 `gpu41` GPU 上重测实际步速与显存降幅（`unverified`）。未来迁移至 8×80G NVLink 节点（如 A100/H100）复用本分支时，优先测试 `ZeRO-1`（仅切分 45 GB 优化器，每卡静态约 20.6 GB）、关闭 `gradient_checkpointing` 与大微批（如 `mb=8/16`），并先复跑 5 步短跑核验吞吐与显存。
