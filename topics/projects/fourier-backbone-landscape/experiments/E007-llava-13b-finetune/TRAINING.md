# gpu41 训练环境与保存路径

静态核查日期 2026-12-10。LLaVA 源码为 gpu41 的 `~/vtc-assets/baseline-sources/gpu41-official/LLaVA`，HEAD 为 `c121f0432da27facab705978f83c4ada465e46fd`。下列安装与运行命令均为 Tier 3、`unverified`。

## 环境选择

推荐独立的训练 venv，复用 gpu41 上已核过 API 的 Python 3.10、torch 2.5.1+cu124、transformers 4.40.2、peft 0.10.0、accelerate 0.30.1 组合，新增 DeepSpeed 0.15.4。现有评测环境缺 DeepSpeed。用 CPU 隐藏 GPU 导入 LLaVA 训练模块、构造 HfArgumentParser 已通过。4.40.2 的 Trainer 接受上游传入的 tokenizer、args 和 data module；子类用的 sampler、optimizer、checkpoint 签名仍匹配。4.40.2 的生成路径会传 cache_position，E002 已有生成兼容补丁；训练 forward 不传该参数。 [Trainer v4.40.2](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/trainer.py) · [本地 E002 适配](../E002-llava-fourier-budget-sweep/llava_compat.py)

官方 144 的序列化 config 写 4.37.2。上游 pyproject 同时钉 torch 2.1.2、transformers 4.37.2、tokenizers 0.15.1、accelerate 0.21.0，训练 extra 为 DeepSpeed 0.12.6。还原整套旧栈可减少版本偏差，但要重配 torch/CUDA 和分布式依赖；0.12.6 的 elasticity.elastic_agent 导入 torch.distributed.elastic.agent.server.api 中的 log 和 _get_socket_with_port，torch 2.5.1 缺这两个旧符号。目前没有发现需要为训练回退的 API 冲突。若新栈实跑失败，先保留 traceback，再决定是否另建历史环境。 [LLaVA 依赖](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/pyproject.toml)

以下在 gpu41 新目录建环境。训练时 run.sh 通过 PYTHONPATH 加载上述 LLaVA checkout。Fourier 从已核对的本地归档安装。运行前保存 pip freeze、实际导入路径及 LLaVA 工作树 diff。

> **2026-12-10 实况（`local-measurement`）**：`~/vtc-envs/e007-train` 已在 gpu41 创建完成（实占 `5.2 GiB`，完整清单见 `~/vtc-envs/e007-train/pip-freeze.txt`），实测 CPU 离线导入通过：`torch==2.5.1+cu124`、`torchvision==0.20.1+cu124`、`transformers==4.40.2`、`accelerate==0.30.1`、`peft==0.10.0`、`deepspeed==0.15.4`、`einops==0.8.2`、`Fourier-Compressor@3e30ffa8`、`llava.train.train` 与 `llava_compat`；分布式 GPU 训练仍待短跑验收。

```bash
set -eu
basepy=$HOME/vtc-envs/tools/python/cpython-3.10.18-linux-x86_64-gnu/bin/python3.10
"$basepy" -m venv "$HOME/vtc-envs/e007-train"
source "$HOME/vtc-envs/e007-train/bin/activate"
python -m pip install wheel setuptools
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1
python -m pip install transformers==4.40.2 accelerate==0.30.1 peft==0.10.0 tokenizers==0.19.1 \
  numpy==1.26.4 sentencepiece==0.2.0 protobuf pillow einops 'pydantic>=2,<3'
python -m pip install --no-deps "$HOME/vtc-runs/fourier-llava/bootstrap-20261203T220955-TGO8hR/sources/Fourier-Compressor-3e30ffa8dd24fde54f1326cacf217529344f6a16.tar.gz"
CUDA_HOME=/usr/local/cuda-11.1 DS_BUILD_OPS=0 python -m pip install --no-build-isolation deepspeed==0.15.4
python -m pip check
python -c 'import deepspeed, torch; print(deepspeed.__version__, torch.__version__, torch.version.cuda)'
```

## 前向、反向与优化器

- **注意力。** 上游 train_mem.py 写死 flash_attention_2。入口直接调同一个 train 函数并传 sdpa。LlavaLlamaForCausalLM 继承 LlamaForCausalLM，4.40.2 的 LlamaSdpaAttention 调 torch.nn.functional.scaled_dot_product_attention。该组合无需安装 flash-attn；PyTorch 根据实际张量、掩码和硬件选择 kernel。 [上游 train_mem.py](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/train/train_mem.py) · [LlamaSdpaAttention](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/llama/modeling_llama.py)
- **梯度和 dtype。** Trainer._prepare_input 在 DeepSpeed 下把浮点图像转成配置 dtype；CLIPVisionTower.forward 有 no_grad、取第 −2 层并去 CLS，再转回 images.dtype。Fourier 的 encode_images 调 compress_square：BF16 输入，FP32 FFT/DCT → 截取低频块 → iDCT，转回 BF16，才调用 projector。该算子没有可训参数。冻结塔意味着反向从可训练 projector 开始。Stage 2 checkpoint 重算语言层，train.py 在注入 LoRA 前启用输入梯度；图像特征拼入 inputs_embeds，语言损失仍可更新 LoRA 与 projector。ZeRO-3 管参数分片，实际反向与 gather 由短跑确认。 [Fourier 补丁](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/llava/monkey_patch.py) · [compress](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/compress.py) · [CLIPVisionTower](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/multimodal_encoder/clip_encoder.py)
- **AdamW。** 官方 zero3.json 的 bf16 和 batch 等均由 HF 填入，无 optimizer、offload 或量化项。HF deepspeed_optim_sched 调 LLaVATrainer.create_optimizer，按 requires_grad 和 projector 名称建组，adamw_torch 选 torch.optim.AdamW；Stage 2 两个 LR 随同一 cosine 比例变化。gpu41 的 nvcc 不在 PATH，实存 /usr/local/cuda-11.1/bin/nvcc 11.1.74。DS 安装脚本在识别 CUDA 时可探测这个工具链；取 PyPI 的 0.15.4 sdist（SHA-256 60e7c044b7fc386cdad1206212d22b6963ea551f656ed51f7cb34b299459bf2c）。DS_BUILD_OPS=0 关闭安装时预编译，运行时仍可能按所选功能 JIT。这里的优化器、无 offload 的 Stage 3 和原生 SDPA 均无需 FusedAdam/CPUAdam/flash-attn。如实际调用必须编译的 CUDA op，需查触发栈并匹配 cu124 工具链。 [DS 0.15.4 setup.py](https://github.com/microsoft/DeepSpeed/blob/v0.15.4/setup.py) · [ZeRO 优化器支持](https://github.com/microsoft/DeepSpeed/blob/v0.15.4/deepspeed/runtime/zero/utils.py) · [HF DeepSpeed 集成](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/integrations/deepspeed.py)

## 分阶段保存与合并

Stage 1 新建 mlp2x_gelu，train.py 先冻结全模、再只启用 projector。最终 safe_save_model_for_hf_trainer 按 mm_projector 名称在所有 rank gather、rank 0 写 mm_projector.bin（两层的 weight/bias）。官方适配器阶段的中途保存只有 projector；当前入口只保留 Stage 1 最终产物，Stage 1 中断须重跑。Stage 2 从 Vicuna 新建模型、先给语言侧注入 LoRA，再 initialize_vision_modules 建立可训 projector 并严格载入同预算 Stage 1 的四个参数。 [train.py](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/train/train.py) · [initialize_vision_modules](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py)

Stage 2 正式设置 save_strategy=epoch、save_total_limit=2。该阶段未设 tune_mm_mlp_adapter，LLaVATrainer 的 _save_checkpoint 委托 HF Trainer；后者保存 trainer_state、RNG 及 DeepSpeed engine 的各 rank 训练状态。对 PEFT，4.40.2 检测到 DeepSpeed 支持 exclude_frozen_parameters 时会排除冻结参数。以完整 epoch 1 checkpoint 续跑时，保持同一底座、Stage 1 文件、卡数、`MICRO_BS`、数据、两轮设置及输出目录，只重发该档的 `MICRO_BS="$s2_micro_bs" bash run.sh stage2 "$budget"`，保留原 Stage 1 文件；上游自动 resume_from_checkpoint=True。若最近一次写盘中断，先隔离不完整目录，指向最后一套完整分片。 [LLaVATrainer](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/train/llava_trainer.py) · [Trainer 保存与重载](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/trainer.py)

最终 get_peft_state_maybe_zero_3(bias="none") 收集 LoRA A/B，get_peft_state_non_lora_maybe_zero_3 仅收 requires_grad 的其他参数；各 rank 以相同顺序进入 GatheredParameters，由 rank 0 写 adapter 和 non_lora_trainables.bin。merge.py 只重定向本地 CLIP，调用官方 scripts/merge_lora_weights.py。其 CPU loader 通过目录名同时含 llava 和 lora 识别 adapter，加载 adapter 的 LlavaConfig、Vicuna 基座，去掉非 LoRA 权重键前缀并 load_state_dict(strict=False)，再 PeftModel.from_pretrained、merge_and_unload、save_pretrained。交付为 FP16 safetensors 和 tokenizer，训练为 BF16；模型配置保留外置 CLIP 的 Hub ID。strict=False 使 projector 的逐键数值验收尤其重要。 [官方合并脚本](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/merge_lora_weights.py) · [LLaVA builder](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/builder.py)

合并后在 CPU 对照四个 projector 参数（`unverified`，示例为正式四卡 256 档；切换时替换目录）。官方 loader 在 CPU 以 FP16 加载，故以相同的 dtype 转换做精确比较：

```bash
out="$HOME/vtc-runs/E007/Fourier-LLaVA-13B-256"
python - "$out/llava-13b-4gpu-bs${s2_micro_bs:-4}-lora" "$out/Fourier-LLaVA-v1.5-13B-256" <<'PY'
import json, sys
from pathlib import Path
import torch
from safetensors import safe_open

adapter, merged = map(Path, sys.argv[1:])
assert json.loads((merged/"config.json").read_text())["model_type"] == "llava_llama"
weights = torch.load(adapter/"non_lora_trainables.bin", map_location="cpu", weights_only=True)
index = json.loads((merged/"model.safetensors.index.json").read_text())["weight_map"]
expected = {f"model.mm_projector.{i}.{term}" for i in (0, 2) for term in ("weight", "bias")}
assert {k for k in index if "mm_projector." in k} == expected
assert not any("lora_" in k for k in index)
assert all((merged/shard).is_file() for shard in set(index.values()))
source = {k[k.index("model.mm_projector."):]: v for k, v in weights.items()}
assert set(source) == expected
for key in sorted(expected):
    with safe_open(merged/index[key], framework="pt", device="cpu") as f:
        torch.testing.assert_close(f.get_tensor(key), source[key].half(), rtol=0, atol=0)
print("Projector verified", merged)
PY
```
