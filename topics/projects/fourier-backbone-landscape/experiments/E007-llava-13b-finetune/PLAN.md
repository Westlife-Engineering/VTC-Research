# E007 · 从 Vicuna-13B 训练 Fourier-LLaVA-256 和 Fourier-LLaVA-64

**交付物**是两套独立的完整模型。每档都从固定的 Vicuna-13B-v1.5 与 CLIP-ViT-L/14-336 开始，经同预算的特征对齐、指令微调、CPU 合并导出。256 对应 reserve=16，64 对应 reserve=8。公开的 13B-144 和 Vanilla 13B-576 用于交付后的横向评测。

## 配方

| | Stage 1 · 特征对齐 | Stage 2 · 视觉指令微调 |
|---|---|---|
| 输入 | 原版 LLaVA-Pretrain 558K，全量 × 1 epoch，plain，默认 square 图像处理 | 原版 llava_v1_5_mix665k，全量 × 2 epochs，v1，image_aspect_ratio=pad，group_by_modality_length=True |
| 起点 | Vicuna、外置 CLIP、新建 mlp2x_gelu | 同一 Vicuna、CLIP、本预算 Stage 1 的 mm_projector.bin |
| 更新 | 仅 projector，LR 1e-3 | projector LR 2e-5；语言侧 7 类线性层 LoRA r=128、α=256、LR 2e-4（上游默认 dropout=0.05、bias=none）；冻结视觉塔 |
| 每档输出 | mm_projector.bin | epoch 1 续训断点、最终 adapter + non_lora_trainables.bin、合并权重 |

两阶段固定全局 batch 256，BF16、TF32、DeepSpeed ZeRO-3、gradient checkpointing，AdamW、cosine、warmup ratio 0.03、weight decay 0、模型上限 2048。固定 seed=42（含 projector 与 LoRA 初始化），沿用官方 lazy dataset、监督掩码和截断逻辑。CLIP 的 336×336 输入产生 24×24 patch；两个阶段均在 CLIP 和 projector 之间执行官方 apply_to_llava(reserve, norm="ortho")，预算统计位置为每张图送入 projector 的 token 数。训练与部署均需指定 reserve。 [论文和 13B 权重实证](SOURCES.md) · [模型/代码版本锁](assets.lock.json) · [全量数据、目录和逐图校验](DATA.md) · [环境与保存审计](TRAINING.md)

## gpu41 配置与容量

| 阶段 | 可见 GPU（物理编号） | 每卡 `MICRO_BS`（短跑测上限，默认兜底 1） | 梯度累积 `256/(cards×MICRO_BS)` | 全局 batch |
|---|---|---:|---:|---:|
| 1 | 0–3 或 4–7 | 建议从 8 或 16 起试（兜底 1） | 8 或 4（兜底 64） | 256 |
| 2 · 四卡 | 0–3 或 4–7 | 建议从 4 起试（兜底 1） | 16（兜底 64） | 256 |
| 2 · 八卡 | 0–7 | 建议从 4 起试（兜底 1） | 8（兜底 32） | 256 |

增大 `MICRO_BS` 会减少每个 optimizer update 的梯度累积次数，但 ZeRO-3 按模块收集参数，实际吞吐还受参数复用、通信重叠与 batch padding 影响。脚本强制校验 `256 % (cards × MICRO_BS) == 0`，并按 `bs<MICRO_BS>` 隔离短跑和 adapter 目录（避免切换候选时误触发上游 `checkpoint-*` 自动续训）；最终配置以短跑稳定段的秒/更新和显存峰值选定。同一候选的中断续跑需保持相同卡数与 `MICRO_BS`。

`local-measurement` · 2026-12-10 在 gpu41 读 nvidia-smi topo -m 和 --query-gpu：八张 RTX 3090 各 24 GiB，同组为 NODE，跨 NUMA 为 SYS，无 NVLink，检查时两组都有显存占用。开跑前以实时空闲组为准。使用上游 zero3.json，无 CPU/NVMe offload。按 hidden_size=5120，HF 展开 reduce bucket 为 26,214,400 元素、prefetch 为 23,592,960，参数持久化阈值为 51,200。先保留 overlap_comm、bucket 和 NCCL 自动选路；只有实测显示通信分配 OOM 或 P2P 错误，才按日志缩小 bucket/调整传输，并记录实际配置。 [ZeRO-3 配置](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/zero3.json) · [HF 参数展开](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/integrations/deepspeed.py)

`estimate` · Vicuna 主干 BF16 约 24.24 GiB，均匀参数分片约 6.06 GiB/四卡 rank、3.03 GiB/八卡 rank。projector 有 31,467,520 参数；LoRA 有 40 × 128 × [4 × (5120+5120) + 3 × (5120+13824)] = 500,695,040 参数。Stage 2 可训部分按 BF16 权重/梯度、FP32 主副本及两份 Adam 矩量合计约 7.93 GiB，再分片约 1.98/0.99 GiB；Stage 1 对应约 0.47 GiB 合计。CLIP 另按完整 BF16 约 0.57 GiB 留量。microbatch=1、长 2048 时 40 个 BF16 层边界残差约 0.78 GiB，尚有临时 gather、反向重算、logits、通信、CUDA 工作区及碎片。两种拓扑都有短跑的容量依据；这些分项不能当作峰值或速度预测。

磁盘按 [DATA.md](DATA.md) 顺序解包预留 145 GiB。Vicuna 新增约 24.24 GiB，两个正式 FP16 导出按官方 144 索引估算共约 50 GiB。另计训练环境、smoke 合并文件（每份约 25 GiB）、LoRA、epoch 断点及写入下一断点时的重叠；每个 Stage 2 断点仅 FP32 master + moments 就约 5.95 GiB，实际以 du 为准。建议本次**新增占用硬上限 400 GiB**（estimate，逐档运行、轮换可再生 smoke 产物），授权前核对 df、配额和已有产物。高水位包含并存中的临时文件；达上限前停写。

## 一次短跑核实训练与吞吐

以下均为 **Tier 3 / unverified**。先按 TRAINING.md 与 SOURCES.md 准备训练环境和 Vicuna，按 DATA.md 校验数据（Stage 1 仅依赖 558K 验收通过即可启动，Stage 2 的 665K 可与 Stage 1 训练并行下载与校验）。在 E007 目录激活训练环境，以 256 为首档示例。脚本将短跑与正式输出隔离。示例采用 20 个 **optimizer updates**，保留完整 batch 与原数据加载器；短跑的 cosine 总步数独立设置。

```bash
set -euo pipefail
source "$HOME/vtc-envs/e007-train/bin/activate"
export OUTPUT_ROOT="$HOME/vtc-runs/E007" CUDA_VISIBLE_DEVICES=0,1,2,3
mkdir -p "$OUTPUT_ROOT/logs"
export SMOKE_STEPS=20
# 分别显式指定各阶段候选 MICRO_BS（切勿全局 export，以免 Stage 2 误继承 Stage 1 的值）
s1_micro_bs=16   # 可另测 8 / 1；不同 bs 自动写入各自 stage1-bs<N> 目录
s2_micro_bs=4    # 可另测 1；不同 bs 自动写入各自 llava-13b-<cards>gpu-bs<N>-lora 目录
MICRO_BS="$s1_micro_bs" bash run.sh stage1 256 2>&1 | tee "$OUTPUT_ROOT/logs/smoke-s1-256-bs${s1_micro_bs}.log"
s1_proj="$OUTPUT_ROOT/smoke-${SMOKE_STEPS}/Fourier-LLaVA-13B-256/stage1-bs${s1_micro_bs}/mm_projector.bin"
PROJECTOR_PATH="$s1_proj" MICRO_BS="$s2_micro_bs" STOP_AFTER=10 bash run.sh stage2 256 2>&1 | tee "$OUTPUT_ROOT/logs/smoke-s2-256-4gpu-bs${s2_micro_bs}-a.log"
PROJECTOR_PATH="$s1_proj" MICRO_BS="$s2_micro_bs" bash run.sh stage2 256 2>&1 | tee "$OUTPUT_ROOT/logs/smoke-s2-256-4gpu-bs${s2_micro_bs}-b.log"
MICRO_BS="$s2_micro_bs" bash run.sh merge 256
# 八卡可用且获授权时，显式指向同一份选定 Stage 1 projector 做对照
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PROJECTOR_PATH="$s1_proj" MICRO_BS="$s2_micro_bs" bash run.sh stage2 256 2>&1 | tee "$OUTPUT_ROOT/logs/smoke-s2-256-8gpu-bs${s2_micro_bs}.log"
unset SMOKE_STEPS
```

- 首个图像 batch 核对 projector 输入为 BF16、形状 [B,256,1024] 或 [B,64,1024]；第二档使用同一短跑入口确认 64，拓扑比较只需在选卡时做一次。检查两阶段 loss 有限且有学习趋势、梯度范数有限；允许 batch 间波动。检查 Stage 1 四个输出张量、Stage 2 的 280 对 A/B（B 应出现非零更新）与四个 projector 张量（对比 Stage 1 应有更新）。长序列显存风险随实际样本记录，短跑未覆盖的长度不能算作已验。
- 每个 rank 的 seconds 为相邻 optimizer update 完成的同步墙钟间隔，覆盖取数、梯度累积和更新，取同一步最慢 rank；记录所有 rank 的 peak_allocated、peak_reserved 和 nvidia-smi。Stage 2 第二次调用应从 checkpoint-10 恢复至 step 11，保留 optimizer、scheduler、trainer state 和各 rank RNG/ZeRO 文件。之后调用与正式产物相同的 CPU merge 及下面的离线重载校验。
- **墙钟（estimate）**：若并行准备 Stage 2 数据，后台解包和多线程逐图解码会与 Stage 1 争抢 CPU 和磁盘，测速日志须注明当时是否同时在解包或验图。从各阶段实际 Trainer 日志取正式总更新数。量级约为 558K/256 ≈ 2,180 和 2×665K/256 ≈ 5,195，实际取决于原 JSON 行数、sampler 和 Trainer 对尾 batch 的处理。每次启动排除前几步及紧跟保存的间隔，按稳定步的 elapsed 总和除以更新数得 t1、t2，检查短跑内图文/纯文本构成；另记保存、重启、模型合并实耗。单档墙钟 ≈ S1×t1 + S2×t2 + 加载/保存/合并；给出步间范围和测量样本量。卡时分别乘各阶段卡数。在同档上用实测的 t2、峰值及卡时选择 4 或 8 卡。两档的 t2 分别估计。

## 正式训练与验收

去掉 SMOKE_STEPS 和 STOP_AFTER，在新正式目录运行。下例取同 NUMA 四卡，若短跑选择八卡，只为 Stage 2 与其 merge 选择同一八卡列表（merge 本身在 CPU）。按档保存输出和日志。

```bash
set -euo pipefail
source "$HOME/vtc-envs/e007-train/bin/activate"
unset SMOKE_STEPS STOP_AFTER PROJECTOR_PATH
export OUTPUT_ROOT="$HOME/vtc-runs/E007"
mkdir -p "$OUTPUT_ROOT/logs"
s1_micro_bs=16       # 替换为 Stage 1 短跑选定值
stage2_cards=0,1,2,3 # 若短跑选八卡，改为 0,1,2,3,4,5,6,7
s2_micro_bs=4        # 替换为 Stage 2 短跑选定值（续跑必须保持一致）
for budget in 256 64; do
  CUDA_VISIBLE_DEVICES=0,1,2,3 MICRO_BS="$s1_micro_bs" bash run.sh stage1 "$budget" 2>&1 | tee "$OUTPUT_ROOT/logs/full-$budget-s1-bs${s1_micro_bs}.log"
  CUDA_VISIBLE_DEVICES=$stage2_cards MICRO_BS="$s2_micro_bs" bash run.sh stage2 "$budget" 2>&1 | tee -a "$OUTPUT_ROOT/logs/full-$budget-s2-bs${s2_micro_bs}.log"
  CUDA_VISIBLE_DEVICES=$stage2_cards MICRO_BS="$s2_micro_bs" bash run.sh merge "$budget" 2>&1 | tee "$OUTPUT_ROOT/logs/full-$budget-merge.log"
done
```

每档交付 `$OUTPUT_ROOT/Fourier-LLaVA-13B-<预算>/Fourier-LLaVA-v1.5-13B-<预算>/`。保留同目录树下的 Stage 1 projector、最终 adapter、epoch 1 checkpoint。记录版本、父产物 SHA-256、实际命令、可见 GPU UUID、Trainer 进度、pip freeze、源码 diff、原始日志及合并分片 SHA-256。训练过程的断点/续跑细节见 [TRAINING.md](TRAINING.md)。

验收同一张图、同一提示和精度，在两个新进程分别从 adapter + Vicuna 和 merged 目录（model_base=None）加载，均启用 E002 的 apply_llava_compat（含 4.40.2 generate 的 cache_position 适配）和对应 Fourier 补丁。官方 adapter loader 会在内存中执行 merge_and_unload，这一对照检验写盘与重载的一致性。用完全相同的 tokenizer IDs、像素及贪心解码比较首步 logits（记录 max_abs_diff 与 top-1）和生成 IDs。检查 merged config 是 llava_llama / LlavaLlamaForCausalLM、含可移植的 CLIP Hub ID；索引能解析全部分片、无 LoRA 键；四个 projector 键的值逐个等于 non_lora_trainables.bin 中对应参数转 FP16 的值。若 strict=False 吞掉键、预测不一致或预算不符，记录差异并修复导出再交付。

## 交付后同协议评测

单独使用 E002 已验证的原生 FP16 lmms-eval simple llava 路径。复用 [加载及逐图 token 核验](../E002-llava-fourier-budget-sweep/llava_entry.py)、[本地任务绑定](../E002-llava-fourier-budget-sweep/offline_tasks.py)、[评测集版本](../E002-llava-fourier-budget-sweep/datasets.lock.json) 和 [任务/生成协议](../E002-llava-fourier-budget-sweep/pipeline.py)。E002 的 checkpoint(arm) 当前硬编码 7B；后测接入时把权重选择映射到下表四个 13B 目录，沿用官方 scorer，独立进程分别启用无补丁或 reserve=16/12/8。13B FP16 超过一张 3090 的容量，使用单进程两卡模型分片。E002 placement.py 的 turing-pair 硬编码 sm_75 和 32 层；后测须将设备映射与核验适配为 sm_86、40 层（各 20 层，CLIP、projector、embedding、head 在输入卡），逐层核对 KV 与设备。各行固定相同样本 ID、对话模板、预处理、精度、生成参数及 scorer 版本，保留逐题结果。

| 权重 | 每图 token | GQA testdev EM | ScienceQA-IMG accuracy | OCRBench accuracy | DocVQA val ANLS |
|---|---:|---:|---:|---:|---:|
| Vanilla 13B | 576 | — | — | — | — |
| E007 13B-256 | 256 | — | — | — | — |
| 官方 Fourier-13B-144 | 144 | — | — | — | — |
| E007 13B-64 | 64 | — | — | — | — |

## 当前状态与 Tier 3 授权

2026-12-10：论文 `partial`（已读章节见 SOURCES.md），官方训练/合并及 Fourier 路径 `core-path-verified`（源码静态），资源 `ready`，执行 `not-run`，latest run `n/a`。Vicuna-13B（9 文件 SHA/blob 校验通过，见 SOURCES.md）、全量 558K + 665K 数据（全图 PIL 解码 0 缺失/0 损坏，见 DATA.md）以及独立训练环境 `~/vtc-envs/e007-train`（CPU 导入通过，见 TRAINING.md）均已在 gpu41 就绪；256 档 4×3090 短跑与 Stage 1 微调已进入 Tier 3 执行，尚未验收。静态审查已将旧起点订正为 Vicuna，将单阶段子集替换为两套完整训练，并明确 E002 的 7B 权重映射与 32 层设备映射均需适配。源码显示 Stage 1 的 projector 保存和 Stage 2 的完整续训断点走不同分支，已分别处理。独立复核已确认（verified）三组全局 batch、LoRA 参数量、资产目录与上述源码分支。分布式运行、恢复、吞吐与最终导出的数值一致性待短跑（pending-check）。

进入 Tier 3 前，请确定：

1. gpu41 允许占用的同 NUMA 四卡组、是否允许八卡短测及可用时段。
2. 新增磁盘上限、单次短跑与正式训练的墙钟/卡时上限；建议磁盘 400 GiB，正式墙钟待测速再定。
3. 先建独立环境还是先下载 Vicuna 和全量数据；是否授权以上两项及 20 步短跑（含恢复和合并）。
4. 首档 256 或 64，测速后确认 Stage 2 卡数、两档正式训练顺序和执行范围。后置评测在权重交付后单独安排。
