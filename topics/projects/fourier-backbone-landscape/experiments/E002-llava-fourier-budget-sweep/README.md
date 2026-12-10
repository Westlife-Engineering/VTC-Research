---
experiment_id: "E002"
topic_id: "fourier-backbone-landscape"
title: "Fourier–LLaVA 多预算复现"
stage: "五臂质量与测速已验收，单卡 RTX 3090 延迟已复核"
finding: "五臂完成同协议评测，Vanilla 的 ScienceQA-IMG 得分仍偏离论文。"
next_step: "追查协议差异时参见 E005。"
---

# E002 · Fourier–LLaVA 多预算复现

以五个视觉 token 预算比较 LLaVA-1.5-7B 的质量、原生推理和分段效率。RefCOCO 后续校准的实验口径见报告。

[计划](PLAN.md) · [结果与验收](REPORT.md) · [权重锁](weights.lock.json) · [数据锁](datasets.lock.json)



## Fourier-LLaVA-v1.5-7B 跨机器配置说明

下方保留 2026-12-04 的跨机配置记录。gpu39 后续实验见上方的结果与验收入口。4090、3090 上的 LLaVA 实机状态按各自的验收记录核对。已完成的 Qwen 实验见[同级目录](../E001-qwen-fourier-reproduction/README.md)。

### gpu39 · RTX 2080 Ti 双卡 FP16

2026-12-04，Tier 2 静态适配。Stage 1–4 仍使用同一套代码、五份权重、336×336 输入、四库原生任务、校准门槛及 20+100 测速协议。gpu41 的 3090 和 AutoDL 的 4090 继续使用默认的 `single`。Qwen 历史实验单独保存在同级目录。

- **显存与精度。** 按权重锁统计，Vanilla 的两个模型分片合计 12.59 GiB，另加载 CLIP；每个 Fourier 的三个分片合计 13.16 GiB。压缩减少的是进入语言模型的视觉 token 和对应 KV。gpu39 每个任务使用两张独占的 11 GiB 卡、一个进程；逻辑卡 0 放视觉塔、投影、词嵌入、前 16 个解码层、最终 norm 和输出头，逻辑卡 1 放后 16 层。两卡保留 FP16 权重与 KV。官方压缩函数内部沿用 FP32 变换。固定原生适配器在单进程 `auto` 分支保留模型放置；本地桥接给 LLM 和单独加载的 CLIP 分别指定映射，再核验实际参数和逐层 KV。[权重锁](weights.lock.json) · [双卡加载](placement.py) · [固定版原生适配器](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/models/simple/llava.py) · [LLaVA builder](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/builder.py#L136-L149) · [Fourier 算子](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/compress.py)
- **环境选择。** 两机独立安装 Python 3.10、PyTorch 2.5.1、torchvision 0.20.1 及同一套上层依赖。先读本机 `nvidia-smi` 驱动版本。可选择 `cu124` 或 `cu118`；gpu39 首轮使用下方 cu118 命令。Linux minor compatibility 下限分别为 525.60.13 与 450.80.02，具体内核还须实机验证。检查已安装 wheel 的 `sm_75` 和 FP16 SDPA 运算；单页探针记录该输入实际调用的 SDPA 算子。gpu39 机况与底层冒烟见下方记录；模型装载峰值和任务得分待测。[PyTorch 官方 wheel](https://pytorch.org/get-started/previous-versions/#v251) · [NVIDIA 驱动兼容表](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-toolkit-release-notes/index.html#cuda-driver)
- **质量与测速。** 质量队列从授权空卡中动态成对领取任务。四张空卡可并行两个完整任务；只空一张时等待。测速始终绑定同一有序 UUID 对及驱动，跨卡传输计入 prefill、TTFT 和端到端时间；CUDA Events 取卡 0 上的边界（第二段解码层的结果必须传回卡 0 才能产生 logits），墙钟前后同步两卡，显存按卡记录。加速比以同一对 2080 Ti 上的 Vanilla 为分母，表内保留实际设备和放置方式。默认输出为仓外 `five-arm-turing-pair-v2/`。

下列为 gpu39 **待实机验证**的入口，从本目录执行。权重及四库离线输入须先按计划准备并校验。卡号和资源上限取自该轮授权。

```bash
export FOURIER_PLACEMENT=turing-pair
export FOURIER_ENV="$HOME/vtc-envs/fourier-llava"
CUDA_VISIBLE_DEVICES="$SMOKE_PAIR" FOURIER_ENV_CHECK=gpu FOURIER_TORCH_BUILD=cu118 bash prepare_env.sh
py="$FOURIER_ENV/env/bin/python"
"$py" prepare_weights.py
"$py" offline_tasks.py --fetch
"$py" pipeline.py plan --quick
"$py" pipeline.py run --quick --gpus "$ALLOCATED_GPU_IDS" --wall-hours "$WALL_HOURS" --min-free-gib "$MIN_FREE_GIB"
"$py" pipeline.py run --through 1 --gpus "$ALLOCATED_GPU_IDS" \
  --wall-hours "$WALL_HOURS" --min-free-gib "$MIN_FREE_GIB"
```

#### 审查后的部署与验收口径

2026-12-04 在 gpu39 的卡 0/1 用系统 CUDA 11.8 及 cuBLAS 做了无安装冒烟：两卡各自的 16×16 FP16 矩阵乘法、CUDA 逻辑 UUID 顺序及跨卡复制逐字节核对通过，退出后无计算进程。Ubuntu 18.04、glibc 2.27、系统 Python 3.6.9、驱动 525.105.17。首次部署优先用已测系统 runtime 同系列的 cu118；Python 3.6 通过校验 wheel 中的独立 uv 二进制引导 3.10。PyTorch/SDPA 与 7B 模型仍须单独验收。

首次部署前记录系统 Python、glibc、主机 RAM、驱动、拓扑及各挂载点余量。SMOKE_PAIR 仅填获准的两张卡；无卡静态安装显式设 FOURIER_ENV_CHECK=static。已选 wheel 构建保存在独立环境。权重与分片可用既有 Hub 缓存，四库五组数据取自 gpu41 原始运行清单，逐分片校验 SHA-256；离线重建使用 offline_tasks.py --prepare 加固定源码包路径。专用 Arrow 缓存位于 $VTC_ASSETS_HOME/cache/fourier-llava-arrow-v2，每次运行前核对原生任务实际打开的 revision，包含 GQA 的动态图片集。

两卡 FP16 权重常驻静态估算约 7.1 / 6.0 GiB。默认每卡空闲至少 9000 MiB（可通过 --min-card-free-mib 调整）；显存、主机 RAM 与并发余量以首轮冒烟实测为准。保留 16/16 分层，待峰值有证据再评估重分层。正常 SDPA math 回落允许，保存实际算子及输入形状。新运行根带 -v2；短跑另加 -quick，Vanilla/F144 延迟为 1 次预热加 3 次记录。旧根通过 status --output 只读查看，继续旧实验使用原提交。正式模式为 20+100。

### 各机器共用什么

- 使用同一组模型及 revision、CLIP-L/14-336 视觉塔、`vicuna_v1` 对话模板、图像处理（`image_aspect_ratio="pad"`）、数据 split、提示、评分器、生成参数与可比的精度/注意力后端。目标是原版 576 与 Fourier 256、144、64、36；加载对应权重前分别打 `reserve=16、12、8、6` 的官方补丁，五臂各自独立进程运行。具体版本记录见[静态资产清单](../../designs/reproduction-playbook.md)。
- 保留 `haotian-liu/LLaVA@c121f0432da27facab705978f83c4ada465e46fd` 干净检出，通过仓内可审计模块 [llava_compat.py](llava_compat.py) 统一处理两项兼容：① 为 `LlavaLlamaForCausalLM.forward` 接收并透传 `transformers==4.40.2` 必需的 `cache_position`；② 在视觉塔构造前把 `openai/clip-vit-large-patch14-336` 重定向至经锁文件校验的本地绝对路径，彻底取消对当前工作目录（CWD）或 Hub `refs/main` 的依赖。
- 共用评测代码和测速边界，按机器分别记录结果。Qwen 的历史 freeze 含 Python 3.12 本地构建路径；LLaVA 使用独立 Python 3.10 环境。

### 仓外长期目录结构（跨课题复用）

权重与评测集在多个 VTC 课题间共用，与按实验隔离的虚拟环境、运行日志分离，全部放在仓外用户目录下（`gpu41` 默认位于 `/home/zengzx`）：

| 环境变量 | `gpu41` 默认值 | 存放内容 |
|---|---|---|
| `VTC_ASSETS_HOME` | `$HOME/vtc-assets` | 跨课题共享模型别名（`models/`、`models-by-rev/`）、离线数据集（`datasets/`）及 Hub/datasets 缓存（`cache/`） |
| `HF_HUB_CACHE` | `$VTC_ASSETS_HOME/cache/hf-hub` | Hugging Face 模型快照实体（软链底层文件，只占一份空间） |
| `HF_DATASETS_CACHE` | `$VTC_ASSETS_HOME/cache/hf-datasets` | `datasets` 缓存与 Arrow 文件 |
| `VTC_TOOLS_HOME` | `$HOME/vtc-envs/tools` | 共用 `uv==0.8.22` 与用户态托管 Python（3.10 / 3.12） |
| `FOURIER_ENV` | `$HOME/vtc-envs/fourier-llava` | LLaVA 专属 venv（`env/`）、`LLAVA_SRC`（`src/LLaVA`）、包缓存与 `environment.freeze.txt` |
| `FOURIER_RUNS_HOME` | `$HOME/vtc-runs/fourier-llava` | 原始评测日志、逐题预测与 trace（按运行 ID 隔离） |
| `TMPDIR` | `$HOME/tmp` | 安装与运行临时目录，避免 `pip` 解包撑爆仅剩 ~5 GiB 的系统根分区 `/tmp` |

### 按机器设置什么

| 项目 | AutoDL RTX 4090 | 实验室多卡 RTX 3090（`gpu41`） |
|---|---|---|
| GPU 架构 | Ada Lovelace，计算能力 8.9 | Ampere，计算能力 8.6 |
| 主机设置 | 仓外数据盘、独立环境路径、单张可见卡 | `/home/zengzx` 下的共享资产与独立环境、实际获配的 GPU 编号、进程数及空闲端口；不得假定整机独占 |
| 质量评测 | 单进程完成一档 | 优先每卡单进程各跑独立模型档，日志目录各自唯一；若同档分摊题目，需核对全量样本 ID 无重复或遗漏 |
| 延迟与显存 | 单卡独占、batch 1 | 单请求指标同样单卡独占、batch 1；多卡吞吐单列，毫秒数按 GPU 型号分表 |

### PyTorch 与 CUDA 的复用条件

4090（`sm_89`）与 3090（`sm_86`）共用 `torch==2.5.1+cu124` 与 `torchvision==0.20.1+cu124` 预编译 wheel。预编译 runtime、主机驱动与编译扩展用的 CUDA Toolkit 互相独立：`gpu41` 驱动 `620.70.06` 支持至 CUDA 13.5，可直接运行 `cu124` wheel，无需更换系统 `/usr/local/cuda-11.1`；未来若新增需本地编译的 CUDA 扩展（如源码编译 FlashAttention），再单独检查 toolkit。

环境验收分两级记录：
1. **静态导入通过（无卡也可跑）**：`pip check`、实际模块来源、`llava_compat` 指纹及 `cache_position` 签名校验。
2. **真机 GPU 验收（有卡必跑）**：记录 GPU 型号、设备计算能力、`torch.version.cuda`、`torch.cuda.get_arch_list()`，通过 FP16 SDPA 运算，并在任意工作目录离线跑通 Vanilla 与 F144 的同一非方形图 prefill + 至少 1 个有缓存 decode 步。

### 依赖清单

[requirements.txt](requirements.txt) 固定 PyTorch/cu124、`lmms-eval@9a895c44`、`Fourier-Compressor@3e30ffa8`、`transformers==4.40.2` 与 `calflops==0.3.2`。LLaVA 原仓整包依赖与该版 `lmms-eval` 冲突，因此 `haotian-liu/LLaVA@c121f043` 由 [prepare_env.sh](prepare_env.sh) 干净检出到仓外 `$LLAVA_SRC` 并通过 `.pth` 注册，再由 [llava_compat.py](llava_compat.py) 桥接 `transformers==4.40.2` 的 `cache_position` 与本地 CLIP 路径。

### 3090 独立环境与权重准备

以下命令在待审提交获准推送、`gpu41` 检出该提交后执行。`gpu41` 的系统 Python 3.8 + `pip 20.0.2` 仅用于引导带 `manylinux2014` 标签的 `uv==0.8.22`。网络调用均内置有限重试；若访问 GitHub 慢，可按需设置 `UV_PYTHON_INSTALL_MIRROR` 或 `LLAVA_GIT_URL`。

```bash
# 从 VTC-Research 仓库根目录执行
cd topics/projects/fourier-backbone-landscape/experiments/E002-llava-fourier-budget-sweep

export VTC_ASSETS_HOME="$HOME/vtc-assets"
export VTC_TOOLS_HOME="$HOME/vtc-envs/tools"
export FOURIER_ENV="$HOME/vtc-envs/fourier-llava"
export FOURIER_RUNS_HOME="$HOME/vtc-runs/fourier-llava"
export TMPDIR="$HOME/tmp"
export HF_HUB_CACHE="$VTC_ASSETS_HOME/cache/hf-hub"
export HF_DATASETS_CACHE="$VTC_ASSETS_HOME/cache/hf-datasets"

# 1) 创建独立 Python 3.10 环境并做静态导入（有卡时自动附加 GPU 运算检查）
bash prepare_env.sh

# 2) 下载并按锁文件逐文件校验 6 套权重（共约 66.81 GiB）；能直连官方域时可去掉 HF_ENDPOINT
source "$FOURIER_ENV/env/bin/activate"
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 python prepare_weights.py
```

执行评测与测速时强制离线，不再依赖工作目录：

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
```

[权重入口](prepare_weights.py) 使用[官方文件锁](weights.lock.json)校验分片完整性、字节数及 LFS SHA-256 / Git blob ID，并在 `$VTC_ASSETS_HOME/models/` 与 `$VTC_ASSETS_HOME/models-by-rev/` 建立只占一份空间的软链别名。传给评测器的 `pretrained` 指向带 `llava` 名称的别名路径；CLIP 由 `llava_compat.py` 直接绑定到 `$VTC_ASSETS_HOME/models/openai/clip-vit-large-patch14-336` 绝对目录。

### 运行入口与 CPU 验收

gpu41 的执行工作区基于 `d25d01b`。从本目录使用 3090 专属环境。

```bash
py="$HOME/vtc-envs/fourier-llava/env/bin/python"
CUDA_VISIBLE_DEVICES="" "$py" offline_tasks.py
"$py" pipeline.py plan --through 1
"$py" pipeline.py status
```

| 入口 | 用途 |
|---|---|
| `offline_tasks.py` | 以原生 TaskManager 加载四库，检查题量，并实际读取首、中、末三题的图、prompt、target 和 scorer。重建缓存时使用 `--prepare <固定提交的源码.tar.gz>`，复用仓内数据锁，并补齐安装包遗失的原版 YAML。 |
| `llava_entry.py`、`protocol.py` | 保留原生 CLI 和任务名 `llava`，按 arm 加载固定 revision 的权重。观察原生生成的视觉塔与 projector 输出、LLM 输入长度、样本 ID、像素和 prompt 指纹。每臂一个新进程。 |
| `cpu_check.py ARM TASK 绝对输出目录` | 用微型单层 LLaVA、替代视觉塔、真实 tokenizer 和图像处理器验证原生 CLI、生成及样本落盘。输出目录须为新目录。合成回答仅用于接口测试。 |
| `pipeline.py` | `--through 1` 跑双 CWD 同页探针和四库五臂冒烟。第 2 阶段先验 Vanilla/F144 四格，再补齐十格。任一校准格超过 2 个百分点则停止。第 3 阶段依次跑 OCRBench、DocVQA 并做配对诊断。第 4 阶段选择授权范围内首张实际空闲卡，按设备 UUID 与驱动固定后串行测速，最后输出紧凑报告。 |
| `quality.py` | 检查 doc_id 覆盖、原始回答、分数重聚合和成对输入，输出双向转移、分桶、Top 25、ANLS 分差与 HME100k 复算。OCRBench 的原生 lmms 数值乘 1000 对应总分。 |
| `measure.py` | 单页 probe、仅 LLM eager 的 FLOPs、KV 字节、SDPA 连续 prefill、干净 TTFT/e2e 和分段测速。每种延迟配置 20 次预热、100 次统计。分段 decode 计后续 N−1 次语言模型至 logits 的时间，抽样及调度开销进入残差。 |

获准使用 GPU 后，以下命令使用授权范围内的卡号和资源上限。首次建议 `THROUGH=1`；`THROUGH=4` 将按顺序通过全部门槛。可在服务器 tmux 中运行。CPU 审查会话保持 GPU 隐藏，GPU 命令只在获分配卡的会话运行。

```bash
"$py" pipeline.py run --gpus "$ALLOCATED_GPU_IDS" --through "$THROUGH" \
  --wall-hours "$WALL_HOURS" --min-free-gib "$MIN_FREE_GIB"
# 中断后使用相同目录；resume 按单元核验依赖和协议
"$py" pipeline.py resume --gpus "$ALLOCATED_GPU_IDS" --through "$THROUGH" \
  --wall-hours "$WALL_HOURS" --min-free-gib "$MIN_FREE_GIB"
```

原始结果默认在 `$HOME/vtc-runs/fourier-llava/five-arm-v2`。每次尝试单独保存命令、日志及原生样本；验证后写 `done.json`。收尾汇总在本实验目录的 `summaries/<指纹>/`。完成条件以实测的样本覆盖、分数重聚合、配对检查及计时断言为准。

**2026-12-04 CPU 记录。** 原生离线任务分别读到 GQA 12,578 题、ScienceQA-IMG 2,017 题、OCRBench 1,000 题、DocVQA validation 5,349 题。五臂在同两道 GQA 的 CPU 接口测试中得到 576/256/144/64/36 个投影视觉 token。覆盖四库的原生 CLI 小样通过，测试回答未计入研究结果。同一微型模型上，16/64 token 分段与干净模式的生成序列一致；CUDA 事件测试替身的时间值全部丢弃。GPU 权重加载、缓存生成、十格校准、补测与真实效率数字仍待验证。


#### 无人值守调度

质量队列由当前空闲的授权卡动态领取，保持组间校准门槛。测速选择首张可用卡，已有有效测速结果时继续绑定原设备和驱动。GPU 共享查询无法替代实验室分配；只传获准卡号。全忙时等待，墙钟从启动时开始计。

续跑分别计算质量、同页探针和测速单元的依赖指纹。命令参数、对应模型与数据版本、任务源码和执行实现进入指纹。仅改测速实现可复用质量和同页探针。旧格式或已改变协议的完成标记归档。迁移前的 E002 运行指纹包含启动脚本的原绝对路径。如需继续原运行，从[固定提交的原路径](https://github.com/Westlife-Engineering/VTC-Research/tree/ba82ee2aa486f528ab5eedb62bfd107304d85789/topics/fourier-backbone-landscape/experiments/fourier-llava)恢复原检出。使用当前入口的运行采用新的输出目录。验收逻辑修改后重新检查原产物。原生空字符串保留并计入完成记录的 `empty_answers`，缺失或结构异常的回答仍报错。

`--stall-minutes` 默认 30。每单元从启动开始观察逐题 trace、逐次测速 CSV 或最终结果的增长；父进程轮询和普通日志刷新不重置计时。首次加载及末尾评分同样占用这段宽限时间。超时终止本次启动的进程组，先 TERM，再有界等待并按需 KILL，原因见尝试目录的 `exit.json`。
