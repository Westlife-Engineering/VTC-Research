# Fourier-LLaVA-v1.5-7B 跨机器配置说明

状态为静态规划。此目录保留跨机环境、权重与兼容性入口；4090、3090 上的 LLaVA 安装、加载、离线生成与速度均待实机验证。已完成的 Qwen 实验见[同级目录](../v2-lmms-clean/README.md)。

## 两台机器共用什么

- 使用同一组模型及 revision、CLIP-L/14-336 视觉塔、`vicuna_v1` 对话模板、图像处理（`image_aspect_ratio="pad"`）、数据 split、提示、评分器、生成参数与可比的精度/注意力后端。目标是原版 576 与 Fourier 256、144、64、36；加载对应权重前分别打 `reserve=16、12、8、6` 的官方补丁，五臂各自独立进程运行。具体版本记录见[静态资产清单](../../04-REPRO-PLAYBOOK.md)。
- 保留 `haotian-liu/LLaVA@c121f0432da27facab705978f83c4ada465e46fd` 干净检出，通过仓内可审计模块 [llava_compat.py](llava_compat.py) 统一处理两项兼容：① 为 `LlavaLlamaForCausalLM.forward` 接收并透传 `transformers==4.40.2` 必需的 `cache_position`；② 在视觉塔构造前把 `openai/clip-vit-large-patch14-336` 重定向至经锁文件校验的本地绝对路径，彻底取消对当前工作目录（CWD）或 Hub `refs/main` 的依赖。
- 共用评测代码和测速边界，按机器分别记录结果。Qwen 的历史 freeze 含 Python 3.12 本地构建路径；LLaVA 使用独立 Python 3.10 环境。

## 仓外长期目录结构（跨课题复用）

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

## 按机器设置什么

| 项目 | AutoDL RTX 4090 | 实验室多卡 RTX 3090（`gpu41`） |
|---|---|---|
| GPU 架构 | Ada Lovelace，计算能力 8.9 | Ampere，计算能力 8.6 |
| 主机设置 | 仓外数据盘、独立环境路径、单张可见卡 | `/home/zengzx` 下的共享资产与独立环境、实际获配的 GPU 编号、进程数及空闲端口；不得假定整机独占 |
| 质量评测 | 单进程完成一档 | 优先每卡单进程各跑独立模型档，日志目录各自唯一；若同档分摊题目，需核对全量样本 ID 无重复或遗漏 |
| 延迟与显存 | 单卡独占、batch 1 | 单请求指标同样单卡独占、batch 1；多卡吞吐单列，毫秒数按 GPU 型号分表 |

## PyTorch 与 CUDA 的复用条件

4090（`sm_89`）与 3090（`sm_86`）共用 `torch==2.5.1+cu124` 与 `torchvision==0.20.1+cu124` 预编译 wheel。预编译 runtime、主机驱动与编译扩展用的 CUDA Toolkit 互相独立：`gpu41` 驱动 `620.70.06` 支持至 CUDA 13.5，可直接运行 `cu124` wheel，无需更换系统 `/usr/local/cuda-11.1`；未来若新增需本地编译的 CUDA 扩展（如源码编译 FlashAttention），再单独检查 toolkit。

环境验收分两级记录：
1. **静态导入通过（无卡也可跑）**：`pip check`、实际模块来源、`llava_compat` 指纹及 `cache_position` 签名校验。
2. **真机 GPU 验收（有卡必跑）**：记录 GPU 型号、设备计算能力、`torch.version.cuda`、`torch.cuda.get_arch_list()`，通过 FP16 SDPA 运算，并在任意工作目录离线跑通 Vanilla 与 F144 的同一非方形图 prefill + 至少 1 个有缓存 decode 步。

## 依赖清单

[requirements.txt](requirements.txt) 固定 PyTorch/cu124、`lmms-eval@9a895c44`、`Fourier-Compressor@3e30ffa8`、`transformers==4.40.2` 与 `calflops==0.3.2`。LLaVA 原仓整包依赖与该版 `lmms-eval` 冲突，因此 `haotian-liu/LLaVA@c121f043` 由 [prepare_env.sh](prepare_env.sh) 干净检出到仓外 `$LLAVA_SRC` 并通过 `.pth` 注册，再由 [llava_compat.py](llava_compat.py) 桥接 `transformers==4.40.2` 的 `cache_position` 与本地 CLIP 路径。

## 3090 独立环境与权重准备

以下命令在待审提交获准推送、`gpu41` 检出该提交后执行。`gpu41` 的系统 Python 3.8 + `pip 20.0.2` 仅用于引导带 `manylinux2014` 标签的 `uv==0.8.22`。网络调用均内置有限重试；若访问 GitHub 慢，可按需设置 `UV_PYTHON_INSTALL_MIRROR` 或 `LLAVA_GIT_URL`。

```bash
# 从 VTC-Research 仓库根目录执行
cd topics/fourier-backbone-landscape/experiments/fourier-llava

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

## 运行入口与 CPU 验收

gpu41 的执行工作区基于 `d25d01b`。从本目录使用 3090 专属环境。

```bash
py="$HOME/vtc-envs/fourier-llava/env/bin/python"
CUDA_VISIBLE_DEVICES="" "$py" offline_tasks.py
"$py" pipeline.py plan --through 1
"$py" pipeline.py status
```

| 入口 | 用途 |
|---|---|
| `offline_tasks.py` | 以原生 TaskManager 加载四库，检查题量，并实际读取首、中、末三题的图、prompt、target 和 scorer。重建缓存时使用 `--prepare <固定提交的源码.tar.gz>`，复用仓外快照清单，并补齐安装包遗失的原版 YAML。 |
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

原始结果默认在 `$HOME/vtc-runs/fourier-llava/five-arm`。每次尝试单独保存命令、日志及原生样本；验证后写 `done.json`。收尾汇总在本实验目录的 `summaries/<指纹>/`。完成条件以实测的样本覆盖、分数重聚合、配对检查及计时断言为准。

**2026-12-04 CPU 记录。** 原生离线任务分别读到 GQA 12,578 题、ScienceQA-IMG 2,017 题、OCRBench 1,000 题、DocVQA validation 5,349 题。五臂在同两道 GQA 的 CPU 接口测试中得到 576/256/144/64/36 个投影视觉 token。覆盖四库的原生 CLI 小样通过，测试回答未计入研究结果。同一微型模型上，16/64 token 分段与干净模式的生成序列一致；CUDA 事件测试替身的时间值全部丢弃。GPU 权重加载、缓存生成、十格校准、补测与真实效率数字仍待验证。


### 无人值守调度

质量队列由当前空闲的授权卡动态领取，保持组间校准门槛。测速选择首张可用卡，已有有效测速结果时继续绑定原设备和驱动。GPU 共享查询无法替代实验室分配；只传获准卡号。全忙时等待，墙钟从启动时开始计。

续跑分别计算质量、同页探针和测速单元的依赖指纹。命令参数、对应模型与数据版本、任务源码和执行实现进入指纹。仅改测速实现可复用质量和同页探针。旧格式或已改变协议的完成标记归档；重跑使用新的尝试目录。验收逻辑修改后重新检查原产物。原生空字符串保留并计入完成记录的 `empty_answers`，缺失或结构异常的回答仍报错。

`--stall-minutes` 默认 30。每单元从启动开始观察逐题 trace、逐次测速 CSV 或最终结果的增长；父进程轮询和普通日志刷新不重置计时。首次加载及末尾评分同样占用这段宽限时间。超时终止本次启动的进程组，先 TERM，再有界等待并按需 KILL，原因见尝试目录的 `exit.json`。
