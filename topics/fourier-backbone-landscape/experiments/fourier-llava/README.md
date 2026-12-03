# Fourier-LLaVA-v1.5-7B 跨机器配置说明

状态为静态规划。此目录仅有说明；4090、3090 上的 LLaVA 安装、加载与速度均待实机验证。已完成的 Qwen 实验见[同级目录](../v2-lmms-clean/README.md)。

## 两台机器共用什么

- 使用同一组模型及 revision、CLIP-L/14-336 视觉塔、vicuna_v1 对话模板、图像处理、数据 split、提示、评分器、生成参数与可比的精度/注意力后端。目标是原版 576 与 Fourier 256、144、64、36；加载对应权重前分别打 reserve=16、12、8、6 的补丁，原版独立进程运行。具体版本记录见[静态资产清单](../../04-REPRO-PLAYBOOK.md)。
- 共用评测代码和测速边界，按机器分别记录结果。论文校准、额外 DocVQA/OCRBench 以及效率测量的具体顺序和验收标准留待实验计划确定。
- 共享依赖规格的前提是 LLaVA 加载器、Fourier 补丁、lmms-eval 与 PyTorch 的组合验证通过。Qwen 的历史 freeze 含 Python 3.12 本地构建路径；LLaVA 使用独立环境。权重、虚拟环境、机器环境变量、缓存、凭据和原始日志放在仓外。仓内记录模型 ID、revision 和协议。

## 按机器设置什么

| 项目 | AutoDL RTX 4090 | 实验室多卡 RTX 3090 |
|---|---|---|
| GPU 架构 | Ada Lovelace，计算能力 8.9 | Ampere，计算能力 8.6 |
| 主机设置 | 仓外数据盘、独立环境路径、单张可见卡 | 用户自己的资产根目录与独立环境、实际获配的 GPU 编号、进程数及空闲端口；不得假定整机独占 |
| 质量评测 | 单进程完成一档 | 优先每卡单进程各跑独立模型档，日志目录各自唯一；若同档分摊题目，需核对全量样本 ID 无重复或遗漏 |
| 延迟与显存 | 单卡独占、batch 1 | 单请求指标同样单卡独占、batch 1；多卡吞吐单列，毫秒数按 GPU 型号分表 |

## PyTorch 与 CUDA 的复用条件

可以选择同一 PyTorch 版本和同一 CUDA runtime wheel，分别在两台机器上安装。条件是 wheel 支持两张卡的计算能力（含兼容的二进制或 PTX）、Python ABI 与操作系统匹配，两边的 NVIDIA 驱动都能运行对应 runtime。GPU 架构不同本身不要求两套 PyTorch 版本。预编译 wheel 的 runtime、主机驱动和编译扩展用的 CUDA Toolkit 是三项独立条件；nvidia-smi 展示的 CUDA 版本表示驱动可支持的上限。

选择版本前逐台记录驱动、torch 版本、torch.version.cuda、设备名、设备计算能力与 torch.cuda.get_arch_list()。未来若启用 FlashAttention 等编译扩展，还需检查其 wheel/编译目标是否覆盖两卡，无法共用时单独构建并记录版本与后端。最后用相同输入验通视觉塔、压缩与生成，再判断同一规格可复用。Qwen 曾实测的 torch 2.5.1+cu124 仅作环境记录，LLaVA 版本组合待定。

[GPU 计算能力](https://developer.nvidia.com/cuda/gpus) · [CUDA 驱动兼容规则](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) · [PyTorch wheel 版本表](https://pytorch.org/get-started/previous-versions/) · [Fourier 官方安装与 LLaVA 补丁](https://github.com/whyisverysmart/Fourier-Compressor#installation)

## 依赖清单

[requirements.txt](requirements.txt) 是 4090 / 3090 共用的候选推理依赖。它固定 PyTorch/cu124 和两个上游提交，并说明如何按固定 SHA 引入 LLaVA 加载器源码。LLaVA 原仓的整包依赖与评测器有版本冲突，因此加载器单独通过源码路径引入。清单已检查语法，依赖解析、模型加载与双臂冒烟待验证。

## 3090 独立环境与权重准备

以下命令在这次提交获准推送、gpu41 获取到该提交后执行。使用具备网络和足够磁盘的用户目录；单独设置 FOURIER_HOME 可选择实验室数据盘。gpu41 的系统 Python 3.8 仅用于引导 uv。脚本在仓外安装用户态 Python 3.10 和专属 venv，模型及评测依赖只进入这个 venv，不复用 AutoDL 或其他项目环境。需要能访问 PyPI、PyTorch wheel 源、GitHub 和 Hugging Face。

```bash
# 从 VTC-Research 仓库根目录执行
cd topics/fourier-backbone-landscape/experiments/fourier-llava
export FOURIER_HOME="$HOME/vtc-fourier-llava"
bash prepare_env.sh
source "$FOURIER_HOME/env/bin/activate"
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 python prepare_weights.py
```

[环境入口](prepare_env.sh) 自动取得固定 SHA 的 LLaVA 推理源码，将其路径注册到专属 venv，再检查包依赖与模型导入。[权重入口](prepare_weights.py) 下载固定 revision 的 Vanilla 7B、Fourier 256/144/64/36，以及共享 CLIP-L/14-336；检查权重索引列出的分片、大小及 LFS SHA-256。允许中断后重跑，HF 缓存和模型别名共用一份文件。运行时从 `$FOURIER_HOME/models` 启动，LLaVA 配置中的 `openai/clip-vit-large-patch14-336` 会命中已核实的本地路径。传给评测器的 `pretrained` 指向 models 下带 llava 名称的别名，不直接使用以 SHA 命名的缓存快照。

环境的精确包清单将写到仓外 `$FOURIER_HOME/environment.freeze.txt`。安装与资产准备可独立完成；实际 GPU 加载、Fourier 预算/patch 验收、评测和效率测试属于后续实验。

gpu41 预检时，系统 Python 3.8 和 pip 可用，GitHub、PyPI、PyTorch wheel 索引可达。HF 官方域直连未成功，上述命令使用已验证能访问元数据和代表性大分片响应头的镜像；能直连官方域时也可以直接执行 `python prepare_weights.py`。下载文件总计约 66.81 GiB，另需预留 Python 环境和安装缓存空间。下载器以[官方文件清单](weights.lock.json)中的 SHA-256（LFS）和 Git blob ID（普通文件）逐文件验证，支持使用相同 FOURIER_HOME 重试。HEAD 检查仅确认端点响应。

依赖审查针对 Linux x86_64 / glibc 2.31 / Python 3.10 元数据完成，候选依赖可解析；3090 实际安装由上述独立环境入口完成，以 pip check 和运行时导入检查为准。
