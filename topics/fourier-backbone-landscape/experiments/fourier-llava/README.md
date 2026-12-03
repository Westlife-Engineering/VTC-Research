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
