# gpu41 下载清单

**首轮补一套模型和两套数据。** Bifocal 复用已在 gpu41 的 LLaVA 与 CLIP，补 RefCOCO，核实并复用 OCRBench 缓存。S²Prune 补 Qwen2.5-VL-7B-Instruct 以及 MMBench 的英文 dev 分片。两者均使用作者算法和公开基座，无需训练权重或 TRODO。

## 服务器与空间

2026-12-08 只读 SSH 核查：gpu41 有 8 张 RTX 3090，每卡 24,576 MiB，查询时每卡剩余 1,732–2,368 MiB。模型、环境和输出共用 `/home`，当时可用约 178 GiB；驱动 620.70.06，glibc 2.31。环境与数据下载可先在 CPU 阶段准备，待空闲 3090 释放后由执行 agent 按需分配卡数（Bifocal 质量评测多卡并行，S²Prune 质量评测双卡防 OOM，单卡测速遇 OOM 跳过）。模型和数据存 `~/vtc-assets/`，两个虚拟环境各自安装，预测与日志存 `~/vtc-runs/block-local-freq-spatial-vtc/`。

| 资产 | 固定版本与内容 | gpu41 处理 |
| --- | --- | --- |
| Bifocal 基座 | `liuhaotian/llava-v1.5-7b@4481d270cc22fd5c4d1bb5df129622006ccd9234`，含 tokenizer 与 projector | 已有 `~/vtc-assets/models-by-rev/liuhaotian/llava-v1.5-7b@4481d270cc22`，用模型目录作为 `MODEL_PATH`。 |
| Bifocal 视觉塔 | `openai/clip-vit-large-patch14-336@ce19dc912ca5cd21c8a653c79e251e808ccabcd1` | 已有 `~/vtc-assets/models-by-rev/openai/clip-vit-large-patch14-336@ce19dc912ca5`；现有缓存缺 `refs/main`，运行命令在专用缓存将原始模型 ID 绑定到此 revision。 |
| Bifocal 的 RefCOCO | 作者 YAML 用 `lmms-lab/RefCOCO`，HF 现指向 `lmms-lab-encoder/RefCOCO@a5dff0b3194715fda69b2d6a0d2aaafb41eaa407` | gpu41 缓存未见；只取 testA 分片 129,502,844 字节。公开查看 API 逐区域统计为 1,975 个区域、5,657 条表达式。官方 testA 任务从 `testA` split 读图和框，预处理按表达式展开。 |
| Bifocal 的 OCRBench | `echo840/OCRBench@92a54bd1384387c178d5a07140a2d85e0a3d12e1`，v1 test | 现有 test parquet 67,576,988 字节，已用 pyarrow 读取元数据确认 1,000 行，SHA-256 与发布值一致。v0.3.4 的 YAML 设置 `token: True`，运行命令将同一任务绑定到这份本地 parquet。 |
| S²Prune 基座 | `Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5` | 常用模型目录未见；下载同一快照的五片 safetensors、索引、config、tokenizer、processor 及聊天模板。官方文件树约 16.6 GB。 |
| S²Prune 的 MMBench | `lmms-lab-encoder/MMBench@56ba1af8954932c4804bd3f522e05ed96e63b654` 中的 `en/dev-00000-of-00001.parquet` | 只取英文 dev 分片（96,595,184 字节，4,329 行），保持 `<data-root>/en/dev-00000-of-00001.parquet`。作者 loader 读取内嵌图像、选项和答案，自行生成 JPEG 缓存。smoke 从该分片取一张图。 |

表中的 HF SHA 是本次选定的可追溯快照。作者仓库给出模型名、任务名或目录约定，未逐项声明原论文所用的 HF revision。[资产锁](assets.lock.json)列出各文件精确字节数与 SHA-256/Git blob 哈希。完整新下载清单共 **16,822,077,790 字节（15.67 GiB）**，另计两个软件环境和解码缓存。gpu41 上已有的 LLaVA 两片、CLIP 和 OCRBench 均已实际重算 SHA-256，与锁值相同。Bifocal 按原始任务名加载，运行时保存实际解析的 Arrow 指纹与 split；若 HF 重定向或缓存方式改变，优先查明是否仍读到同一快照。[LLaVA 权重锁](../../../projects/fourier-backbone-landscape/experiments/E002-llava-fourier-budget-sweep/weights.lock.json) · [RefCOCO 数据树](https://huggingface.co/datasets/lmms-lab-encoder/RefCOCO/tree/a5dff0b3194715fda69b2d6a0d2aaafb41eaa407) · [OCRBench 数据树](https://huggingface.co/datasets/echo840/OCRBench/tree/92a54bd1384387c178d5a07140a2d85e0a3d12e1) · [Qwen 模型文件](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) · [MMBench 英文分片](https://huggingface.co/datasets/lmms-lab-encoder/MMBench/tree/56ba1af8954932c4804bd3f522e05ed96e63b654/en)

## 源码与环境

| 用途 | 版本选择 | 安装差异与核对项 |
| --- | --- | --- |
| Bifocal | `EIT-NLP/Bifocal@e50d76571ac933e641d8259f0f5e6c80953d9d85`；`lmms-eval@v0.3.4` 对应 `a863517758764b2da7be0b5649d68fa744ab73e6`。LLaVA 作者未锁 SHA，本地选择 gpu41 已核对的上游 `c121f0432da27facab705978f83c4ada465e46fd`。 | 作者 requirements 锁 Torch 2.11.0、torchvision 0.26.0、Transformers 4.54.0、accelerate 1.4.0。README 写 Python 3.10，固定评测包声明 ≥3.12。首选独立 Python 3.12，记录与 README 的差异。安装后按原顺序装 decoder patch 并执行 check。 |
| S²Prune | `yuanyuanjia71-spec/S2Prune@de3e6d497bc03e286c29fd79a3e443d76864a140`；作者环境为 CUDA 12.1、Torch 2.4.1、Transformers 4.49.0、accelerate 1.0.1。 | README 写 Python 3.8.10，但指定 Transformers 的包元数据要求 ≥3.9。采用 gpu41 已有 CPython 3.10.18 建独立环境，Torch 2.4.1 cu121，保留其余上游依赖，验证 processor 与 Qwen decoder 导入。 |

Bifocal 的补丁写入当前环境内 Transformers 的 Llama 源文件。已有 `fourier-llava` 环境仅供查询权重与上游 LLaVA 提交。每个新环境记录 Python 版本、`pip freeze`、Torch wheel/CUDA 构建、GPU driver 及各 checkout SHA；如实登记依赖冲突与兼容改动。[Bifocal 安装文件](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/install.sh) · [lmms-eval Python 要求](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/a863517758764b2da7be0b5649d68fa744ab73e6/pyproject.toml) · [S²Prune 依赖](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/requirements.txt) · [Transformers 4.49.0 发布元数据](https://pypi.org/project/transformers/4.49.0/)

首批只准备上表资产。后续如做整张论文表，再按[分阶段计划](PLAN.md)补其他测试集、展开缓存和第三方评分依赖。共享分区约有 178 GiB 可用，根分区上的 /tmp 约 5.1 GiB，故安装临时文件也放在 /home。

**gpu41 网络与工具实查。** 2026-12-08 01:37（台北），直连 `huggingface.co` 超时。经 `hf-mirror.com` 在内存读取固定 Qwen config、第一片 safetensors、RefCOCO 和 MMBench parquet 文件头，分别核到 Qwen 架构字段、权重元数据和两个 `PAR1` 签名；锁文件中的哈希来自 Hugging Face 的固定 revision。对两个 GitHub 仓库运行 `git ls-remote` 得到上表 SHA。PyPI、PyTorch cu121 索引可达。系统有 GCC 9.4、CMake 3.16.3 和用户级 uv。现有 hub 的 CLIP 快照缺 `refs/main`，当前用户的默认 HF token 文件及 HF_TOKEN 均为空；本方案用单独的本地解析路径与数据路径绑定处理这两项，无需索取账户密钥。
