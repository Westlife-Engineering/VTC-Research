# V2 Stage 0–1 · RTX 4090 全量对账

2026-12-03，local-measurement。MME 2148.43 → 2127.02（-21.41 原始分），TextVQA val 78.49 → 76.24（-2.25 个百分点）。 MME 两臂偏差分别为 +10.13 和 +16.22 分，方向与论文一致，满足预设继续条件。TextVQA 两臂偏差为 +0.89 和 +0.14 个百分点，论文的两臂差为 −1.50 个百分点。

| 基准 / 臂 | 题数 / 源图 | Perception | Cognition | 实测 | 论文 | 实测−论文 | 平均 #I | CLI 墙钟 | 峰值 GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mme / W0 Vanilla | 2,374 / 1,187 | 1540.21 | 608.21 | **2148.43** | 2138.3 | +10.13 | 907.19 | 24:04 | 7.84 |
| mme / W1 Fourier | 2,374 / 1,187 | 1528.44 | 598.57 | **2127.02** | 2110.8 | +16.22 | 392.78 | 19:14 | 7.62 |
| textvqa_val / W0 Vanilla | 5,000 / 3,166 | — | — | **78.49** | 77.6 | +0.89 | 977.53 | 41:40 | 7.82 |
| textvqa_val / W1 Fourier | 5,000 / 3,166 | — | — | **76.24** | 76.1 | +0.14 | 419.38 | 39:51 | 7.60 |

**计量口径。** MME 为原始分，两分项相加。TextVQA 为 validation 全量 5,000 题，`ocr: false`，EvalAI 留一多参考答案软分乘 100。单臂墙钟为包含模型加载、原生推理、张量哈希、计分和落盘的完整 CLI 时间（分:秒）；峰值为整个进程的 PyTorch CUDA allocated 显存。首次缓存建立也计入对应进程。

**视觉 token。** #I 取视觉模块输出的实测行数，按数据集源图像 ID 等权。MME 共 1,187 个源图 ID、1,177 种不同输入张量；TextVQA 共 3,166 个源图 ID。按源图核算时，将原生样本的请求按固定版本 Chat Collator 的实际排序对齐视觉 trace，并验证同一个源图的所有提问都得到一致的图像哈希和 token 数。MME 每图压缩 56.70%，TextVQA 每图压缩 57.10%。Table 4 给出的 553 → 236（−57.3%）是论文汇总均值，未披露这两库各自的绝对 #I。 [源图统计](source-images.json) · [MME 逐题配对核验](verify-mme.json) · [TextVQA 逐题配对核验](verify-textvqa.json)

**运行边界。** 本轮自首个远端资源核查至最后一个 CLI 结束用时 138:03（分:秒）。系统盘目录新增 1.42 GiB，数据盘目录新增 4.73 GiB。 预算分别为 180 分钟、8 GiB 和 15 GiB。MME 的 Simple 止损条件未触发。Stage 0–1 已结束，Stage 2 等待单独指令。[预算实测](resources.json) · [固定配置](config.json)

## Stage 0 与环境

用户确认将最初的 5 题调整为覆盖其全部题目的最小完整配对前缀。前 6 题共 3 张图；默认 Chat 原生 CLI 两臂分别在新进程完成，输入像素哈希、原始 grid、提示和目标答案逐项一致，实际输出 279→120、290→114、270→120，平均降幅 57.81%。这六题均来自 Cognition。两臂各自的 150.0 只用于验证计分入口。[冒烟汇总](smoke-summary.json) · W0 trace（AutoDL `/root/autodl-tmp/vtc-lmms-clean/logs/smoke-w0-r2/trace.jsonl`） · W1 trace（AutoDL `/root/autodl-tmp/vtc-lmms-clean/logs/smoke-w1/trace.jsonl`）

环境为全新 venv，`include-system-site-packages=false`。只读链接基础镜像的 Torch 2.5.1+cu124 / torchvision 0.20.1+cu124 及其 CUDA、Triton 二进制。Transformers 4.51.3、qwen-vl-utils 0.0.11、datasets 3.6.0、PyArrow 17.0.0。历史 NumPy 固定为 1.26.4；首装时自动解析的新 PyArrow 无法导入，切回 17.0.0。原 decord 0.6.0 发布 wheel 内声明 cp36，按上游源码在 Python 3.12 重建 Python 绑定，使用官方 x86_64 原生 C 库及 FFmpeg，实测 FFI 调用并通过 `pip check`。环境与两份固定提交源码包摘要均已留存。[环境快照](environment.txt) · [完整 freeze](freeze.txt) · [安装脚本](setup.sh) · [decord 构建](build_decord.sh)

原生 wheel 安装后首次 W0 CLI 报任务找不到。执行时将同 SHA 的完整源码树加入 PYTHONPATH，使任务发现读取该提交的原始 YAML。两臂共享 W0 的 processor、tokenizer 和 chat template，加载 slow Qwen2VLImageProcessor，显式像素上下限 200704/1806336、bf16、SDPA、batch=1。Fourier 子类加载父类后调用官方 `apply_to_qwen2_5_vl(...,ratio=2/3)`。两臂都继承历史 Chat 的 `generate_until`，观测钩子只记录视觉输出和生成参数。生成时两臂均为 greedy、beam 1、tokenizer EOS 151645；两份 checkpoint 均含 repetition_penalty=1.05，调用层未覆盖。各任务实际传入的全部生成参数及 checkpoint 配置见逐臂 JSON。[模型接入](v2plugin/models/adapter.py) · [观测钩子](v2plugin/models/observe.py) · [运行摘要](stage1-summary.json)

## 数据与原生命令

数据盘中按原 YAML 的相对 dataset_path 建立本地镜像，逐文件以固定 HF revision 校验，再由原生任务加载。MME 使用完整 test；TextVQA 使用全部三个 validation 分片，保留原始特征 schema，工作数据卡只列 validation，原版数据卡另存。此操作缩小本地缓存；评分任务、样本内容、样本顺序、提示和计分函数沿用固定提交。TextVQA 有一次网络连接重置，断点续传后各分片均通过 SHA-256。[数据准备](stage_data.py) · [上游九库取证](EVAL-VERSION-AUDIT.md)

以下六条均在服务器 `/root/autodl-tmp/vtc-lmms-clean/datasets` 下用独立进程执行。环境变量、插件注册和结果目录创建见 [run.sh](run.sh)。原始逐题输出与 trace 留在数据盘各运行目录。

**smoke-w0-r2**

```bash
python -m lmms_eval --model qwen2_5_vl --model_args pretrained=/root/autodl-tmp/vtc-lmms-clean/models/Qwen2.5-VL-3B-Instruct/66285546d2b821cf421d4f5eb2576359d3770cd3\,min_pixels=200704\,max_pixels=1806336\,dtype=bfloat16\,attn_implementation=sdpa --tasks mme --batch_size 1 --log_samples --output_path /root/autodl-tmp/vtc-lmms-clean/logs/smoke-w0-r2/results --limit 6
```

原始结果 `/root/autodl-tmp/vtc-lmms-clean/logs/smoke-w0-r2/results/Qwen2.5-VL-3B-Instruct__66285546d2b821cf421d4f5eb2576359d3770cd3/20261203_041400_results.json`。

**smoke-w1**

```bash
python -m lmms_eval --model qwen2_5_vl_fourier --model_args pretrained=/root/autodl-tmp/vtc-lmms-clean/models/Fourier-Qwen2.5-VL-3B-0.67/efa34af7f4a8a63503d700e5e8595235960f8a67\,min_pixels=200704\,max_pixels=1806336\,dtype=bfloat16\,attn_implementation=sdpa --tasks mme --batch_size 1 --log_samples --output_path /root/autodl-tmp/vtc-lmms-clean/logs/smoke-w1/results --limit 6
```

原始结果 `/root/autodl-tmp/vtc-lmms-clean/logs/smoke-w1/results/Fourier-Qwen2.5-VL-3B-0.67__efa34af7f4a8a63503d700e5e8595235960f8a67/20261203_041440_results.json`。

**mme-w0**

```bash
python -m lmms_eval --model qwen2_5_vl --model_args pretrained=/root/autodl-tmp/vtc-lmms-clean/models/Qwen2.5-VL-3B-Instruct/66285546d2b821cf421d4f5eb2576359d3770cd3\,min_pixels=200704\,max_pixels=1806336\,dtype=bfloat16\,attn_implementation=sdpa --tasks mme --batch_size 1 --log_samples --output_path /root/autodl-tmp/vtc-lmms-clean/logs/mme-w0/results
```

原始结果 `/root/autodl-tmp/vtc-lmms-clean/logs/mme-w0/results/Qwen2.5-VL-3B-Instruct__66285546d2b821cf421d4f5eb2576359d3770cd3/20261203_041519_results.json`。

**mme-w1**

```bash
python -m lmms_eval --model qwen2_5_vl_fourier --model_args pretrained=/root/autodl-tmp/vtc-lmms-clean/models/Fourier-Qwen2.5-VL-3B-0.67/efa34af7f4a8a63503d700e5e8595235960f8a67\,min_pixels=200704\,max_pixels=1806336\,dtype=bfloat16\,attn_implementation=sdpa --tasks mme --batch_size 1 --log_samples --output_path /root/autodl-tmp/vtc-lmms-clean/logs/mme-w1/results
```

原始结果 `/root/autodl-tmp/vtc-lmms-clean/logs/mme-w1/results/Fourier-Qwen2.5-VL-3B-0.67__efa34af7f4a8a63503d700e5e8595235960f8a67/20261203_043923_results.json`。

**textvqa-w0**

```bash
python -m lmms_eval --model qwen2_5_vl --model_args pretrained=/root/autodl-tmp/vtc-lmms-clean/models/Qwen2.5-VL-3B-Instruct/66285546d2b821cf421d4f5eb2576359d3770cd3\,min_pixels=200704\,max_pixels=1806336\,dtype=bfloat16\,attn_implementation=sdpa --tasks textvqa_val --batch_size 1 --log_samples --output_path /root/autodl-tmp/vtc-lmms-clean/logs/textvqa-w0/results
```

原始结果 `/root/autodl-tmp/vtc-lmms-clean/logs/textvqa-w0/results/Qwen2.5-VL-3B-Instruct__66285546d2b821cf421d4f5eb2576359d3770cd3/20261203_050223_results.json`。

**textvqa-w1**

```bash
python -m lmms_eval --model qwen2_5_vl_fourier --model_args pretrained=/root/autodl-tmp/vtc-lmms-clean/models/Fourier-Qwen2.5-VL-3B-0.67/efa34af7f4a8a63503d700e5e8595235960f8a67\,min_pixels=200704\,max_pixels=1806336\,dtype=bfloat16\,attn_implementation=sdpa --tasks textvqa_val --batch_size 1 --log_samples --output_path /root/autodl-tmp/vtc-lmms-clean/logs/textvqa-w1/results
```

原始结果 `/root/autodl-tmp/vtc-lmms-clean/logs/textvqa-w1/results/Fourier-Qwen2.5-VL-3B-0.67__efa34af7f4a8a63503d700e5e8595235960f8a67/20261203_054402_results.json`。
