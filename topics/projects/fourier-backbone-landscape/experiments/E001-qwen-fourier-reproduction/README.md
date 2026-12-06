---
experiment_id: "E001"
topic_id: "fourier-backbone-landscape"
title: "Fourier–Qwen 复现与质量、效率补测"
stage: "已完成质量与单页测速"
finding: "Fourier-0.67 在配对 OCRBench 与 DocVQA 上均低于 Vanilla。"
next_step: "若旧数据盘恢复访问，补存历史原件。"
---

# E001 · Fourier–Qwen 复现与质量、效率补测

在 Qwen2.5-VL-3B 上核对论文协议，再比较 OCR、文档问答和单页分段延迟。

[计划](PLAN.md) · [结果与验收](REPORT.md) · [离线资产](assets.json)



## Fourier-Qwen2.5-VL-3B 实验记录

本目录保留 AutoDL 上已完成的 Stage 1 论文校准、Stage 2A 补测与单页延迟实验。仓外实际运行位置及历史命令见报告和源记录。

### 环境与资产

| 项目 | 已验配置或位置 |
|---|---|
| 硬件和运行时 | 单 RTX 4090，Python 3.12.3，PyTorch 2.5.1+cu124，Transformers 4.51.3，bf16，SDPA，batch 1 |
| 环境 | 系统盘 `/root/vtc-lmms-clean/env`。当时的基础镜像提供 torch 软链接；安装和版本取证见 [setup.sh](setup.sh)、[环境记录](environment.txt)、[包快照](freeze.txt)。快照含 AutoDL 本地 wheel/源码路径，跨主机重建需重定位。 |
| 上游源码 | `lmms-eval@9a895c4424b71c65745cf260c6a6b25b25c3e428`、`Fourier-Compressor@3e30ffa8dd24fde54f1326cacf217529344f6a16`；上游源码及缓存位于仓外数据盘。 |
| 权重根目录 | `/root/autodl-tmp/vtc-lmms-clean/models/` |
| W0 | `Qwen2.5-VL-3B-Instruct/66285546d2b821cf421d4f5eb2576359d3770cd3` |
| W1 | `Fourier-Qwen2.5-VL-3B-0.67/efa34af7f4a8a63503d700e5e8595235960f8a67`；官方补丁 ratio=2/3。双臂共用 W0 处理器，独立进程运行。 |
| 数据和日志 | 仓外 `/root/autodl-tmp/vtc-lmms-clean/` 下的 `data/`、任务挂载 `datasets/`、缓存 `hf/`、原始输出 `logs/`。详见 [服务器布局](SERVER-LAYOUT.md)。 |

### 每项实验的最终入口与证据

| 实验 | 调度、模型和检查脚本 | 参数与结果 |
|---|---|---|
| Stage 0，MME 完整配对冒烟 | [数据准备](stage_data.py)、[原生 CLI 包装](run.sh)、[Fourier 适配器](v2plugin/models/adapter.py)、[视觉 trace](v2plugin/models/observe.py)、[逐对核验](verify_pair.py) | [实验配置](config.json)、[6 题摘要](smoke-summary.json)、[配对检查](verify-smoke.json) |
| Stage 1，MME 和 TextVQA | [历史调度与 MME 止损判据](stage1.py)、[单臂 CLI](run.sh)、[原生输出解析](summarize.py)、[配对验证](verify_pair.py)、[按源图统计](source_image_tokens.py) | [MME 判据记录](stage1-gate.json)、[两库分数](stage1-summary.json)、[MME](verify-mme.json)、[TextVQA](verify-textvqa.json)、[运行报告](RUN-REPORT.md) |
| Stage 2A，OCRBench 和 DocVQA | [数据校验](verify_stage2_assets.py)、[任务挂载与调度](stage2_eval.py)、[DocVQA W1 最终重跑入口](run_docvqa_w1_full.sh)、[双臂 CPU 诊断](stage2_diagnose.py) | [输入资产摘要](s2a-assets.json)、[全量结果](s2a-diagnostics/summary.json)、[错例与分桶入口](STAGE-2A-REPORT.md)；[历史中断分析](s2a_partial_docvqa.py)仅对应旧前缀 |
| 单页分辨率阶梯 | [独立进程调度](stage2_profile_driver.py)、[选页、生成与分段计时](profile_latency.py)、[跨臂汇总](profile_summary.py) | [完整参数、命令与分段结果](s2a-profile/SINGLE-PAGE-LATENCY.md)、[每档 CSV](s2a-profile/summary.csv) |

本次版本收录服务器留存的最终源码和紧凑结果。较早运行可通过报告、权重/上游 revision、原始日志及 command.txt 核查；当时没有逐次记录本仓所有脚本哈希。Stage 1 历史调度包含当轮的绝对截止时间，重跑单臂可用下方 run.sh 和新的日志标签。

### 运行入口

下列命令记录已使用的入口。工作目录为服务器仓库的本目录。评测用离线资产；标准任务像素边界为 200704 和 1806336。单臂重跑应使用全新的日志标签。`run.sh` 在对应日志目录的 command.txt 中保存展开后的 CLI。

```bash
cd /root/autodl-tmp/VTC-Research/topics/projects/fourier-backbone-landscape/experiments/E001-qwen-fourier-reproduction
PY=/root/vtc-lmms-clean/env/bin/python
# 单臂命令示例；将标签替换为本次唯一名称
bash run.sh NEW_TAG_W0 mme W0 chat
bash run.sh NEW_TAG_W1 mme W1 chat
# Stage 2A，按既有结果标记衔接；随后在 CPU 上配对诊断
"$PY" stage2_eval.py
CUDA_VISIBLE_DEVICES="" "$PY" stage2_diagnose.py --phase full --tasks ocrbench docvqa_val
# 单页五档测速，要求 RTX 4090 独占及新的输出目录；历史目录已存在
"$PY" -u stage2_profile_driver.py
```

### 已完成结果

| 内容 | 仓内摘要 | 仓外明细（相对 logs/） |
|---|---|---|
| Stage 1，MME、TextVQA | [运行报告](RUN-REPORT.md)、[分数](stage1-summary.json) | `mme-w0/`、`mme-w1/`、`textvqa-w0/`、`textvqa-w1/` |
| Stage 2A，OCRBench 1000 题、DocVQA 5349 题 | [全量报告](STAGE-2A-REPORT.md)、[诊断汇总](s2a-diagnostics/summary.json)、[分桶](s2a-diagnostics/strata.csv)、[错例](s2a-diagnostics/examples.json) | `s2a-full-*/`、`s2a-diagnostics/*-paired.jsonl` |
| 同页五档分辨率，W0 与 W1 | [单页测速](s2a-profile/SINGLE-PAGE-LATENCY.md)、[指标表](s2a-profile/summary.csv) | `s2a-profile/native-W0.jsonl`、`s2a-profile/native-W1.jsonl`、`s2a-profile/summary-samples.csv` |

`s2a-docvqa-partial/` 保留中断时的历史前缀。全量结论以 s2a-diagnostics 为准。[评测版本取证](EVAL-VERSION-AUDIT.md) · [后续 LLaVA 目录](../E002-llava-fourier-budget-sweep/README.md)
