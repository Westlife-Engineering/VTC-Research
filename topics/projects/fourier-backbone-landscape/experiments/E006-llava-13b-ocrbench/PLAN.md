# E006 · LLaVA-1.5-13B GQA 复现与 OCRBench 规模对照

授权范围、科学协议及回填位置以[原计划](../../designs/llava-13b-ocrbench-plan.md)为准。7B 证据沿用 [E002](../E002-llava-fourier-budget-sweep/REPORT.md)。预测为异形文字的 F144 相对增益和场景问答降幅在 13B 仍同号。方向、幅度和反例按官方发布系统的配对结果解释。

- 背景和门槛。Fourier arXiv v3 第 10 页 Table 3 报告 13B 原版 63.3%、F144 62.7%，原版行转引自 LLaVA。GQA balanced testdev 每臂 12,578 题，逐臂与锚点相差不超过 2 pp 才自动放行 OCRBench。[论文 Table 3](https://arxiv.org/pdf/2508.06038v3#page=10)
- 资产。固定[本实验权重](weights.lock.json)、[E002 数据快照](../E002-llava-fourier-budget-sweep/datasets.lock.json)和[视觉塔](../E002-llava-fourier-budget-sweep/weights.lock.json)。GQA 题与图为同一 revision。OCRBench 使用 test 快照的原始 ID 50–99、300–499，原生判分按两类分别汇总。小样使用 GQA 原始 ID 0、6289、12577 和 OCRBench ID 50、300。
- 执行。使用 gpu41 已授权卡数、磁盘和时间，默认两张空闲 3090 按层切分。GQA 每臂四个确定性分片，OCRBench 每臂两个。保留原生 `lmms-eval` 任务请求、图像入口、生成和逐题评分，沿用 E002 LLaVA FP16、SDPA、`vicuna_v1`、336×336 补边和 greedy batch size 1。两臂各独立进程，F144 在 projector 前使用 `reserve=12`。
- 恢复。每题推理、trace 与原生分数在同一 SQLite 事务提交。用唯一键 `(task, doc_id)`、配置哈希和冻结分片检查续跑范围。每次重启用原运行目录重启监测，已完成的分片与已提交的样本可复用。收尾从逐题 SQLite 读回，核对截图前原图片哈希、输入张量哈希、题面、真值、顺序和原生分数，写出配对证据。云端权重镜像由 Git blob 和 LFS 文件哈希验收。

运行入口如下。实际轮次命令、样本与逐 attempt 状态保存在对应运行目录。

```bash
py="$HOME/vtc-envs/fourier-llava/env/bin/python"
run_dir=$(cat "$HOME/vtc-runs/fourier-llava/E006/current")
"$py" -u benchmark.py "$run_dir" prepare
"$py" -u dispatch.py "$run_dir" monitor
```

## OCRBench v1 全量补测

2026-12-10，按追加授权在 gpu41 补跑 OCRBench v1 test 剩余 750 道题。父 Run 已通过 GQA 与 OCRBench 250 题验收。沿用同一模型、权重、数据、提示、生成和评分版本，用固定全量清单扣除父 Run 的 250 个原始 ID。每臂沿用两个断点分片和动态双卡调度。

合并前校验父 Run、题目清单和冻结预测的 SHA-256，核验 250 与 750 个 ID 的覆盖和顺序。合并后逐题复算两臂的原生分数，确认 1,000 个唯一 ID、10 个子类、图像哈希、真实 token 数和配对输入。报告总分、各子类和双向转移，历史 7B 对照使用 E002 的相同原生口径。

```bash
run_base="$HOME/vtc-runs/fourier-llava/E006"
parent_run=$(cat "$run_base/current")
full_run=$(cat "$run_base/current-full-ocrbench")
"$py" -u full_ocrbench.py "$full_run" "$parent_run"
"$py" -u dispatch.py "$full_run" monitor --stage ocrbench
"$py" -u full_ocrbench.py "$full_run" "$parent_run" --merge
```
