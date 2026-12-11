---
experiment_id: E008
topic_id: fourier-backbone-landscape
title: Qwen2.5-VL-3B 全参 Fourier 三预算微调
stage: gpu39 有界预筛已执行，正式训练磁盘受阻
finding: 八卡 FP16 + ZeRO-3 CPUAdam 已有严格 batch 128 全参更新和配对能耗证据。
next_step: 确认完整数据卷与时间预算后，复核微批 2 或在 gpu41 用 BF16 做同协议短跑。
---

# E008 · Fourier-Qwen2.5-VL-3B

从 vanilla 全参微调；先将本地 2/3 对齐官方同档权重与 vanilla，再展开 3/4、1/2。工业数据只在权重冻结后用于横评。

|内容|入口|
|---|---|
|科学配方、分阶段命令、质量门禁|[PLAN.md](PLAN.md)|
|机器预筛、失败尝试、实测裁决|[FEASIBILITY-SMOKE.md](FEASIBILITY-SMOKE.md)|
|原文、权重和 tokenizer 核查|[SOURCES.md](SOURCES.md) · [资产总锁](assets.lock.json)|
|全量数据、磁盘与 PIL 验收|[DATA.md](DATA.md) · [数据准备](prepare_data.py)|
|网格、位置、算子、精度与导出|[TRAINING.md](TRAINING.md) · [训练入口](train.py) · [数值验收](verify_training.py)|
|分布式启动、评测与配对分析|[run.sh](run.sh) · [evaluate.sh](evaluate.sh) · [calibrate.py](calibrate.py)|

[逐卡与逐更新能耗实测](results/gpu-energy.json) · [指标计算](gpu_metrics.py) · [独立复核与遗留项](REVIEW.md)

文献轴为 `read`（v3 §4、§5 与历史附录），代码为 `core-path-verified`。正式资源为 `blocked`。系统模块达到 `smoke-passed`，实测范围限于形状、梯度、权重更新及小模型导出；各次尝试的退出状态单独见实测表。

最近一次矩阵尝试 Cnone02（8 卡 GPU AdamW、50M 子组）为 `failed`，在第 2 步反传 OOM。
