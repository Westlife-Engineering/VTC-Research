---
experiment_id: E008
topic_id: fourier-backbone-landscape
title: Qwen2.5-VL-3B 全参 Fourier 三预算微调
stage: 已暂缓（gpu41 短跑、全量数据与 3B 断点闭环已验收；待高阶大显存/NVLink 显卡复用）
finding: gpu41 八卡 RTX 3090 无 NVLink（NCCL 2.30 GB/s）下，全参 738K×2 实测 ZeRO-3 65.5 s/步（8.74 天）、ZeRO-2 52.9 s/步（7.07 天）；已修复 transformers 4.51.3 视觉 SDPA 稠密 O(L^2) 掩码（CPU 等价性已验，GPU 提速未复测）。
next_step: 保留完整资产与代码待 A100/H100 等大显存 NVLink 节点启用（推荐 ZeRO-1 + 大微批 + 块对角 SDPA）；当前先在 gpu39 用 Vanilla 与官方 0.67 推进工业基准评测。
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

文献轴为 `read`（v3 §4、§5 与历史附录），代码为 `core-path-verified`。资源在 `gpu41` 上已就绪（锁定模型、738,590 条单图全量 `LLaVA-NeXT-Data` 52.76 GiB 与只读 overlay 环境均通过验收；MME/TextVQA 交集分片待补），执行里程碑达到 `smoke-passed`（含 8×3090 真实数据短跑及完整 3B ZeRO-3 断点保存/恢复/导出加载闭环）。

**2026-12-12 暂缓决定**：因 `gpu41`（8×RTX 3090 24 GiB、无 NVLink、NCCL 总线实测 2.30 GB/s）跑满全量 738K×2 全参微调仍需数天连续占卡，暂缓在 3090 上启动正式长训；保留本分支全套锁定数据方案、ZeRO-2/3 入口与已通过 CPU 数值等价验收的块对角视觉 SDPA 修复，供后续迁移至 80G NVLink 节点（如 A100/H100，推荐 ZeRO-1 + 大微批 + 关重计算）直接复用。
