# E003 结果与验收

## gpu41 单卡 RTX 3090 正式延迟

`local-measurement` · GPU 4 · 6 臂，每组合 20 次预热和 100 次记录。固定 DocVQA val 56438、336×336 pad、vicuna_v1、batch 1、FP16 LLaVA 与 KV、SDPA，用本组同卡 Vanilla 计算比值。延迟列为均值，TPOT 为分段 64-token 中位数，显存为对应 clean 64 的峰值 allocated。

| 臂 | 视觉 token | 视觉入口至首 logits ms | TTFT 近似 ms | E2E 16 ms | E2E 64 ms | TPOT 64 ms/token | 64-token 峰值 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 576 | 165.93 | 202.18 | 633.87 | 2034.53 | 29.02 | 13.93 |
| F144 | 144 | 84.74 | 117.36 | 554.01 | 1940.54 | 29.25 | 13.49 |
| MQT | 144 | 86.01 | 119.60 | 551.67 | 1952.24 | 29.09 | 13.47 |
| TokenPacker | 144 | 84.03 | 118.11 | 560.60 | 1978.34 | 29.13 | 13.52 |
| VisionZip | 144 | 86.56 | 122.08 | 572.81 | 1966.45 | 28.86 | 13.52 |
| CDPruner | 144 | 137.02 | 170.02 | 590.27 | 1990.23 | 28.64 | 13.96 |

五个 144-token 方法的 TTFT 近似为同卡 Vanilla 的 1.19–1.72× 加速，64-token E2E 为 1.02–1.05×。VisionZip 单 token 四段中位数为 116.27 / 117.72 / 124.12 / 116.63 ms，波动未改变对 Vanilla 的加速方向，接近的方法不据此排位。CDPruner 的 FP32 CLIP 文本塔、visual_projection 和 DPP 计入压缩耗时。

[本轮 Run](results/runs/20261208T164017Z-gpu41-e856d042375756d7a33dc04a2492aca7.json) · [原始汇总](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/single-3090-latency-20261208T164017Z-formal-cases-6fa7a4af/summary.json) · [遥测分段复核](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/single-3090-latency-20261208T164017Z-formal-cases-6fa7a4af/review-blocks.csv)

[单卡延迟解读：预算取舍、方法差异与论文对照](../../reports/gpu41-single-gpu-latency.md)

## 历史 gpu39 双卡记录与质量评测

六臂的四库比较和正式测速见原运行报告。RefCOCO 在原日志中使用 lmms-lab 验证集打包版。最终跨方法对照使用筛选后的标准 UNC val 与还原到原图的坐标，保留两种口径及相应的评分记录。

DocVQA 的 ANLS 复算保留固定预测与评分器差异。原版方法总表见综合诊断报告 §1。变体的解释分别见 E004 和 E005。

[短跑报告](SMOKE-REPORT-GPU39.md) · [运行报告](RUN-REPORT-GPU39.md) · [评分审计](BENCHMARK-AUDIT-GPU39.md) · [最终综合诊断报告](DIAGNOSTICS-REPORT-GPU39.md) · [原版得分证据](diagnostics/records/original-methods.json)

[逐次运行记录](results/runs/) · [指标表](results/metrics.csv) · [验收](results/acceptance.json) · [证据位置与回读](results/README.md)
