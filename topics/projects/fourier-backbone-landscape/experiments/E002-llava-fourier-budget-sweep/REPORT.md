# E002 结果与验收

## gpu41 单卡 RTX 3090 正式延迟

`local-measurement` · GPU 0 · 5 臂，每组合 20 次预热和 100 次记录。固定 DocVQA val 56438、336×336 pad、vicuna_v1、batch 1、FP16 LLaVA 与 KV、SDPA，用本组同卡 Vanilla 计算比值。延迟列为均值，TPOT 为分段 64-token 中位数，显存为对应 clean 64 的峰值 allocated。

| 臂 | 视觉 token | 视觉入口至首 logits ms | TTFT 近似 ms | E2E 16 ms | E2E 64 ms | TPOT 64 ms/token | 64-token 峰值 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 576 | 162.54 | 197.81 | 631.41 | 2034.00 | 28.93 | 13.93 |
| F256 | 256 | 127.91 | 161.24 | 594.50 | 1976.28 | 29.17 | 13.60 |
| F144 | 144 | 83.30 | 117.04 | 560.46 | 1955.87 | 29.06 | 13.49 |
| F64 | 64 | 57.95 | 92.77 | 526.04 | 1920.27 | 28.91 | 13.42 |
| F36 | 36 | 58.47 | 89.12 | 523.22 | 1919.48 | 29.47 | 13.39 |

F36 的 TTFT 近似为 89.1 ms，较同卡 Vanilla 加速 2.22×。64-token E2E 最多加速约 1.06×，F64 与 F36 的时长接近。E002 各计时组合的四段中位数极差约在 1.1% 以内。分段之和与本次墙钟的残差，以及与独立 clean 批次的中位数差，均保存在复核记录中。

[本轮 Run](results/runs/20261208T164017Z-gpu41-877e5fcecb2a5738a2e2c7ec8ae6cb1e.json) · [原始汇总](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/single-3090-latency-20261208T164017Z-formal-cases-6fa7a4af/summary.json) · [遥测分段复核](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/single-3090-latency-20261208T164017Z-formal-cases-6fa7a4af/review-blocks.csv)

[单卡延迟解读：预算取舍、方法差异与论文对照](../../reports/gpu41-single-gpu-latency.md)

## 7B / 13B 质量对照

`local-measurement` · GQA balanced testdev 每臂 12,578 题，使用原生 exact match。13B 双臂的绝对偏差均小于 2 pp，逐题对齐和原生重评分通过后，自动接续 OCRBench。F144 相对同规模原版的 GQA 变化由 7B 的 −0.25 pp 变为 13B 的 −0.60 pp。

| 规模及主机 | 臂 | 正确 / 总数 | 本机准确率 | 论文锚点 | 本机 − 论文（pp） |
| --- | --- | ---: | ---: | ---: | ---: |
| 7B · gpu39 | Vanilla | 7,790 / 12,578 | 61.93% | 62.0% | −0.07 |
| 7B · gpu39 | F144 | 7,759 / 12,578 | 61.69% | 61.7% | −0.01 |
| 13B · gpu41 | Vanilla | 7,959 / 12,578 | 63.28% | 63.3% | −0.02 |
| 13B · gpu41 | F144 | 7,884 / 12,578 | 62.68% | 62.7% | −0.02 |

论文锚点取自 Fourier arXiv v3 第 10 页 Table 3，Vanilla 行来自论文转引。运行分数来自 gpu39 历史 7B 和 gpu41 本轮 13B。[论文 Table 3](https://arxiv.org/pdf/2508.06038v3#page=10) · [7B 校准记录](summaries/847ef2fd3bce1b38/calibration.csv) · [13B GQA 验收](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/gqa-acceptance.json)

OCRBench v1 test 使用原始 ID 50–99 和 300–499。两规模均比较各自原版的 576 个视觉 token 与官方 F144 发布系统的 144 个，转移方向以同规模原版为参照。

| OCRBench 子类 | 题数 | 规模 | Vanilla | F144 | F144 − Vanilla（pp） | 对→错 | 错→对 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Irregular Text Recognition | 50 | 7B · gpu39 | 38/50（76%） | 40/50（80%） | +4.0 | 2 | 4 |
| Irregular Text Recognition | 50 | 13B · gpu41 | 42/50（84%） | 42/50（84%） | 0.0 | 1 | 1 |
| Scene Text-centric VQA | 200 | 7B · gpu39 | 133/200（66.5%） | 117/200（58.5%） | −8.0 | 24 | 8 |
| Scene Text-centric VQA | 200 | 13B · gpu41 | 135/200（67.5%） | 119/200（59.5%） | −8.0 | 20 | 4 |

异形文字的净差由 7B 的 +4.0 pp 收至 13B 持平。13B 原版为 42/50，距满分仍有 8 题。本轮各有 1 题变对和变错，单题对应 2 pp。场景问答两规模均净少答对 16 题，13B 的改对和改错各比 7B 少 4 题。同在 gpu41 跑的 7B 对照复得两个子类的正确数和转移计数。按相同原始 ID 看，两个规模有 9 道场景题共同变错。结论限于这两套发布系统、两个题类及 576→144 预算。

[7B 转移表](summaries/847ef2fd3bce1b38/ocrbench-f144-strata.csv) · [gpu41 的 7B 复核](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/temporary-7b-ocrbench/review.json) · [13B OCRBench 逐题](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/ocrbench-ocrbench-paired.jsonl) · [代表例与验收](../E006-llava-13b-ocrbench/REPORT.md)

**OCRBench v1 全量补测。** 13B 的原版与 F144 为 **337→310 / 1,000**（−2.7 pp，49 道对→错、22 道错→对），7B 为 314→293 / 1,000（−2.1 pp）。13B 场景问答、文档问答和关键信息抽取分别净少答对 16、6、5 题，六个纯文字识别子类合计持平。13B 的全量统计由首轮 250 题与新增 750 题合并复算。[十类全量汇总](../E006-llava-13b-ocrbench/REPORT.md#ocrbench-v1-全量汇总) · [全量验收](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T185937Z-gpu41-ce1b099188ea4c19bf64124c059529e8/ocrbench-full-acceptance.json)

## 历史 gpu39 双卡记录与质量评测

gpu39 的五臂流水线完成质量与正式测速验收。阅读运行报告时保留 ScienceQA-IMG 论文口径差距，以及具体 RefCOCO 版本、任务与评分范围。从归档 manifest 可定位报告对应的运行根目录与协议指纹。

[GPU39 五臂可读报告](READABLE-REPORT-GPU39.md) · [历史 GPU39 运行记录](RUN-REPORT-GPU39.md) · [汇总](summaries/847ef2fd3bce1b38/REPORT.md) · [校准表](summaries/847ef2fd3bce1b38/calibration.csv) · [延迟指标](summaries/847ef2fd3bce1b38/efficiency.csv) · [源 manifest](summaries/847ef2fd3bce1b38/manifest.json)

[逐次运行记录](results/runs/) · [指标表](results/metrics.csv) · [验收](results/acceptance.json) · [证据位置与回读](results/README.md)
