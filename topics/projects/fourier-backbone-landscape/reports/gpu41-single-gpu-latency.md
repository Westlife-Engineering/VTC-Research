# 单卡 RTX 3090 上，视觉 token 压缩省了哪段时间？

2026-12-09 · 本机数字均为 `local-measurement`。E002、E003 各用一张 RTX 3090，固定 LLaVA-1.5-7B、FP16、SDPA、batch 1，以及同一张 DocVQA 页面（题号 56438，补边至 336×336）。首 token 耗时用生成 1 个 token 的完整请求近似。每组合预热 20 次、正式测量 100 次，66 个组合均已从逐次记录复核。重复测量反映这张页面的波动。[实验口径与验收](../history/plans/GPU41-SINGLE-GPU-LATENCY-PLAN.md)

## Fourier 压到 64 以后，再压到 36 还值吗？

| 进入 LLM 的视觉 token | 首 token 均值（ms） | 生成 64 token 均值（ms） | DocVQA ANLS ×100 | OCRBench / 1000 |
| ---: | ---: | ---: | ---: | ---: |
| 576（原版） | 197.81 | 2034.00 | 21.45 | 314 |
| 64 | 92.77 | 1920.27 | 15.06 | 280 |
| 36 | 89.12 | 1919.48 | 13.51 | 266 |

从 576 压到 36，首 token 快了 **2.22 倍**，整段生成只快 **1.06 倍**。压缩主要省在 LLM 开口前读输入的阶段（prefill），从 145.71 降到 34.73 ms。随后生成的 63 个 token，每个仍要约 29 ms。只比较 F64 和 F36，F36 的首 token 再省 3.65 ms，整段均值只省 0.79 ms，中位数还略慢。结合独立全量评测中两个文字任务的分数，**在这两档之间，F64 更适合兼顾文档质量与长回答延迟**（`workspace-inference`）。[E002 完整五档延迟](../experiments/E002-llava-fourier-budget-sweep/REPORT.md) · [全量质量结果](../experiments/E002-llava-fourier-budget-sweep/summaries/847ef2fd3bce1b38/REPORT.md)

## 同为 144 个视觉 token，为什么有的方法仍然慢？

五种方法都让 LLM 读 **205 个位置**。其中 144 个来自图片，61 个来自本题的文字和格式，包括系统说明、问题、简答指令和对话标记。因此同一底座读完输入的耗时很接近，五种方法的 prefill 中位数为 **64.06–64.83 ms**。方法的差异主要出现在准备这 144 个视觉 token 时：Fourier 的压缩段用 **1.61 ms**，CDPruner 还要编码问题、计算图文相关性并逐个选点，合计 **42.14 ms**。这解释了两者首 token 均值 **117.36 对 170.02 ms** 的大部分差距。Fourier、MQT、TokenPacker、VisionZip 四者集中在 **117–122 ms**，按几毫秒的差别给它们排名依据不足。[E003 六臂主表与分段记录](../experiments/E003-llava-baseline-comparison/REPORT.md) · [CDPruner 本机计时路径](../experiments/E003-llava-baseline-comparison/operators.py)

## 与论文怎样对照？

- **同方法看预算。** Fourier Compressor 在 A100 40 GB 上从 576 压到 36，首 token 从 84.4 降到 58.1 ms，其中 64→36 仅再省 0.6 ms。两台机器都出现了最后一档收益变小的趋势。作者开源实现先跑完整视觉塔，再压缩特征并送入 LLM。（`primary-paper`，ECCV 2026，作者稿 v3 第 11 页图 5。）[论文](https://arxiv.org/pdf/2508.06038v3#page=11) · [固定提交的 encode_images](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/llava/monkey_patch.py#L21-L25)
- **同硬件看输出长度。** 独立研究 *Measured Once* 也在 RTX 3090、LLaVA-1.5-7B 上实测：VisionZip 从 576 压到 64，固定生成 32 个 token，整段耗时下降 7.8%。它使用 NF4 权重与 POPE 样本，可参照的是长回答摊薄首 token 收益的现象。TokenPacker 原论文则报告单 A100 的模型吞吐从 4.9 提高到 24.9 token/s；这个指标不能直接换算成本机单请求的首 token 加速比。（`primary-paper`。）[Measured Once，2026 预印本 v1 第 4 页表 2](https://arxiv.org/pdf/2612.01766v1#page=4) · [TokenPacker，IJCV 2025，作者稿 v4 第 8 页表 3](https://arxiv.org/pdf/2407.02392v4#page=8)
