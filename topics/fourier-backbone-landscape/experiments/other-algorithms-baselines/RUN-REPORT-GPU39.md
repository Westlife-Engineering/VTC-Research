# gpu39 四基线五库全量评测与固定卡对测速

2026-12-05 17:40 – 2026-12-06 05:13 · Tier 3 · **已完成**：GQA、ScienceQA-IMG、OCRBench、DocVQA val、RefCOCO val 六臂评测与六臂正式测速全部通过严格验收，2026-12-06 汇总交付。全部数字为 `local-measurement`，逐单元的命令、卡号、UUID 与路径在各单元的 `done.json`。未提交 Git。

## 1. 条件

- gpu39，RTX 2080 Ti 11 GiB，每进程双卡（`turing-pair`，16/16 层），FP16，LLM SDPA，CLIP eager，336×336 补边。未用到四卡加载，未为显存改过量化、精度、算子、分辨率、token 预算或解码。
- 入口 `baseline_entry.py`；lmms-eval `9a895c4424b71c65745cf260c6a6b25b25c3e428`，LLaVA `c121f0432da27facab705978f83c4ada465e46fd`，权重与源码 revision 见 `assets.py`。子脚本与短跑验收时逐字节相同。
- 六臂：Vanilla 576 token；Fourier F144、MQT-LLaVA、TokenPacker、VisionZip（120 dominant + 24 contextual）进入语言模型 144 token；CDPruner 投影后仍为 576，按提示文本剪到 144 后进入语言模型。
- 质量评测允许与其他用户共卡；测速的固定卡对上不允许他人进程。共卡只改变速度，见 §3。

## 2. 质量结果

每库六臂输入逐题配对（输入指纹相同），题数完整，原生 scorer 逐题重评分与记录值零不符，空答案为零。

### 总表

质量为百分数（OCRBench 为得分点数，满分 1000）；时间为毫秒，GPU 8/9 固定卡对上每条件 20 次预热加 100 次记录的均值。各库明细与逐题转移见下，测速全部条件见 §4。

| 臂 | 进入语言模型的 token | GQA | ScienceQA-IMG | OCRBench | DocVQA val | RefCOCO IoU / ACC@0.5 | 连续 prefill | 64-token 端到端 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 576 | 61.93 | 69.46 | 314 | 21.45 | 48.86 / 56.20 | 230.1 | 2400.0 |
| Fourier F144 | 144 | 61.69 | 68.91 | 293 | 17.40 | 51.88 / 64.45 | 100.5 | 2318.7 |
| MQT-LLaVA | 144 | 61.33 | 67.13 | 276 | 14.88 | 49.13 / 56.74 | 102.1 | 2278.9 |
| TokenPacker | 144 | 62.09 | 70.55 | 304 | 18.32 | 49.94 / 59.48 | 100.8 | 2267.5 |
| VisionZip | 144（120 + 24） | 58.02 | 69.01 | 304 | 18.85 | 19.37 / 4.80 | 100.8 | 2318.6 |
| CDPruner | 144（投影后 576 剪到 144） | 60.12 | 68.77 | 290 | 19.45 | 20.92 / 4.78 | 139.7 | 2298.0 |

Vanilla 与 F144 的 RefCOCO 为上一轮独占运行的锚点，其余均为本轮结果。GQA、ScienceQA-IMG、OCRBench、DocVQA val 六臂同入口同口径；压缩臂的端到端时间差异主要来自 prefill，64-token 段各臂都在 2.27–2.40 秒。

### GQA test-dev balanced（12,578 题，exact_match）

| 臂 | 正确数 | 准确率 | 相对 Vanilla | 对→错 / 错→对 | 卡 |
| --- | ---: | ---: | ---: | ---: | --- |
| Vanilla（576） | 7,790 | 61.9335% | — | — | 5, 6 |
| Fourier F144 | 7,759 | 61.6871% | −0.2465 pp | 762 / 731 | 8, 9 |
| MQT-LLaVA | 7,714 | 61.3293% | −0.6042 pp | 858 / 782 | 2, 3 |
| TokenPacker | 7,810 | 62.0925% | +0.1590 pp | 585 / 605 | 0, 7 |
| VisionZip | 7,298 | 58.0219% | −3.9116 pp | 976 / 484 | 8, 9 |
| CDPruner | 7,562 | 60.1208% | −1.8127 pp | 662 / 434 | 8, 9 |

计划给出的论文 Vanilla 参照：MQT 与 TokenPacker 62.0%，VisionZip 与 CDPruner 61.9%（本机 61.9335%）。VisionZip 的大幅下降与论文自身一致：arXiv:2412.04467v2 Table 1 在 LLaVA-1.5-7B 上报告保留 128 token 时 GQA 57.6、192 token 时 59.3、Vanilla 61.9，论文没有 144 token 的行；本地 120+24 的拆分见 `baseline_entry.py:53`。

### ScienceQA-IMG test（2,017 题，exact_match）

| 臂 | 正确数 | 准确率 | 相对 Vanilla | 对→错 / 错→对 | 卡 |
| --- | ---: | ---: | ---: | ---: | --- |
| Vanilla | 1,401 | 69.4596% | — | — | 4, 1 |
| Fourier F144 | 1,390 | 68.9142% | −0.5454 pp | 135 / 124 | 6, 5 |
| MQT-LLaVA | 1,354 | 67.1294% | −2.3302 pp | 166 / 119 | 1, 4 |
| TokenPacker | 1,423 | 70.5503% | +1.0907 pp | 111 / 133 | 4, 1 |
| VisionZip | 1,392 | 69.0134% | −0.4462 pp | 67 / 58 | 1, 4 |
| CDPruner | 1,387 | 68.7655% | −0.6941 pp | 87 / 73 | 5, 6 |

计划给出的论文 Vanilla 参照：VisionZip 与 CDPruner 69.5%，MQT 66.8%（本机高 2.66 pp，沿用上一轮的提示格式诊断，历史 CQM-A 同卡对照 64.90% 单列），TokenPacker 缺该项。

### OCRBench（1,000 题，ocrbench_accuracy）

| 臂 | 得分（/1000） | 相对 Vanilla | 对→错 / 错→对 | 卡 |
| --- | ---: | ---: | ---: | --- |
| Vanilla | 314 | — | — | 0, 7 |
| Fourier F144 | 293 | −21 | 46 / 25 | 4, 1 |
| MQT-LLaVA | 276 | −38 | 60 / 22 | 0, 7 |
| TokenPacker | 304 | −10 | 33 / 23 | 0, 7 |
| VisionZip | 304 | −10 | 28 / 18 | 0, 7 |
| CDPruner | 290 | −24 | 42 / 18 | 5, 6 |

### DocVQA val（5,349 题，ANLS）

| 臂 | ANLS | 相对 Vanilla | 满分→非满分 / 非满分→满分 | 卡 |
| --- | ---: | ---: | ---: | --- |
| Vanilla | 21.4467% | — | — | 2, 3 |
| Fourier F144 | 17.3950% | −4.0518 pp | 192 / 87 | 0, 1 |
| MQT-LLaVA | 14.8804% | −6.5664 pp | 253 / 81 | 4, 1 |
| TokenPacker | 18.3177% | −3.1290 pp | 164 / 90 | 2, 3 |
| VisionZip | 18.8465% | −2.6002 pp | 141 / 35 | 1, 4 |
| CDPruner | 19.4486% | −1.9982 pp | 121 / 45 | 2, 3 |

六个臂输入配对一致，无空回答，原生重评分与逐题记录一致（`acceptance/docvqa.json`）。F144 与上一轮独占运行的 17.3950% 逐题相同。绝对水平比部分公开报告低约 6 pp，原因见 §7 的口径核对。

### RefCOCO val（25,080 条表达式 × 36 分块）

四新臂各 36 个分块在 2026-12-06 05:13 验收；Vanilla 与 F144 沿用 `~/vtc-runs/fourier-llava/refcoco-val-v1/` 上一轮独占运行的已验收锚点，本轮用同一原生 scorer 复核。七个指标均为百分数，按表达式数加权聚合。

| 臂 | IoU | ACC@0.1 | ACC@0.3 | ACC@0.5 | ACC@0.7 | ACC@0.9 | Center_ACC | ACC@0.5 对→错 / 错→对 | 卡 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Vanilla | 48.8605 | 93.7121 | 83.4410 | 56.2002 | 10.3907 | 0.3270 | 88.5845 | — | 0/2、7/8 |
| Fourier F144 | 51.8824 | 93.9952 | 85.3070 | 64.4537 | 14.5654 | 0.5702 | 90.0718 | 1,666 / 3,736 | 1/5 |
| MQT-LLaVA | 49.1274 | 93.6005 | 83.2895 | 56.7424 | 11.2081 | 0.1794 | 88.4290 | 2,648 / 2,784 | 0/1、5/6、7/8、8/9 |
| TokenPacker | 49.9430 | 93.9713 | 84.1866 | 59.4777 | 11.6427 | 0.3429 | 89.2624 | 2,017 / 2,839 | 0/1、0/7、2/3、4/9、5/6、7/8、8/9 |
| VisionZip | 19.3655 | 62.1411 | 27.4123 | 4.8046 | 0.7695 | 0.0997 | 49.3022 | 13,177 / 287 | 0/7、2/3、4/9、5/6、8/9 |
| CDPruner | 20.9211 | 66.7943 | 31.2121 | 4.7807 | 0.4904 | 0.0758 | 50.6539 | 13,238 / 342 | 0/1、2/3 |

相对 Vanilla 的 IoU：F144 +3.0219 pp，MQT +0.2669 pp，TokenPacker +1.0825 pp，VisionZip −29.4950 pp，CDPruner −27.9394 pp。同块六臂输入指纹相同，无空回答；预测为 `[0, 0, 0, 0]` 的条数：MQT 6、CDPruner 1、Vanilla 2、F144 2，其余为 0。证据 `acceptance/refcoco/refcoco.json`，汇总 `paired-summary.json`。

计划里的论文 Vanilla 参照只含 GQA 与 ScienceQA-IMG，RefCOCO 本轮未与四篇论文的数字对账。

**VisionZip 与 CDPruner 在指代定位上接近失效。** 两臂 ACC@0.5 约 4.8%，约为 Vanilla 的十二分之一；Vanilla 答对的 14,095 条里分别有 13,177 和 13,238 条变错。两臂的接入按固定版本的官方机制执行并已复核：VisionZip 走官方 `CLIPVisionTower_VisionZip.forward`，主导 token 按原空间顺序保留，24 个上下文 token 并在其后；CDPruner 选择后按索引排序。没有发现接入层面的异常：两臂所用底座的 Vanilla 行与两篇论文一致（GQA 61.9、ScienceQA-IMG 69.5），VisionZip 在 GQA 上的降幅与其论文 Table 1 的趋势一致；各论文报告的压缩后分数没有逐项对账。

对分块 000（738 条）与 017（440 条）的预测框做的形态统计（归一化坐标）：

| 臂 | 预测宽 × 高（000 / 017） | 真值宽 × 高 | 中心横向误差 | 中心纵向误差 |
| --- | --- | --- | ---: | ---: |
| Vanilla | 0.343 × 0.427 / 0.345 × 0.440 | 0.364 × 0.549 / 0.360 × 0.549 | 0.058 / 0.060 | 0.051 / 0.051 |
| Fourier F144 | 0.332 × 0.413 / 0.328 × 0.424 | 同上 | 0.048 / 0.047 | 0.047 / 0.043 |
| MQT-LLaVA | 0.336 × 0.427 / 0.341 × 0.435 | 同上 | 0.059 / 0.054 | 0.051 / 0.051 |
| TokenPacker | 0.336 × 0.420 / 0.341 × 0.432 | 同上 | 0.056 / 0.056 | 0.048 / 0.050 |
| VisionZip | 0.437 × 0.326 / 0.455 × 0.328 | 同上 | 0.142 / 0.133 | 0.210 / 0.205 |
| CDPruner | 0.488 × 0.338 / 0.503 × 0.341 | 同上 | 0.126 / 0.122 | 0.204 / 0.200 |

两臂的预测框系统性偏宽偏矮，纵向中心误差约为其余四臂的四倍，即纵向的位置映射失真最重。一个与现象相符但未经消融验证的解释（`workspace-inference`）：这两臂不训练、直接从 LLaVA-1.5 的 576 个网格 token 里挑出约四分之一送入语言模型，规则网格被打散；MQT、TokenPacker 与 F144 都是训练过的 144 token 重采样器，输出仍是规则网格。两篇论文的 arXiv 全文没有 RefCOCO 或 grounding 类评测（`primary-paper`：VisionZip arXiv:2412.04467v2；CDPruner 即《Beyond Attention or Similarity: Maximizing Conditional Diversity for Token Pruning in MLLMs》arXiv:2506.10967v2；2026-12-06 读取 HTML 版并检索 “RefCOCO”“grounding”），这个失效没有可对比的公开数字。

## 3. 锚点对账

新旧两轮的 Vanilla 与 F144 按 doc_id 逐题比较目标、题面、过滤后回答、逐题得分以及 trace 的提示/掩码/像素/RGB/prefill 指纹。

| 数据集 | 对账条数 | 回答相同 | 得分变化 | trace 差异 | 本轮卡 |
| --- | ---: | ---: | ---: | ---: | --- |
| GQA（Vanilla、F144） | 25,156 | 25,156 | 0 | 无 | 5/6、8/9 |
| ScienceQA-IMG（Vanilla、F144） | 4,034 | 4,034 | 0 | 无 | 4/1、6/5 |
| OCRBench（Vanilla、F144） | 2,000 | 2,000 | 0 | 无 | 0/7、4/1 |
| DocVQA val（Vanilla、F144） | 10,698 | 10,698 | 0 | 无 | 2/3、0/1 |

合计 41,888 条零差异。新一轮的这些单元多数时间与其他用户共卡，上一轮使用无他人进程的卡，因此共卡不改变回答与得分。在跑单元另用 `audit/inflight.py` 逐题比对输入指纹与实际视觉长度，历次检查全部一致。

## 4. 固定卡对正式测速

有序卡对 GPU 8/9（`GPU-941193d1-909b-7339-6070-1760322ddbee`、`GPU-5884d538-1597-aa95-e2c8-70212d85d9ce`），六臂串行，DocVQA 第 56438 页，每臂每条件 20 次预热加 100 次记录，2026-12-05 22:20–23:02。每臂窗口内固定卡对上只有本用户的一个计时进程，无外来进程。单位 ms，均值 ± 标准差。

| 臂 | token | 连续 prefill | 1-token 端到端 | 16-token 端到端 | 64-token 端到端 | 加速比 prefill / 1 / 16 / 64 | 双卡峰值 allocated |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Vanilla | 576 | 230.1 ± 0.9 | 268.8 ± 1.5 | 778.4 ± 6.8 | 2400.0 ± 21.7 | 1.00 / 1.00 / 1.00 / 1.00 | 7739 / 6566 MiB |
| Fourier F144 | 144 | 100.5 ± 2.8 | 136.6 ± 2.9 | 657.3 ± 6.0 | 2318.7 ± 25.0 | 2.29 / 1.97 / 1.18 / 1.04 | 7473 / 6352 MiB |
| MQT-LLaVA | 144 | 102.1 ± 1.7 | 138.3 ± 2.0 | 646.8 ± 6.9 | 2278.9 ± 25.2 | 2.25 / 1.94 / 1.20 / 1.05 | 7450 / 6352 MiB |
| TokenPacker | 144 | 100.8 ± 3.1 | 136.5 ± 2.9 | 643.0 ± 12.0 | 2267.5 ± 37.2 | 2.28 / 1.97 / 1.21 / 1.06 | 7505 / 6352 MiB |
| VisionZip | 144 | 100.8 ± 2.3 | 137.4 ± 1.9 | 655.4 ± 2.8 | 2318.6 ± 8.2 | 2.28 / 1.96 / 1.19 / 1.04 | 7641 / 6352 MiB |
| CDPruner | 144 | 139.7 ± 0.8 | 176.5 ± 1.3 | 674.9 ± 3.5 | 2298.0 ± 10.8 | 1.65 / 1.52 / 1.15 / 1.04 | 7953 / 6352 MiB |

连续 prefill 从视觉塔到首 logits，端到端为无插桩的整段请求，Vanilla prefill 长度 637，其余 205。各臂 64-token 段的每 token 时间为 33.7–34.6 ms，压缩臂的端到端收益几乎全部来自 prefill。CDPruner 的 prefill 比其余 144-token 臂多约 39 ms，来自请求路径上的 CLIP 文本塔与 DPP 选择。上一轮同页（GPU 0/4，分段计时口径）Vanilla 与 F144 的连续 prefill 为 228.5 与 102.1 ms，64-token 端到端为 2518.3 与 2385.8 ms。

测速条件与留证：

- 计时进程钉在 GPU 所在的 NUMA 节点 0（CPU 0–11），本轮其余进程在节点 1，基准单元原地暂停。采样显示计时主线程 99.9%–100% 的时间在节点 0，同一物理核上无忙线程，两张卡频率中位数 1830/1800 MHz。
- 21:35–22:19 的首个会话（`formal-profile-unpinned/`）固定卡对同样无他人进程，但解码段在约 34–36 与 44–46 ms/token 两个档位间切换，各臂落档不同，不作正式结果；成因未单独证实，详见[实验计划](EXPERIMENT-PLAN.md)。
- 原始记录：各臂 `profile.json`（400 条/臂，含逐条时间、生成 token、双卡 allocated/reserved）；验收 `acceptance/formal-profile/profile.json`、`placement.json`；独占性 `telemetry.jsonl`、`timing-sampler.jsonl`。

## 5. 实际资源使用与变更记录

- **GPU 分配**：每单元两张 2080 Ti，调度器每 5 秒按空闲显存重新配对，实际卡对见上表与各 `done.json`。10 张卡最多同时 5 个单元。遥测下的单元峰值：首卡 Vanilla 最高 9,300 MiB、CDPruner 最高 9,472 MiB，其余四臂不超过 9,004 MiB；次卡不超过 7,812 MiB。
- **速度**：五对卡同时跑时，每个单元的主线程占满一个 CPU 核，GPU 利用率 35–40%，RefCOCO 每块约 11–13 分钟，五对卡同时跑时整机每小时约 23 块（01:45–05:13 共 81 块）。主机负载只有 5/48，无磁盘读写；已确认与 CPU 调速器和核间争用无关，是每个单元在双 2080 Ti 上的串行主机开销。
- **模型切分**：16/16 层双卡，未变动。MQT 的 query_abstractor 与投影层在逻辑卡 0。
- **调度器 `run.py` 的变更**（不参与续跑签名，已验收单元的签名不受影响）：
  1. 运行期磁盘下限 30 → 5 GiB（用户 18:10 决定）；`assets.py` 的下载前检查未动。
  2. 续跑签名不再含调度器自身，旧格式签名仍可续用。
  3. 质量单元可落在带其他用户单个作业的卡上（两卡各须空闲 ≥ 9,050 MiB），CDPruner 首卡须空闲 ≥ 9,900 MiB；测速单元只接受无他人进程的卡（用户 18:05 决定）。
  4. 加载前显存自检失败的单元自动排到队尾重跑，每单元至多 3 次。
  5. 单元结束后先在仍持锁的同一卡对上启动下一个单元再放锁，消除约 2 秒的锁缺口。
  - 验证：仓外 `launch/test_pairing.py`（含 4,000 组随机输入）与 `launch/test_handoff.py`（假卡与假单元四项回归，含抢锁对手线程）全部通过。
- **新增验收脚本**（`audit/`，不参与签名）：`audit_quality.py`、`audit_refcoco.py`、`audit_profile.py`、`inflight.py`、`cotenancy.py`。调度与测速辅助在仓外 `~/vtc-runs/other-algorithms-baselines/launch/`。
- **启动命令**（各 dispatcher 独立 `--output`）：

```bash
"$py" -B -u run.py quality --tasks gqa          --arms vanilla f144 mqt tokenpacker visionzip cdpruner --parallel 5 --wait-minutes 240 --timeout-minutes 1440 --output "$out/full-gqa"
"$py" -B -u run.py quality --tasks scienceqa_img --arms vanilla f144 mqt tokenpacker visionzip cdpruner --parallel 2 --wait-minutes 720 --timeout-minutes 2160 --output "$out/full-scienceqa"
"$py" -B -u run.py quality --tasks ocrbench      --arms vanilla f144 mqt tokenpacker visionzip cdpruner --parallel 2 --wait-minutes 720 --timeout-minutes 2880 --output "$out/full-ocrbench"
"$py" -B -u run.py quality --tasks docvqa_val    --arms vanilla f144 mqt tokenpacker visionzip cdpruner --parallel 2 --wait-minutes 720 --timeout-minutes 4320 --output "$out/full-docvqa"
"$py" -B -u run.py refcoco --arms mqt tokenpacker visionzip cdpruner --parallel 4 --wait-minutes 720 --timeout-minutes 7200 --output "$out/full-refcoco"
"$py" -B -u run.py profile --arms vanilla f144 mqt tokenpacker visionzip cdpruner --gpus 8 9 --parallel 1 --repeats 100 --wait-minutes 60 --timeout-minutes 300 --output "$out/formal-profile"
"$py" -B -u run.py refcoco --arms cdpruner --chunks 018 019 … 035 --gpus 0 1 --parallel 1 --wait-minutes 720 --timeout-minutes 7200 --output "$out/full-refcoco-b"
```

- **RefCOCO 的第二个 dispatcher**（2026-12-06 00:14:18 启动，tmux `oab-refcoco-b`）：DocVQA 跑完后 GPU 0/1 空闲，而主队列每个臂同一时间只跑一个单元，CDPruner 每块约 13 分钟，单流要到 07:15 前后。第二个 dispatcher 接走 `cdpruner/refcoco-018` 至 `035` 共 18 块，只允许使用 GPU 0/1，输出在 `full-refcoco-b/`。两个 dispatcher 共用同一组卡锁（`.gpu-locks/`），代码、单元协议与续跑签名不变。`audit_refcoco.py --root` 自此可列多个目录，同一分块在两个目录都被验收会报错。
- **RefCOCO 主队列排空与尾段拆分**（2026-12-06 03:14–03:28）：主队列每个臂仍是单流，按实测每块约 13 分钟，VisionZip 要到 06:25 前后；其 CDPruner 流跑完 017 后还会去跑 018，与第二个 dispatcher 重复。03:13:59 在 GPU 2–9 放占位进程（各约 180 MiB 的 CUDA 上下文），主队列不再派发新块；在跑的 MQT/024、CDPruner/017、VisionZip/021 跑完并通过校验后，03:25:22 用 SIGINT 停止主 dispatcher（退出码 130），并终止其 supervisor，避免按旧队列重启。随后清掉占位进程，按剩余分块另起四个 dispatcher，各占一对卡：

```bash
"$py" -B -u run.py refcoco --arms visionzip    --chunks 022 … 027 --parallel 1 --wait-minutes 240 --timeout-minutes 600 --output "$out/full-refcoco-t2"
"$py" -B -u run.py refcoco --arms visionzip    --chunks 028 … 033 --parallel 1 --wait-minutes 240 --timeout-minutes 600 --output "$out/full-refcoco-t3"
"$py" -B -u run.py refcoco --arms mqt          --chunks 025 … 032 --parallel 1 --wait-minutes 240 --timeout-minutes 600 --output "$out/full-refcoco-t1"
"$py" -B -u run.py refcoco --arms tokenpacker  --chunks 024 … 031 --parallel 1 --wait-minutes 240 --timeout-minutes 600 --output "$out/full-refcoco-t7"
"$py" -B -u run.py refcoco --arms mqt          --chunks 033 034 035 --parallel 1 --wait-minutes 240 --timeout-minutes 600 --output "$out/full-refcoco-t4"
"$py" -B -u run.py refcoco --arms tokenpacker  --chunks 032 033 --parallel 1 --wait-minutes 240 --timeout-minutes 600 --output "$out/full-refcoco-t5"
"$py" -B -u run.py refcoco --arms tokenpacker visionzip --chunks 034 035 --parallel 2 --wait-minutes 240 --timeout-minutes 600 --output "$out/full-refcoco-t6"
```

  后三条在 GPU 0/1 上的 CDPruner dispatcher（04:04:46 正常退出）和两条 VisionZip 流结束后陆续启动，接最后的分块。每个 dispatcher 的分块列表只作用于自己的臂，除 TokenPacker 与 VisionZip 共用的 034、035。调度与占位脚本在仓外 `launch/drain_dispatcher.sh`、`resplit_plan.py`、`tail_stage.sh`。

## 6. 产物与日志

根目录 `~/vtc-runs/other-algorithms-baselines/`：`full-gqa/`、`full-scienceqa/`、`full-ocrbench/`、`full-docvqa/`、`formal-profile/`、`formal-profile-unpinned/`，各含 `dispatcher.log` 与逐单元的时间戳 attempt 目录（`started.json`、`done.json`、`run.log`、`trace.jsonl`、原生 samples/results）。验收记录在 `acceptance/`（GQA、ScienceQA-IMG、OCRBench、DocVQA 各自的六臂对账与锚点记录，`refcoco/refcoco.json`，`formal-profile/`，`cotenancy.json`），整机遥测在 `telemetry.jsonl`（2026-12-05 17:46 至 2026-12-06 05:20，每 5 秒一帧），汇总在 `paired-summary.json`（GQA、ScienceQA-IMG、OCRBench、DocVQA val 各六臂，RefCOCO 四新臂各 36 块，共 40 个比较组，输入签名无不匹配）；RefCOCO 的 Vanilla 与 F144 锚点由 `audit_refcoco.py` 与四新臂一并核对。调度辅助脚本在仓外 `launch/`。RefCOCO 的 144 个分块分布在 `full-refcoco/`（89 块）、`full-refcoco-b/`（18 块）与 `full-refcoco-t1/` 至 `full-refcoco-t7/`（共 37 块）九个目录。

## 7. 异常、未对账项与缺项

- **启动期显存自检失败并重排**：配对后十几秒内其他用户的第二个作业落到卡上，单元在加载前被自己的 9,000 MiB 底线拦下，不加载模型、不计入结果，自动排到队尾重跑。截至 22:00 共 4 次：RefCOCO visionzip/000 与 001、OCRBench tokenpacker、DocVQA f144。这四个单元后来都已重跑通过。ScienceQA-IMG 早期同类失败的两个单元也已重跑通过。
- **调度器重启**：RefCOCO 调度器于 2026-12-05 20:50:41 由执行方重启以加载共卡规则，在跑的 mqt/001 作废重跑（约 18 分钟）。其余重启均在无在跑单元时进行。2026-12-06 03:25:22 主 RefCOCO 调度器在排空后由执行方以 SIGINT 停止（退出码 130），03:27:48 第一个尾段 dispatcher 同样以 SIGINT 停止（见下一条）。
- **测速卡对被接走一次**：Vanilla 首个测速臂通过后，卡锁在校验结果的约 2 秒内被 RefCOCO 调度器接手，约 14 分钟后重新交接；调度器已修复。
- **尾段启动时重复启动了一个已验收分块**：2026-12-06 03:26:47 第一个尾段 dispatcher 以 MQT、TokenPacker 两臂共用同一份分块列表（从 024 起，因 TokenPacker 还缺 024）启动，调度器的续跑只认自己 `--output` 下的记录，于是把主目录里已验收的 MQT/024 重跑。约 1 分钟后（03:27:48）被发现，立即 SIGINT 停止（退出码 130），两单元均未产出结果；改为两个单臂 dispatcher（MQT 025–032、TokenPacker 024–031）重新启动。被中止的 attempt 目录留在 `full-refcoco-t1/` 下，没有 `done.json`，不计入结果。之后各臂在全部运行目录中无重复验收。
- **首个测速会话的解码档位切换**：见 §4，不作正式结果。
- **共卡**：其他用户在每张卡常驻一个约 1 GiB 作业，另有每卡约 1.25 GiB 的多卡游走作业，21:45–21:50 曾占满 GPU 0–7，此后再无外来 GPU 进程，直至本轮结束。各单元共卡时长由 `cotenancy.py` 统计，留档于 `acceptance/cotenancy.json`：24 个质量单元里 6 个全程无他人进程，其余 18 个共卡时长占比 1.9%–97.7%；RefCOCO 四新臂按常驻分钟加权的外来进程占比为 MQT 5.1%、TokenPacker 1.1%、VisionZip 1.0%、CDPruner 0%。
- **DocVQA val 的绝对水平：本机口径已核实，偏低的差距来自 lmms-eval 的旧版计分 bug。**
  - lmms-eval [issue #363](https://github.com/EvolvingLMMs-Lab/lmms-eval/issues/363)（2024-10-27 提出，2026-02-08 因长期无活动关闭，2026-12-05 经 GitHub API 读取）：目标为列表的数据集把指标按每个参考答案各调用一次，只要任一参考得分就记 1.0。维护者在 2024-11-01 的评论中确认 docvqa、infovqa 因此被高估，例中 LLaVA-OneVision 在 docvqa_val 上报 0.8，实际应为 0.764。
  - 固定版本 `9a895c44…` 不受影响：`lmms_eval/api/task.py` 对 `anls` 单独把完整参考列表传给指标（按参考逐个调用再二值化只对其他指标生效）；`lmms_eval/api/metrics.py:298` 的 `anls` 取各参考中最好的相似度，低于 0.5 记 0。
  - `audit/anls_check.py` 的核对：六个已验收臂的逐题分里有 739–988 条取 0.5、0.67、0.75 等中间值，没有被二值化；按固定定义独立重算，每臂只有 2–3 题与记录值有微小差异（固定实现对含连续空白的答案用原始串长度作分母）。
  - 同一批预测若按旧 bug 的逻辑计分（任一参考达到 0.5 相似度即记 1），Vanilla 得 27.99%，F144 23.13%，MQT 20.13%，TokenPacker 24.27%，VisionZip 25.31%，CDPruner 25.99%，分别比正确值高 6.54、5.73、5.25、5.95、6.47、6.54 pp。用修复前的 lmms-eval 得到的公开 DocVQA 分数因此可能比同口径复算高约 6 pp；具体哪篇论文用了哪一版本没有逐篇核对。
  - 用户在 2026-12-05 确认此前已核过本机口径正确。
- **ScienceQA-IMG 的 Vanilla 比 MQT 论文的参照高 2.66 pp**（本机 69.4596%，论文 66.8%）：沿用上一轮的提示格式诊断，历史 CQM-A 同卡对照 64.90% 单列，本轮未重做。
- **缺项**：无。计划内的五库六臂评测与六臂正式测速全部完成并验收。
- **未做的事**：OCRBench、DocVQA val、RefCOCO val 未与四篇论文的数字对账（计划只要求 GQA 与 ScienceQA-IMG 的论文 Vanilla 行）；VisionZip 与 CDPruner 在 RefCOCO 上失效的成因只有框形态统计这一条线索，没有做消融；分段计时细目与全链路 FLOPs 未实现。
