# gpu41 Bifocal 与 S²Prune 单卡延迟补测

2026-12-09（Asia/Shanghai）· Tier 3 · RTX 3090

原正式矩阵的 81 项维持验收。最终核查替换了 S²Prune SDPA 两档的计时和 Bifocal 单算子墙钟。受影响的旧记录留在结构化结果中供对照。[汇总及证据哈希](RESULTS-GPU41-LATENCY.json)

## 多题对照

每档测 100 道题，另用前 10 道题预热。正式计时题覆盖 TextVQA 62 张图、POPE 18 张图。每格依次列均值、中位数、P90，单位为毫秒。加速比取 dense 均值除以该档均值。

### Bifocal

| 预算 | Prefill | TTFT | Prefill 加速 | TTFT 加速 | 单 token 样本分 |
| --- | --- | --- | --- | --- | --- |
| 576 | 165.05 / 160.55 / 183.17 | 197.64 / 192.59 / 215.07 | 1.00× | 1.00× | 13.4% |
| 128 | 65.45 / 65.40 / 65.75 | 110.21 / 109.95 / 111.10 | 2.52× | 1.79× | 13.7% |
| 192 | 84.16 / 84.10 / 84.40 | 136.39 / 136.03 / 137.50 | 1.96× | 1.45× | 13.4% |
| 64 | 48.45 / 48.46 / 48.74 | 87.07 / 86.72 / 87.95 | 3.41× | 2.27× | 15.3% |

### S²Prune

| 预算 | Prefill | TTFT | Prefill 加速 | TTFT 加速 | 单 token 样本分 |
| --- | --- | --- | --- | --- | --- |
| 576 | 156.99 / 157.50 / 157.97 | 470.94 / 470.76 / 473.81 | 1.00× | 1.00× | 87.0% |
| 64 | 47.44 / 47.42 / 47.84 | 356.78 / 356.53 / 359.03 | 3.31× | 1.32× | 83.0% |
| 192 | 94.53 / 94.49 / 94.93 | 404.60 / 404.23 / 406.69 | 1.66× | 1.16× | 86.0% |
| 128 | 74.76 / 74.73 / 75.27 | 385.35 / 384.91 / 388.17 | 2.10× | 1.22× | 82.0% |
| 32 | 47.19 / 47.19 / 47.70 | 358.05 / 357.84 / 359.45 | 3.33× | 1.32× | 75.0% |


## 固定输入

每项 100 次，表中为中位数，单位为毫秒。Continuous 从视觉塔入口计至首 logits。Clean 含预处理，1 token 对应近似 TTFT。TPOT 取插桩的后续 N−1 次缓存解码。

| 方法 | 预算 | Continuous | Clean 1 | Clean 16 | Clean 64 | TPOT 16 | TPOT 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bifocal | 576 | 177.17 | 193.23 | 541.94 | 1658.02 | 23.24 | 23.32 |
| Bifocal | 128 | 92.52 | 110.04 | 465.38 | 1610.44 | 23.73 | 23.90 |
| Bifocal | 192 | 117.79 | 135.48 | 495.44 | 1645.38 | 24.02 | 23.99 |
| Bifocal | 64 | 69.02 | 86.03 | 447.70 | 1602.33 | 24.06 | 24.04 |
| S²Prune | 576 | 445.89 | 474.82 | 909.18 | 2303.68 | 28.94 | 29.00 |
| S²Prune | 64 | 328.32 | 357.25 | 789.15 | 2143.65 | 28.86 | 28.54 |
| S²Prune | 192 | 376.53 | 404.93 | 834.36 | 2244.77 | 28.65 | 28.62 |
| S²Prune | 128 | 354.43 | 383.00 | 805.12 | 2152.10 | 28.10 | 28.13 |
| S²Prune | 32 | 327.22 | 356.07 | 782.29 | 2145.86 | 28.44 | 28.42 |

### 首 token 分段

各项单独取中位数。逐次分段求和与同次插桩墙钟对账。S²Prune 的 Layer 0 后剪枝属于 Prefill 总计，Bifocal 的一级选点在 Prefill 之前，二级剪枝属于 Prefill。

#### Bifocal

| 预算 | 预处理 | 视觉塔 | 一级选点或 Layer 0 后剪枝 | 投影 | Prefill 总计 | Prefill 内二级剪枝 | 词表投影 | 余量 | 插桩墙钟 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 576 | 15.45 | 10.61 | 0.00 | 0.59 | 161.55 | 0.00 | 2.96 | 2.67 | 193.89 |
| 128 | 17.13 | 12.06 | 12.34 | 0.33 | 65.56 | 0.80 | 0.63 | 2.74 | 110.96 |
| 192 | 17.46 | 12.24 | 18.67 | 0.33 | 84.19 | 0.80 | 0.63 | 2.74 | 136.37 |
| 64 | 17.00 | 12.19 | 5.78 | 0.21 | 48.56 | 0.79 | 0.62 | 2.73 | 87.21 |

#### S²Prune

| 预算 | 预处理 | 视觉塔 | 一级选点或 Layer 0 后剪枝 | 投影 | Prefill 总计 | Prefill 内二级剪枝 | 词表投影 | 余量 | 插桩墙钟 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 576 | 28.53 | 277.33 | 0.00 | 1.25 | 158.03 | 0.00 | 9.47 | 0.57 | 475.38 |
| 64 | 28.37 | 277.86 | 8.70 | 1.26 | 47.30 | 0.00 | 2.07 | 0.57 | 357.36 |
| 192 | 28.04 | 277.17 | 20.25 | 1.26 | 94.58 | 0.00 | 3.79 | 0.57 | 405.33 |
| 128 | 28.45 | 275.75 | 14.55 | 1.25 | 74.69 | 0.00 | 2.88 | 0.57 | 383.70 |
| 32 | 28.73 | 277.04 | 5.81 | 1.25 | 46.99 | 0.00 | 2.03 | 0.56 | 356.70 |


## 显存与运算量

PyTorch 和 NVML 报告本预算正式测量期间的各自峰值。NVML 整卡取样包含驱动保留显存。KV 在首 logits 后读逐层张量。FLOPs 为 estimate，按固定输入实际图文长度、一次乘加两次运算，含 decoder 的 Q/K/V/O 投影、因果注意力与 SwiGLU。视觉塔、剪枝、词表头与 decode 在该估算范围之外。

| 方法 | 预算 | PyTorch 分配 GiB | PyTorch 预留 GiB | NVML GiB | 总 KV MiB | 视觉 KV MiB | TFLOPs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bifocal | 576 | 13.541 | 13.742 | 14.483 | 318.500 | 288.000 | 8.357 |
| Bifocal | 128 | 13.454 | 13.779 | 14.522 | 94.500 | 64.000 | 2.460 |
| Bifocal | 192 | 13.454 | 13.785 | 14.528 | 126.500 | 96.000 | 3.299 |
| Bifocal | 64 | 13.454 | 13.779 | 14.522 | 62.500 | 32.000 | 1.624 |
| S²Prune | 576 | 16.360 | 16.811 | 17.551 | 33.633 | 31.500 | 8.102 |
| S²Prune | 64 | 16.360 | 16.779 | 17.520 | 5.633 | 3.500 | 1.588 |
| S²Prune | 192 | 16.360 | 16.787 | 17.528 | 12.633 | 10.500 | 3.207 |
| S²Prune | 128 | 16.360 | 16.783 | 17.524 | 9.133 | 7.000 | 2.396 |
| S²Prune | 32 | 16.360 | 16.777 | 17.518 | 3.883 | 1.750 | 1.184 |

## 测量口径

- Bifocal 使用 LLaVA-1.5-7B FP16、CLIP-L/14@336 和发布的 `vicuna_v1` 提示，TextVQA 关闭 OCR 提示。层均视觉预算 576、128、192、64 对应前后各 16 层的视觉长度 576→576、224→32、336→48、112→16。Prefill 含 decoder 内的二级剪枝，一级选点在此前完成。[发布代码](https://github.com/EIT-NLP/Bifocal/tree/e50d76571ac933e641d8259f0f5e6c80953d9d85)
- S²Prune 使用 Qwen2.5-VL-7B-Instruct BF16、672×672 和发布的 POPE 提示及评分器。正式表中视觉塔与 decoder 均为 eager。Layer 0 读取 576 个视觉 token，剪枝后各层保留 64、192、128 或 32 个，区域网格依次为 5×5、9×9、8×8、4×4。同步计时 `s2prune_prefill`，含选点和 KV 压缩。[发布代码](https://github.com/yuanyuanjia71-spec/S2Prune/tree/de3e6d497bc03e286c29fd79a3e443d76864a140)
- 每档单卡、batch 1。TTFT 窗从内存 RGB 和问题起算，止于首 token ID 返回并同步。多题 prefill 与 TTFT 分两遍测，逐题核对生成 ID。固定题为 TextVQA 34612 和 POPE 11，各预热 20 次、记录 100 次。固定长度使用同一贪心路径继续到目标长度，S²Prune 关闭自然早停。64-token clean 中位数分别只改善 1.03× 和 1.07×，与两者在这一生成区间的 TPOT 相近一致。[原测量计划](PLAN.md)
- TextVQA 全量清单 5,000 题与官方 v0.5.1 对齐，POPE adversarial 全量 3,000 题与官方题号、图片和答案对齐。镜像的 57 条 `imange` 转录差异采用官方文本，覆盖测速题号 11 和 63。含预热的 110 题分别覆盖 TextVQA 70 图和 POPE 19 图，后者 JPEG 与 COCO val2014 对应原文件字节一致。TextVQA 四档各有 30/100 条解码后为空的输出，均对应空白 token `▁`。遍历 32,000 个单 token 输出得出 63 题单 token 上限为零，整组 oracle 为 27.3%。S²Prune 五档的测速切片均无空答案。[TextVQA 标注](https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json) · [POPE 标注](https://github.com/RUCAIBox/POPE/blob/08d957b917e5a378a2f99d35b6293c536a66298b/output/coco/coco_pope_adversarial.json)

## Profiler 审计与更正

Fourier 单卡的 `separate-probe-policy.json` 记录了同进程前后对照。两次 64-token clean 的中位数分别从 2019.30→2525.75 ms 和 2018.46→2547.27 ms，随后改为分进程测速。本次回读冻结脚本、哈希和原 81 项结果，九档均由独立 PID 执行探测和正式计时，原正式计时进程也从未启用 profiler。

| 原实验或补充项 | 审计结果 |
| --- | --- |
| 原 72 项正式模式与 9 项探测 | 探测只启用 CPU 算子 trace，正式计时使用另一进程。原结果保留。 |
| Bifocal 576/128 独立复测与 640→641 全 decoder 扫描 | 计时全部先于首次 CUDA profiler。保留计时及独立用途的内核 trace。 |
| S²Prune 原生 Qwen 对照、作者 POPE 入口和 192 档长尾复测 | 计时链没有 profiler。原结果保留。 |
| S²Prune 固定题后端交叉 | 八臂记录完墙钟后才采集 CUDA profile。原交叉结果保留。 |
| Bifocal 单算子、S²Prune SDPA 576/64 多题 | 计时进入前已启用 CUDA profiler。以分进程重测替换墙钟。 |

后续运行入口将 timing 与 profile 分为独立命令和结果目录。timing 入口禁止启动 PyTorch profiler，验收用 PID、卡号、测量窗口和遥测逐项对账。下面的同进程 A/B 专用于诊断，结果独立保存。

## Bifocal

### 内核与 640→641 跳变

固定题首 token 的 dense 路径，CLIP 24 层和 decoder 32 层均用 Flash SDPA。128 档的 CLIP 使用 48 次 BMM 和 24 次 softmax。decoder 层索引 15 在显式 mask 下通过 memory-efficient SDPA 产生层输出，另算 QK 和 FP32 softmax 供选点。其余 31 层使用 Flash SDPA，剪枝后抽查的 16 和 31 层均确认。整体加速包含这些路径差异。[CLIP 补丁](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/bifocal/llava.py) · [decoder 补丁](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/patches/modeling_llama.py)

正式 dense 数据在总长 640（9 题）和 641（6 题）的 prefill 均值为 160.60、183.11 ms。受控扫描用固定题 34612 的 embeddings 保持 576 个视觉 token，只调整文本后缀，各长度交错预热 8 次、记录 24 次。

| 总序列长度 | 632 | 636 | 639 | 640 | 641 | 642 | 644 | 648 | 656 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prefill 中位数（ms） | 161.93 | 163.64 | 163.45 | 163.84 | 186.53 | 186.38 | 186.38 | 187.12 | 187.24 |

跳变为 **+13.85%**。完整扫描计时结束后采集的 640/641 CUDA trace 中，同样 224 次 `aten::mm` 的累计设备时间增加 21.59 ms，32 次 Flash SDPA 增加 0.31 ms。修正后的单算子计时每格为 40 次中位数，另用独立进程确认内核。Q 投影从 CUTLASS 对齐路径切到 cuBLAS，MLP down 投影的内核名相同但运行时变长。gate 投影变更内核，墙钟基本持平。

| 投影 | 旧 640 / 641（ms） | 隔离后 640 / 641（ms） |
| --- | --- | --- |
| Q | 0.344 / 0.466 | 0.369 / 0.508 |
| MLP gate | 1.100 / 1.100 | 1.217 / 1.216 |
| MLP down | 0.816 / 1.081 | 0.865 / 1.147 |

单算子的绝对时间在隔离后略升，矩阵尺寸的相对效应稳定。结合 decoder 级 profile，本机跳变主要来自 GEMM。该阈值对应 RTX 3090、FP16、PyTorch 2.11.0/CUDA 13.0 的实测形状。[NVIDIA GEMM 选核说明](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/)

### 与论文对账

576/128 独立复测的多题平均 prefill 为 165.54/65.35 ms（2.53×），TTFT 为 198.59/110.14 ms（1.80×），每档 100 个首 token ID 都与首轮一致。论文表 10 的 prefill 为 50.36/28.61 ms（1.76×），TTFT 为 89.32/70.61 ms（1.27×）。本机 TTFT 减 prefill 为 32.59/44.75 ms，论文表值对应 38.96/42.00 ms，绝对差距主要在 decoder prefill。论文未给出该表的 GPU 型号及精确计时边界。[Bifocal arXiv v2 表 10，PDF 第 28 页](https://arxiv.org/pdf/2610.18399v2#page=28)

## S²Prune

### 原生模型、计时与 KV

5 号卡取 15 道相同 POPE 题，发布手写 dense 和 Transformers 4.49.0 原生 decoder 使用同一权重、eager、BF16、已投影 embeddings 和 M-RoPE。另从相同像素、grid 与 token IDs 调用原生多模态模型。归一化隐藏态、全序列 logits 与 28 层 K/V 的最大绝对差均为零，首 token 15/15 一致。每题三轮预热、五轮交错记录。发布 prefill 边界为 157.85 ms，加入末层归一化为 157.95 ms，原生 decoder 为 158.00 ms，均排除词表投影。[Transformers 源码](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)

原生 POPE 发布入口在 6/7 号 RTX 3090 的同一 100 题上得到 prefill 154.03/46.55 ms（576/64，3.31×），与 5 号卡正式的 156.99/47.44 ms（3.31×）一致到两位加速比。两档各 100 个自然生成答案逐题匹配。固定题的视觉塔仍约 277 ms。64→32 的选点段由 7.62 降至 4.73 ms，余下 decoder 部分由 32.99 升至 35.60 ms，解释两档 prefill 接近的现象。

固定题的视觉 KV 为 31.500→3.500 MiB，含文本为 33.633→5.633 MiB。发布代码与实测均压缩了第 0 层 KV。论文表 3 的 4.50 MB 可按第 0 层保留 576、其余 27 层保留 64 推得相同数值（workspace-inference），作者的实际记账口径仍待原始记录。[S²Prune v1 表 3](https://arxiv.org/pdf/2609.01224v1#page=8) · [附录 A.6](https://arxiv.org/pdf/2609.01224v1#page=12)

### SDPA 复测及 profiler 因果对照

5 号卡用同一批 100 题、原样本顺序、原显式因果 mask 和实际 KV 长度复测。正式计时进程禁止 profiler，另一进程观察到两档的 28 层均走 Ampere CUTLASS memory-efficient SDPA。两档各 100 个首 token ID 与旧 SDPA 逐题一致。相对 eager 分别有 100/100、97/100 一致。

| 后端与记录 | 576 Prefill | 64 Prefill | Prefill 加速 | 576 TTFT | 64 TTFT | TTFT 加速 |
| --- | --- | --- | --- | --- | --- | --- |
| eager，原正式结果 | 156.99 | 47.44 | 3.31× | 470.94 | 356.78 | 1.32× |
| SDPA，同进程先 profile，旧记录 | 146.38 | 52.20 | 2.80× | 437.92 | 344.22 | 1.27× |
| **SDPA，分进程复测** | **145.46** | **46.10** | **3.16×** | **420.47** | **318.18** | **1.32×** |

单位为均值 ms。64 档更正后比旧记录低 11.7% prefill、7.6% TTFT，576 档分别低 0.6%、4.0%。固定题 11 另做同一进程的前后对照，以独立的无 profiler 进程控制重复轮次。每阶段 6 次预热、12 次记录，以下为中位数 ms。这些诊断不进入上表。

| 预算 | 无 profiler Prefill | 加 profiler Prefill | 无 profiler TTFT | 加 profiler TTFT |
| --- | --- | --- | --- | --- |
| 576 | 144.52→144.51 | 144.63→144.98 | 419.53→420.58 | 418.18→438.00 |
| 64 | 45.95→46.00 | 45.66→50.88 | 316.80→317.07 | 316.46→346.10 |

探测后，即使再预热 6 次，64 档的 prefill 仍慢约 5.22 ms，两档 TTFT 仍分别慢约 19.83、29.63 ms。无 profiler 的对照变化远小于这一幅度，复现了污染方向。固定题后端交叉保持视觉 embeddings 时，只切换 decoder 到 SDPA 可缩短 dense 11.29–11.57 ms、64 档 0.84–1.03 ms。两塔都切到 SDPA 时，固定题 prefill 为 144.14/46.59 ms（3.09×）。仅切换视觉塔也会改变 64 档 ERC 选点。修正后 SDPA 的多题加速仍略小于 eager，两者和论文 RTX 5090 的 1.99× 之间仍有差距。[Transformers SDPA](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py) · [S²Prune v1 表 3](https://arxiv.org/pdf/2609.01224v1#page=8)

### POPE 完整质量

从发布入口的原 CSV 补齐 576/64 档，各覆盖 500 张图、3,000 题。保留 1,756/2,340 行原始前缀，新增 1,244/660 行。逐行核对样本及标签，原前缀字节一致，均自然生成 1 token，解析为空均为零。

| 视觉预算 | 本机 Accuracy | 本机 F1 | 论文表 1 F1 | 论文表 3 Accuracy | TP / FP / TN / FN |
| --- | --- | --- | --- | --- | --- |
| 576 | 85.37% | 83.48% | 83.9% | 71.3% | 1,109 / 48 / 1,452 / 391 |
| 64 | 78.93% | 74.10% | 74.8% | 62.3% | 904 / 36 / 1,464 / 596 |

64 档全量 F1 与论文表 1 差 0.70 pp。此前共同的 1,752 题前缀为 74.83%。完整切片中，64 档较 dense 少 205 个正例命中，251 题由对变错、58 题由错变对。论文表 3 未公开 POPE 子集和逐题预测，本机全量 Accuracy 与其分别相差 +14.07、+16.63 pp。[论文表 1](https://arxiv.org/pdf/2609.01224v1#page=6) · [表 3](https://arxiv.org/pdf/2609.01224v1#page=8)

### 发布软件环境与 RTX 5090

- 发布 README 列 Python 3.8.10、CUDA 12.1、PyTorch 2.4.1、Transformers 4.49.0，项目元数据也写 `requires-python >=3.8`。Transformers 4.49.0 发布包明确要求 Python ≥3.9。本机以 Python 3.8.10 请求精确版本，pip 正常解析失败。gpu41 使用 Python 3.10.18、PyTorch 2.4.1+cu121、Transformers 4.49.0。[发布 README](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/README.md#tested-environment) · [项目元数据](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/pyproject.toml) · [Transformers 发布元数据](https://pypi.org/project/transformers/4.49.0/)
- RTX 5090 为 Blackwell SM 12.0，CUDA 12.8 首次提供该架构的原生工具链，PyTorch 2.7 发布 cu128 的 Blackwell 支持。gpu41 使用的官方 2.4.1+cu121 wheel 的 `libtorch_cuda.so` 经 `cuobjdump` 检查仅含 SM 50、60、70、75、80、86、90 的 cubin，未列出 PTX。旧 CUDA 自建程序可在包含适用 PTX 时由新驱动 JIT，这份 wheel 的该库未提供此路径。论文表 3 只披露 RTX 5090，实际软件版本、内核后端和样本清单未知。公开安装配置无法直接在 RTX 5090 上按原样重现论文环境。[NVIDIA GPU 架构](https://developer.nvidia.com/cuda-gpus) · [CUDA 版本矩阵](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html) · [Blackwell PTX 兼容性](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html) · [PyTorch 2.7](https://pytorch.org/blog/pytorch-2-7/)

## 验收与证据

- 原 81 项的样本、token、KV、后端、窗口和原始哈希均已回读。S²Prune 192 档 64-token 首次 P90 2431.34 ms，同卡重复为 2261.83 ms，中位数 2244.77→2255.69 ms，两次均保留。
- 原正式队列按 worker 启停累计，GPU 4/5 分别为 0.731/1.406 GPU·h，七项后续诊断及质量续跑另用 0.228/0.164 GPU·h。最终 profiler 核查另占 0.011/0.087 GPU·h，两卡于 22:45:41 前释放。这些数字含加载、预热和调度开销。
- 最终核查的 10 个进程均通过哈希和同卡遥测回读。一次调度重启源于 NVML 仍报 1.62 秒前已结束的本任务 PID，计时窗内未检测到外部进程。调度器已识别此前确认属于本任务、其后从进程表消失的 PID。
- 原证据位于 gpu41 的 `/home/zengzx/vtc-runs/block-local-freq-spatial-vtc/gpu41-latency-20261209`，后续与最终核查分别在 `followup/` 和 `profiler-recheck/`。完整 CUDA trace、原始计时、冻结脚本、环境核查和旧结果从结构化记录定位。[结构化记录](RESULTS-GPU41-LATENCY.json) · [执行脚本](../tools/latency/profiler-recheck-worker.sh) · [回读脚本](../tools/latency/followup-summary.py)
