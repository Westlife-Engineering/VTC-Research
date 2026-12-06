# Fourier-LLaVA · gpu39 实验记录

2026-12-05 11:14 验收结束。原计划 85/85 单元通过，追加 RefCOCO 180/180 分块通过。见 [正式效率](#正式效率与原计划验收) 与 [RefCOCO 全量验收](#refcoco-全量验收)。

2026-12-05 00:06，用户将 ±2 pp 更新为诊断阈值。每格最多做两次单因素诊断，正式有效但超限就标为未对齐并继续。执行错误按受影响单元修复和复测，可独立的任务继续。Vanilla ScienceQA-IMG 的正式记录与同卡 CQM-A 对照均已保留。

2026-12-05 01:29，用户为独立临时实验预留 GPU 2/3，通过正式调度器的设备锁排除两卡的新分配。正式测速择空闲的 GPU 0/4 固定使用。01:40 用户恢复 GPU 2/3 的授权范围，正式测速继续固定 GPU 0/4。

2026-12-04 23:26，用户授权将 Vanilla ScienceQA-IMG 的 +2.66 pp 单列为未对齐并恢复正式流水线。恢复命令为 `pipeline.py resume --through 4 --placement turing-pair --gpus 0,1,2,3,4,5,6,7,8,9 --allow-vanilla-scienceqa-mismatch`。其余校准格沿用 2 pp 门槛。首次停靠的表保存在 `~/vtc-runs/fourier-llava/tier3-gpu39/calibration-before-exception.csv`，恢复日志为同目录的 `formal-resume-launch.log`。

2026-12-04，Tier 3。gpu39，RTX 2080 Ti ×2 / 进程，驱动 525.105.17，Python 3.10.18，PyTorch 2.5.1+cu118，FP16，质量和延迟使用 SDPA。工作树起点为 `cfd9e8eeda127906a9eb08871742fed52cde2722`。权重和数据 revision 分别见 [weights.lock.json](weights.lock.json) 与 [datasets.lock.json](datasets.lock.json)。原生评测使用 `lmms-eval@9a895c4424b71c65745cf260c6a6b25b25c3e428`，LLaVA 为 `c121f0432da27facab705978f83c4ada465e46fd`，Fourier 算子为 `3e30ffa8dd24fde54f1326cacf217529344f6a16`。

## 真实模型短跑

通过 26/26 个单元，涵盖四次真实双卡探针、四库两臂各 5 题和两臂各 7 个效率单元。12 组短计时输出共 48 条记录，每组 1 次预热、3 次记录。两臂在相同的 DocVQA 56438 文档页（1531×1468）上共享像素、提示和 mask，非视觉 token 数为 61。16/64 token 两种长度分别核对了干净与分段模式的完整生成序列。

| 臂 | ViT patch | 投影后视觉 token | LLM prefill 长度 | FP16 KV prefill / 单步后（MiB） |
|---|---:|---:|---:|---:|
| Vanilla | 576 | 576 | 637 | 318.5 / 319.0 |
| F144 | 576 | 144 | 205 | 102.5 / 103.0 |

以上为 `local-measurement`。探针验证 32 层 KV 各自驻留在预定设备，prefill 和 cached decode 的末位 logits 有限。短跑固定 GPU 0/1，UUID 依次为 `GPU-90d3c46a-6ade-7c1a-b006-058e33936920`、`GPU-667143e8-1b7f-894d-091a-88417b954470`。四套 Fourier 权重内附的 391 个视觉权重张量均与锁定的外置 CLIP 经 FP16 转换后逐元素一致。外置权重另含一个 `position_ids` 缓冲项。

## 运行修复

首次 Vanilla `clean 16` 在 `measure.py` 的输出长度断言失败。Transformers 4.40.2 的 `GenerationMixin.greedy_search` 在请求未提供 EOS 停止条件时回读 `self.generation_config.eos_token_id`。在独立测速进程准备 `clean` 和 `segments` 模式时将该字段置空，保留原生质量生成配置。单独复测 Vanilla `clean 16` 完成全部 16 个 token，第 6 个 token 仍为 EOS。随后短跑 `resume` 复用探针和质量小样，测速结果按 `measure.py` 的新指纹验收。失败尝试和旧测速标记均已保留。

短跑根目录为 `~/vtc-runs/fourier-llava/five-arm-turing-pair-v2-quick/`。首次失败位于其中的 `measure-vanilla-clean-16/1796390187766012395/`。精确 diff、最小复测与重聚合记录见 `~/vtc-runs/fourier-llava/tier3-gpu39/` 下的 `0001-profile-eos.diff`、`retest-eos.S8bcDzpV/`、`quick-audit.log`。

## 正式运行

21:24:34 在 tmux 会话 `fourier-llava-gpu39-formal` 启动单个调度器，执行 `pipeline.py run --through 4 --placement turing-pair --gpus 0,1,2,3,4,5,6,7,8,9`。调度器从 0–9 号卡实时配对，每卡空闲显存检查为 9000 MiB，子进程无产物进展超时为 30 分钟。

五臂的 10 个同页探针与 20 个原生冒烟单元通过。首对四格全量校准均完成推理与评分，验证有效样本数、唯一 ID、同题输入对齐和原生分数重聚合。正式根共验收 34 个单元和 29,290 条质量 trace，其中全量校准有 29,190 条。22:33:30，Vanilla 的 ScienceQA-IMG 超过 2 pp 门槛，调度器在写出 `calibration.csv` 后停靠。其余六格校准、两库全量补测与双向错例诊断、五臂正式测速均待校准裁决。本轮 GPU 进程已释放。

正式运行根目录为 `~/vtc-runs/fourier-llava/five-arm-turing-pair-v2/`，调度日志为 `~/vtc-runs/fourier-llava/tier3-gpu39/formal-launch.log`。论文校准锚点见 Fourier Compressor arXiv:2508.06038v3，PDF 第 10 页 Table 3。效率锚点见 PDF 第 11 页 §5.4、Figure 5、Table 5。[论文原文](https://arxiv.org/pdf/2508.06038v3)

## 论文校准十格

| 任务 | 臂 | 正确 / 总数 | 本机（%） | 论文（%） | 本机减论文（pp） | 绝对差（pp） | 本机相对 Vanilla（pp） |
|---|---|---:|---:|---:|---:|---:|---:|
| GQA | Vanilla | 7,790 / 12,578 | 61.9335 | 62.0 | −0.0665 | 0.0665 | 0 |
| GQA | F256 | 7,880 / 12,578 | 62.6491 | 62.7 | −0.0509 | 0.0509 | +0.7155 |
| GQA | F144 | 7,759 / 12,578 | 61.6871 | 61.7 | −0.0129 | 0.0129 | −0.2465 |
| GQA | F64 | 7,594 / 12,578 | 60.3753 | 60.4 | −0.0247 | 0.0247 | −1.5583 |
| GQA | F36 | 7,480 / 12,578 | 59.4689 | 59.5 | −0.0311 | 0.0311 | −2.4646 |
| ScienceQA-IMG | Vanilla | 1,401 / 2,017 | 69.4596 | 66.8 | **+2.6596** | **2.6596** | 0 |
| ScienceQA-IMG | F256 | 1,411 / 2,017 | 69.9554 | 69.9 | +0.0554 | 0.0554 | +0.4958 |
| ScienceQA-IMG | F144 | 1,390 / 2,017 | 68.9142 | 69.0 | −0.0858 | 0.0858 | −0.5454 |
| ScienceQA-IMG | F64 | 1,396 / 2,017 | 69.2117 | 69.3 | −0.0883 | 0.0883 | −0.2479 |
| ScienceQA-IMG | F36 | 1,393 / 2,017 | 69.0630 | 69.0 | +0.0630 | 0.0630 | −0.3966 |

本机分数为 `local-measurement`，论文参照见 Fourier v3 Table 3，Vanilla 行转引自 LLaVA。GQA 使用锁定的 `testdev_balanced_instructions/testdev` 和配套 `testdev_balanced_images/testdev`。2026-12-05 00:19 十格完成，重聚合与同题对齐验收通过。Vanilla ScienceQA-IMG 单列未对齐，其余九格最大绝对偏差为 0.0883 pp，随后启动 OCRBench。重聚合与对齐检查见 `~/vtc-runs/fourier-llava/tier3-gpu39/calibration-ten-audit.log`，逐格命令、权重快照和运行产物由正式根的 `calibrate-*/done.json` 指向。[论文 Table 3](https://arxiv.org/pdf/2508.06038v3#page=10)

## ScienceQA-IMG 超限排查

对锁定 `ScienceQA-IMG/test` 的 2,017 个样本逐题重算了原生 scorer、提示和 mask 指纹、投影后 token 数、生成上限与真值。两臂逐题像素指纹一致，首、中、末三题的 CPU 像素预处理重放与 trace 一致。图像均按权重配置的 `pad` 路径处理。Vanilla 与 F144 分别使用锁定的 `4481d270cc22fd5c4d1bb5df129622006ccd9234` 和 `00087a79da8cfc2c1bdb797a1bb186ece02a3991`。

用固定 LLaVA 源码的选项解析逻辑离线审查同一批回答，两臂各有 2,016 个直接字母和 1 个带点号与空格的回答，与锁定 scorer 均为 0 条逐题分歧。原始的 LLaVA 报告也列出 66.8%，其公开入口使用 CQM-A 格式，带 `Question:`、同行括号选项及 1024 token 上限。本轮锁定的 `lmms-eval` 原生任务使用逐行字母点号选项与 16 token 上限。用公开的 CQM-A 构造函数在同批图像题上复算 token，2,017/2,017 个提示与本轮不同，每题多 3–11 个 token，均值多 6.75。现有数据可排除选项抽取导致此差值，尚无法分离提示格式、历史运行设置及数值后端各自的贡献。离线重放记录在 `~/vtc-runs/fourier-llava/tier3-gpu39/calibration-scienceqa-prompt-audit.log`。[LLaVA 原文 v2，PDF 第 5 页 Table 3、§4.1](https://arxiv.org/pdf/2310.03744v2#page=5) · [公开入口](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/v1_5/eval/sqa.sh) · [原生任务](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/tasks/scienceqa/scienceqa_img.yaml)

### Vanilla 同卡提示对照

2026-12-04 23:39 完成。GPU 0/1 上固定 Vanilla 权重、FP16/SDPA、`vicuna_v1`、贪心、16-token 上限、锁定数据和原生评分器。原提示为 1,401/2,017（69.46%），仅替换为 CQM-A 后为 1,309/2,017（64.90%），变化 −4.56 pp；196 题对转错，104 题错转对，368 条生成回答变化。原提示在 GPU 0/1 与正式运行的 GPU 2/3 上 2,017 条回答和逐题得分完全一致。

同卡对照显示提示格式足以改变 ScienceQA-IMG 对账结果，CQM-A 分数较论文 66.8% 低 1.90 pp。对照仍采用 16-token 上限和本轮原生评分器，正式校准保留原提示、原分数和未对齐标记。逐题文件与独立重聚合见 `~/vtc-runs/fourier-llava/cqm-a-vanilla-scienceqa/` 下的 `comparison.json`、`audit.log` 与各尝试目录。以上为 `local-measurement`。

## 论文评测与计时参照

- Fourier v3 §5.1 以 `lmms-eval` 为主要评测入口。其固定版代码建议使用 `lmms-eval` 或底座原生脚本，LLaVA 单图示例用温度 0、单束。原版 LLaVA 的公开 ScienceQA 入口同样用温度 0。已查阅的论文和公开入口未披露 Table 3 的 GQA 或 ScienceQA 多 seed 平均。§5.4 以 RTX 4090 24GB 上的 calflops 报 FLOPs，A100 40GB 上报 TTFT 与 KV。该节未披露完整 TTFT 起点、预热与重复协议。证据为 `primary-paper` 与固定版公开代码。[论文 v3，PDF 第 9、11 页](https://arxiv.org/pdf/2508.06038v3) · [Fourier 评测说明](https://github.com/whyisverysmart/Fourier-Compressor/tree/3e30ffa8dd24fde54f1326cacf217529344f6a16#evaluation) · [单图示例](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/examples/infer_llava.py#L24-L38)
- Braco 的固定版 GQA、ScienceQA 等生成入口使用温度 0。论文 J.7 在指定预算比较三次匹配的独立训练，报告归一化准确率均值和标准差。J.5 主表在单张 A100、单图、定长提示上用 CUDA Events 测从视觉编码到 LLM prefill 的连续时间，每组 20 次预热、100 次记录。A800 用于额外批量扩展。证据为 `primary-paper` 与固定版公开代码。[论文 v2，PDF 第 22–23 页 §J.5](https://arxiv.org/pdf/2609.35232v2#page=22) · [第 24–25 页 §J.7、Table 12](https://arxiv.org/pdf/2609.35232v2#page=24) · [评测入口](https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/scripts/eval_one.sh)

## OCRBench 全量补测

2026-12-05 00:41，五臂各 1,000 题完成。每个 Fourier 臂与本机 Vanilla 匹配全部 1,000 题，按原图 RGB 指纹去重为 930 张。原生得分与 HME100k 大小写复算总分和转移数一致。

| 臂 | 原生 / 1,000 | HME100k 修正 / 1,000 | Vanilla 对 → 错 | Vanilla 错 → 对 |
|---|---:|---:|---:|---:|
| Vanilla | 314 | 314 | — | — |
| F256 | 308 | 308 | 37 | 31 |
| F144 | 293 | 293 | 46 | 25 |
| F64 | 280 | 280 | 60 | 26 |
| F36 | 266 | 266 | 68 | 20 |

以上为 `local-measurement`。四个 Fourier 臂的类别、源图像素分桶和各 25 个退步例均已审查。正式根目录下 `ocrbench-*-pairs.jsonl`、`ocrbench-*-strata.csv` 与 `ocrbench-*-top25.json` 指向逐题检查，独立审查日志为 `~/vtc-runs/fourier-llava/tier3-gpu39/ocrbench-diagnosis-audit.log`。

## DocVQA validation 全量补测

2026-12-05 01:37，五臂各 5,349 题完成。每臂与本机 Vanilla 对齐 5,349 题，按 UCSF 文档与页码去重为 1,286 源页。满分转移以 ANLS = 1 定义，分数升降统计使用连续 ANLS。

| 臂 | ANLS ×100 | 相对 Vanilla（pp） | 满分 → 非满分 | 非满分 → 满分 | 分数下降 | 分数上升 |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla | 21.4467 | 0 | — | — | — | — |
| F256 | 19.5778 | −1.8689 | 153 | 90 | 626 | 456 |
| F144 | 17.3950 | −4.0518 | 192 | 87 | 748 | 390 |
| F64 | 15.0551 | −6.3916 | 255 | 80 | 856 | 342 |
| F36 | 13.5095 | −7.9372 | 299 | 85 | 937 | 331 |

以上为 `local-measurement`。正式根下保留 `docvqa_val-*-pairs.jsonl`、`docvqa_val-*-strata.csv`、`docvqa_val-*-top25.json`。两库覆盖、重聚合、图片与题面指纹对齐、转移和分桶的独立审查见 `~/vtc-runs/fourier-llava/tier3-gpu39/quality-diagnosis-audit.log`。

## 正式效率与原计划验收

2026-12-05 02:58 原计划结束，正式 85/85 单元验收。四库全量共 104,720 条预测，另有 100 条正式质量冒烟 trace。30 个延迟模式共 3,600 条原始记录，其中 600 条预热、3,000 条正式。五臂同图同提示，所有 16/64-token 干净与分段输出逐 token 一致。GPU 0/4 的有序 UUID 为 `GPU-90d3c46a-6ade-7c1a-b006-058e33936920`、`GPU-e60d28b1-6d51-217f-abc6-d792087da0b5`，驱动 525.105.17。采样到 148 个测速卡进程观测，均属于本轮测速 PID。验收后原计划 GPU 进程已释放。

时间列为正式均值 ms，同斜线后的速度比以同卡 Vanilla 为分母。连续 prefill 从视觉塔至首 logits。¹ LLM prefill 与 Fourier 耗时使用 16-token 分段运行，TPOT 使用各自长度的分段 decode，分母为 (N-1)。干净 TTFT 和端到端从图像预处理开始，同步两卡至对应输出就绪。

| 臂 | 连续 prefill | 纯 LLM prefill¹ | Fourier¹ (ms) | TTFT | 16-token 端到端 | 64-token 端到端 | TPOT 16 / 64¹ (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 228.5 / 1.00× | 210.2 / 1.00× | 0.00 | 264.7 / 1.00× | 920.0 / 1.00× | 2518.3 / 1.00× | 43.98 / 42.94 |
| F256 | 142.8 / 1.60× | 120.1 / 1.75× | 0.41 | 187.1 / 1.41× | 839.4 / 1.10× | 2449.0 / 1.03× | 35.71 / 43.65 |
| F144 | 102.1 / 2.24× | 83.0 / 2.53× | 1.24 | 140.1 / 1.89× | 667.3 / 1.38× | 2385.8 / 1.06× | 42.34 / 35.33 |
| F64 | 68.5 / 3.34× | 46.3 / 4.54× | 0.35 | 107.9 / 2.45× | 772.5 / 1.19× | 2374.9 / 1.06× | 37.10 / 35.63 |
| F36 | 68.3 / 3.35× | 47.1 / 4.46× | 0.50 | 110.5 / 2.40× | 618.1 / 1.49× | 2916.1 / 0.86× | 40.09 / 37.06 |

| 臂 | 本机原始 / 补算 FLOPs (T) | 论文 FLOPs (T) | 原始相对差 | 本机 KV prefill / +1 decode (MiB) | 论文 KV (MB，原标签) | 论文 TTFT (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla | 9.004 / 9.037 | 8.54 | +5.4% | 318.5 / 319.0 | 312.5 | 84.4 |
| F256 | 4.602 / 4.635 | 4.30 | +7.0% | 158.5 / 159.0 | 152.5 | 68.4 |
| F144 | 3.087 / 3.119 | 2.81 | +9.8% | 102.5 / 103.0 | 96.5 | 63.6 |
| F64 | 2.012 / 2.045 | 1.75 | **+15.0%** | 62.5 / 63.0 | 56.5 | 58.7 |
| F36 | 1.638 / 1.670 | 1.38 | **+18.7%** | 48.5 / 49.0 | 42.5 | 58.1 |

论文 FLOPs 为 RTX 4090，TTFT 和 KV 为 A100 40GB 参照。本机固定 DocVQA 56438 页、61 个非视觉 token。五臂实测 KV 为 32 层 FP16，每增加一位置增长 0.5 MiB。F64/F36 触发原始 FLOPs 偏差告警。已核对应权重、实际序列长度、与质量侧输入指纹一致，以及 calflops 0.3.2 默认遗漏 CLIP 两次 `bmm` 与 Fourier FFT。补算采用每 MAC 两次 FLOP，FFT 用每个长度为 (N) 的复数变换 (5Nlog_2N) 的估算，排除 DCT 旋转与缩放。论文未给出足以分解差值的完整输入和计数设置。[论文 v3，PDF 第 11 页 Figure 5、Table 5](https://arxiv.org/pdf/2508.06038v3#page=11)

| 臂 | 干净 64-token GPU 0 常驻 / 峰值 / 增量 (MiB) | GPU 4 常驻 / 峰值 / 增量 (MiB) |
|---|---:|---:|
| Vanilla | 7335.3 / 7738.2 / 402.9 | 6216.4 / 6566.2 / 349.8 |
| F256 | 7335.3 / 7537.0 / 201.7 | 6216.4 / 6406.2 / 189.8 |
| F144 | 7335.3 / 7472.6 / 137.3 | 6216.4 / 6351.7 / 135.3 |
| F64 | 7335.3 / 7434.3 / 99.0 | 6216.4 / 6312.3 / 95.9 |
| F36 | 7335.3 / 7422.7 / 87.4 | 6216.4 / 6299.0 / 82.7 |

显存表为正式重复中的最大 allocated，另保留 reserved。7/10 个长度与臂配对的插桩墙钟偏差超过 `max(25 ms, 干净端到端的 10%)`，方向有正有负。报告保留所有分段值与告警，以干净请求作端到端主表。五臂连续 prefill 最大加速 3.35×，而 64-token 的干净端到端实测为 0.86–1.06×。在两库补测上，F256 比本机 Vanilla 分别少 6 个 OCRBench 正确项、1.87 个 DocVQA ANLS 百分点，压缩更深的各档下降更大。

本机表均为 `local-measurement`，FLOPs 补算含 `estimate`。逐模式均值、中位数、Q1/Q3、标准差和显存见 [timing-stats.csv](summaries/847ef2fd3bce1b38/timing-stats.csv)。[正式紧凑产物](summaries/847ef2fd3bce1b38/REPORT.md)包括校准表、两库分桶及错例、FLOPs 和时间告警。原始重复与逐题记录留在正式根。独立数据检查与占用抽样日志分别为 `~/vtc-runs/fourier-llava/tier3-gpu39/final-85-unit-audit.log` 和 `timing-occupancy-audit.log`。

## RefCOCO validation 执行

原计划验收后于 2026-12-05 03:00 开始。依 [增量计划 §6](EXPERIMENT-PLAN.md#6--refcoco-validation-五臂全量定位评测)，`prepare` 确认 36 个分块、8,811 条源标注、25,080 条指代表达式。四份原始 val Parquet 的 SHA-256 与锁一致，派生分块逐项匹配原始 Parquet（含像素容器中的图片字节），原生 template、val 定义及 scorer 与锁定 lmms-eval 源码包一致。证据在 `~/vtc-runs/fourier-llava/refcoco-val-v1/input-audit.log`。

五臂初始分配为 Vanilla 0/2、F256 4/6、F144 1/5、F64 7/8、F36 3/9。每进程按逻辑卡 0/1 分放 16/16 层，逻辑卡 0 另承载 CLIP、投影、词嵌入、末层归一化和输出头。沿用 batch 1、FP16、SDPA、`vicuna_v1` 和原生 REC 生成参数。入口接入现有 30 分钟逐题进展检测并保存每块的命令、GPU UUID、驱动、权重快照、输入、scorer 和推理模块指纹。摘要验收会从原生任务函数复算解析、归一化真值和评分，并按分块与 doc_id 配齐五臂。原始输出均在 `~/vtc-runs/fourier-llava/refcoco-val-v1/`。

首个分块五臂各 738 条通过独立重放。摘要读取 lmms-eval 序列化为字符串的目标列表后恢复数值形态，并使用原生函数逐题复算解析与七项分数。原有六题和首个完整分块均通过，推理与 scorer 保持原实现。审查在增量根的 `six-case-summary-audit.log` 与 `chunk-000-summary-audit.log`，后台进展在 `telemetry.log`。

F64 于 10:39 完成后确认 7/8 号卡上无进程、空闲显存各 11,010 MiB。Vanilla 的原进程留在 0/2，空闲的 7/8 由同一入口并行评测尚未尝试的 035、034 分块。两个进程监控各自的逐题 trace，尾部进程在前序进度接近时会退出并交还分块。035 与 034 均一次验收，尾部进程 11:05 退出。调度脚本与 GPU、分块记录保存在增量根的 `vanilla-tail.py`、`vanilla-tail-launch.log` 和相应的 `accepted.json`。

## RefCOCO 全量验收

2026-12-05 11:12 完成五臂推理。通过 180/180 个分块，每臂 25,080 条，合计 125,400 条。11:13 原生摘要和独立验收通过。按分块号加 doc_id 逐题对齐表达式、归一化真值、原图与预处理像素指纹、提示、mask 和生成配置。每臂无缺失或重复，七项原生指标均按逐题评分重算，与各分块结果和最终加权汇总一致。

以下为 `local-measurement`，原生分数统一乘 100。

| 臂 | 有效表达式 | mean IoU | ACC@0.5 | ACC@0.1 | ACC@0.3 | ACC@0.7 | ACC@0.9 | Center ACC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 25,080 | 48.8605 | 56.2002 | 93.7121 | 83.4410 | 10.3907 | 0.3270 | 88.5845 |
| F256 | 25,080 | 52.9282 | 66.6627 | 94.3102 | 86.0486 | 15.9569 | 0.8254 | 90.4625 |
| F144 | 25,080 | 51.8824 | 64.4537 | 93.9952 | 85.3070 | 14.5654 | 0.5702 | 90.0718 |
| F64 | 25,080 | 49.6655 | 58.6364 | 93.5486 | 83.3214 | 11.8222 | 0.3628 | 89.0750 |
| F36 | 25,080 | 48.5361 | 55.3230 | 93.6722 | 82.3644 | 10.7974 | 0.3070 | 87.6396 |

全部原始回答均非空。Vanilla 和 F144 各含 2 条原生解析结果为零框的记录，计入正式分数。180 个分块均为首次尝试通过，无追加失败目录，所有已验收尝试使用相同的推理模块指纹和 525.105.17 驱动。

Vanilla 分块 000–033 使用 0/2，034–035 使用 7/8。F256 使用 4/6，F144 使用 1/5，F64 使用 7/8，F36 使用 3/9。所有进程的解码层按 16/16 分置两张 2080 Ti。11:14 检查确认本轮实验 tmux、模型与 GPU 计算进程均已退出。

增量原始输出在 `~/vtc-runs/fourier-llava/refcoco-val-v1/`。`summary.json` 为七项原生指标，`summary-run.log` 为逐分块重放日志，`final-acceptance.log` 为独立样本、指纹与计分汇总，`final-release-check.log` 记录 GPU 释放。各分块的 `completed` 指向保存原始回答、视觉 trace、命令与日志的已验收尝试目录。
