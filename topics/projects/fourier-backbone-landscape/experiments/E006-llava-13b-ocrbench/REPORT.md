# E006 · LLaVA-1.5-13B GQA 与 OCRBench 规模对照

`local-measurement` · 2026-12-10（gpu41）。GQA 校准和 OCRBench v1 全量验收通过。LLaVA-1.5-13B 从 576 到 144 个投影视觉 token 时，OCRBench 总分由 **337/1,000（33.7%）降至 310/1,000（31.0%）**。[7B / 13B 表与历史来源](../E002-llava-fourier-budget-sweep/REPORT.md#7b--13b-质量对照) · [首轮 Run](results/runs/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583.json) · [全量补测 Run](results/runs/20261209T185937Z-gpu41-ce1b099188ea4c19bf64124c059529e8.json)

## OCRBench v1 全量汇总

13B 每臂复用父 Run 已验收的 250 道题，补跑其余 750 道。四个双卡分片均完成，持卡墙钟共计 1.31 GPU·h。按固定快照合并 1,000 个原始 ID，并逐题重算两臂原生分数及核对图像、题面、标注与 token 数。新增 750 题原版 **160/750**、F144 **149/750**，对→错 28 道，错→对 17 道。全量转移为对→错 49 道、错→对 22 道，两臂空回答均为 0。[全量逐题预测](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T185937Z-gpu41-ce1b099188ea4c19bf64124c059529e8/ocrbench-full-paired.jsonl) · [新增 750 题逐题预测](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T185937Z-gpu41-ce1b099188ea4c19bf64124c059529e8/ocrbench-ocrbench-paired.jsonl) · [全量验收](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T185937Z-gpu41-ce1b099188ea4c19bf64124c059529e8/ocrbench-full-acceptance.json) · [调度日志](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T185937Z-gpu41-ce1b099188ea4c19bf64124c059529e8/dispatch.log)

| OCRBench v1 test 子类 | 题数 | 7B 原版→F144（净变题数） | 13B 原版→F144 | 13B 净变题数 | 13B 净变（pp） | 13B 对→错 | 13B 错→对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular Text Recognition | 50 | 45 → 46 (+1) | 47 → 45 | −2 | −4.0 | 2 | 0 |
| Irregular Text Recognition | 50 | 38 → 40 (+2) | 42 → 42 | 0 | 0 | 1 | 1 |
| Artistic Text Recognition | 50 | 39 → 41 (+2) | 38 → 39 | +1 | +2.0 | 1 | 2 |
| Handwriting Recognition | 50 | 27 → 28 (+1) | 29 → 33 | +4 | +8.0 | 0 | 4 |
| Digit String Recognition | 50 | 4 → 1 (−3) | 6 → 3 | −3 | −6.0 | 4 | 1 |
| Non-Semantic Text Recognition | 50 | 4 → 2 (−2) | 3 → 3 | 0 | 0 | 3 | 3 |
| Scene Text-centric VQA | 200 | 133 → 117 (−16) | 135 → 119 | −16 | −8.0 | 20 | 4 |
| Doc-oriented VQA | 200 | 18 → 16 (−2) | 27 → 21 | −6 | −3.0 | 12 | 6 |
| Key Information Extraction | 200 | 6 → 2 (−4) | 10 → 5 | −5 | −2.5 | 6 | 1 |
| Handwritten Mathematical Expression Recognition | 100 | 0 → 0 (0) | 0 → 0 | 0 | 0 | 0 | 0 |
| **总计** | 1,000 | 314 → 293 (−21) | 337 → 310 | −27 | −2.7 | 49 | 22 |

13B 原版较 7B 多答对 23 题，F144 多答对 17 题。相对各自原版的全量降幅从 7B 的 **−2.1 pp** 扩大到 13B 的 **−2.7 pp**。13B 场景问答、文档问答和关键信息抽取分别净少答对 16、6、5 题，合计 −27 题。六个纯文字识别子类合计 **165→165 / 300**，其中手写文字 **29→33 / 50**（+8.0 pp），数字串 **6→3 / 50**（−6.0 pp）。原生口径下，手写数学表达式两臂均为 0/100。沿用 E002 的 HME 大小写复核后，此类逐题得分一致。[十类汇总 CSV](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T185937Z-gpu41-ce1b099188ea4c19bf64124c059529e8/ocrbench-full-strata.csv) · [7B 历史对照](../E002-llava-fourier-budget-sweep/summaries/847ef2fd3bce1b38/ocrbench-f144-strata.csv)

gpu41 的 7B 全量对照复得历史总分及十类的正确题数。文档问答在 gpu41 的 7B 对→错、错→对分别为 5 和 3，gpu39 为 6 和 4。四臂按原始 ID 及像素指纹对齐。结论限于 OCRBench v1 test 和各自发布的原版与 Fourier-144 系统。[同机四臂比较与评分复核](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T185937Z-gpu41-ce1b099188ea4c19bf64124c059529e8/analysis/scale-compare.json) · [冻结清单](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T185937Z-gpu41-ce1b099188ea4c19bf64124c059529e8/full-samples.json) · [合并日志](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T185937Z-gpu41-ce1b099188ea4c19bf64124c059529e8/merge.log)

## 首轮 GQA 与 250 题的执行和验收

- 资源 `ready`，最高里程碑 `bounded-repro-verified`，最近一次正式评测 `passed`。两套 13B 权重合计 52.86 GB，固定 revision 下逐文件核验 Git blob 或 SHA-256。主库直连超时后使用可续传镜像。实际导入的 Fourier 和评测文件与固定源码归档逐字节一致。[权重锁](weights.lock.json) · [环境](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/pip-freeze.txt) · [源码核对](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/upstream-audit.log) · [资产核验](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/assets-verification.log) · [两臂下载日志](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/download/)
- RTX 3090 每任务两张，40 个 decoder 层按 20/20 切分。视觉塔、projector、词嵌入、final norm 和输出头在逻辑卡 0。两臂均为 FP16、SDPA，matmul 与 cuDNN 的 TF32 设置为 true。原版 LLM 装载为 0 缺失、0 多余，F144 的 391 个多余键均属于 checkpoint 内嵌视觉塔。两臂实际加载同一固定 CLIP 快照，视觉参数缺失与形状不匹配均为 0。[原版放置及加载键](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/jobs/smoke-vanilla-0/attempt-0001/model.json) · [F144 放置及加载键](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/jobs/smoke-f144-0/attempt-0001/model.json)
- 冒烟的五组配对输入包含非方图。两臂 ViT 均输出 576 个 patch，projector 后送入 LLM 的视觉 token 为 576 / 144。所有冒烟回答均非空，复核了 prefill 和随后一个 cached decode 步的有限 logits、跨卡 KV 的设备和形状。[GQA 冒烟](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/smoke-gqa-paired.jsonl) · [OCRBench 冒烟](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/smoke-ocrbench-paired.jsonl)
- GQA 两臂各完成 12,578 个唯一 ID，原生重评分得 7,959 / 7,884。原版与 F144 分别距论文 −0.02285 / −0.01913 pp，通过每臂绝对偏差 2 pp 的门槛。调度器随后直接启动四个 OCRBench 分片，最终核对了全部 250 个原始 ID、题面、标签、源图 RGB 哈希、输入像素和评分。[GQA 验收](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/gqa-acceptance.json) · [OCRBench 验收](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/ocrbench-acceptance.json) · [调度日志](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/dispatch.log)
- 14 个正式 attempt 均成功。GQA 从派发到验收约 33 分 47 秒，OCRBench 约 2 分 33 秒。正式工人进程实际分卡墙钟合计 4.76 GPU·h，逻辑卡 0/1 的 PyTorch 峰值 allocated 最大值为 13.75 / 12.50 GiB。临时 7B 作业的预测及交接记录存于同一运行目录。续跑用冻结配置与原始 ID 检查事务进度，已用强制中断实测和 7B GQA 实际续跑各核验一次。[断点测试](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/restart-check-complete.log) · [命令、卡号、attempt 与哈希](results/runs/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583.json) · [源码快照](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/run-source.tar.gz)

## 按原始 ID 的规模对照

gpu41 的 7B 复核在目标两类题上复得 gpu39 的正确数和双向转移数。四臂逐题检查了相同问题、参考答案和源图。异形文字的 13B 原版比 7B 原版多答对 4 题，距满分仍有 8 题。7B 有 4 道改对题，13B 对其中 3 道双臂均答对，对另一道（86）由对变错。13B 的净差由各 1 道改对和改错抵消，单题对应 2 pp，两题对应 4 pp。[gpu41 7B 逐题](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/temporary-7b-ocrbench/target-slice-paired.jsonl) · [跨规模转移](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/analysis/paired-review.json)

场景问答的 13B 原版和 F144 均比各自 7B 多答对 2 题，净差在两个规模均为 −16 题。变错题有 9 道重叠，另有 15 道仅在 7B 变错、11 道仅在 13B 变错。结果覆盖两套官方发布权重及其压缩路径，结论限于此 250 题切片、同规模原版参照和 576→144 的预算。[7B / 13B 主表](../E002-llava-fourier-budget-sweep/REPORT.md#7b--13b-质量对照) · [13B 逐题预测和判分](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/ocrbench-ocrbench-paired.jsonl)

## 代表例

各例核对了原图和参考标签，再查原生 scorer 对小写化后连续参考短语的命中。点击原始 ID 可看原图，表中回答为保存的原始文本。

| 原始 ID | 子类 | 参考答案 | 13B Vanilla | 13B F144 | 原生分转移 | 原图与判分核查 |
| --- | --- | --- | --- | --- | --- | --- |
| [78](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/analysis/case-images/doc-78.png) | 异形文字 | DAVIDSON | The word "Davison" is written in the image. | The word "DAVIDSON" is written in the image. | 0→1 | 原图斜排 Davidson。Vanilla 漏掉第二个 d，F144 命中 DAVIDSON。 |
| [86](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/analysis/case-images/doc-86.png) | 异形文字 | CORNERS | The image shows the word "Corners" written in red. | The word "Cornerers" is written in the image. | 1→0 | 原图是 CORNERS。Vanilla 命中，F144 多写 er，Cornerers 无连续 CORNERS。 |
| [333](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/analysis/case-images/doc-333.png) | 场景问答 | American | The word "America" is written on the airplane. | The word "American" is written on the airplane. | 0→1 | 机身喷涂 American。Vanilla 漏尾字母 n，F144 命中 American。 |
| [340](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/analysis/case-images/doc-340.png) | 场景问答 | One way | The bottom sign says "One Way." | The bottom sign says "STOP." | 1→0 | 同杆上牌写 STOP，下牌写 ONE WAY。题问下牌，F144 读到了上牌。 |
| [477](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/analysis/case-images/doc-477.png) | 场景问答 | Klaudeen Hansen | Hansen | Klaudeen Hansen | 0→1 | 封面底部署名 KLAUDEEN HANSEN。Vanilla 只给姓，原生规则需要完整标注串，F144 给出全名。 |
| [481](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/analysis/case-images/doc-481.png) | 场景问答 | Steven N. Meyers | Steven N. Meyers | Steven Meyers | 1→0 | 封面下缘署名 Steven N. Meyers。F144 省略中间首字母 N.，未命中连续完整标注串。 |

[六例的匹配短语、原图 SHA-256 和 7B 回答](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/analysis/reviewed-cases.json)

## 证据入口

[GQA 原始题目清单](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/gqa-samples.json) · [GQA 配对输出](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/gqa-gqa-paired.jsonl) · [OCRBench 250 题清单](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/ocrbench-samples.json) · [OCRBench 配对输出](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/ocrbench-ocrbench-paired.jsonl) · [原始运行目录](ssh://gpu41/home/zengzx/vtc-runs/fourier-llava/E006/20261209T172810Z-gpu41-7cfe70ab49c64eb9816a60775b1d9583/) · [结构化验收](results/acceptance.json) · [指标 CSV](results/metrics.csv)

收尾自审由执行者完成。实质核对覆盖 Table 3、原生评分、两向转移、同图证据和结论边界。结构核对覆盖数据与权重版本、冻结 ID、命令、源文件哈希、Run 和报告链接。
