# V2 Stage 2A · 4090 实测与预算停靠

## 2026-12-03 · 两库全量质量诊断完成

OCRBench 1,000 题原生 783 → 719，HME100k 大小写复算 799 → 731。DocVQA validation 5,349 题官方 ANLS ×100 为 92.701 → 85.126。两库共 6,349 条配对记录，分桶与每库 25 条退步例均已验收。按用户指令停在质量诊断，等待审查。

| 全量逐题转移 | 均满分 | 满分→未满 | 未满→满分 | 均未满 |
|---|---:|---:|---:|---:|
| OCRBench 原生 | 682 | 101 | 37 | 180 |
| DocVQA ANLS=1 | 3,843 | 785 | 123 | 598 |

DocVQA 连续 ANLS 降低 895 题，持平 4,270 题，提高 184 题。按源图等权，OCRBench 每图视觉 token 为 656.79 → 281.15（930 张图），DocVQA 为 2,171.05 → 954.31（1,286 页）。每题两臂 prompt、真值、输入张量哈希和压缩前网格已对齐。以下旧版报告保留 2,614 题中断现场。

[全量汇总](s2a-diagnostics/summary.json) · [分桶](s2a-diagnostics/strata.csv) · [每库 25 个退步例](s2a-diagnostics/examples.json)；逐题 JSONL 位于仓外 `/root/autodl-tmp/vtc-lmms-clean/logs/s2a-diagnostics/`。

2026-12-03，AutoDL 北京 B 区单卡 RTX 4090。4 个全量任务中，OCRBench 两臂与 DocVQA W0 完成。DocVQA W1 留下 2,614 条完整回答，随后按 3.5 小时总预算停靠。独立延迟与分辨率压力测试排在质量任务之后，本轮无实测数值。以下质量结果标记为 local-measurement。

## 全量结果

| 评测口径 | 分母 | W0 Vanilla | W1 Fourier-0.67 | W1−W0 |
|---|---:|---:|---:|---:|
| OCRBench 原生命中 | 1,000 | 783 | 719 | −64 |
| OCRBench 仅修复 HME100k 大小写，复用同一批回答 | 1,000 | 799 | 731 | −68 |
| DocVQA validation，原生 ANLS ×100 | 5,349 | 92.701 | 全量未完成 | 待定 |

每个库、每个臂各做 4 题冒烟后才启动全量。两库均用固定提交的原生 Chat 适配器，W0/W1 各自在独立进程内运行。BF16、SDPA、batch size 1、共享 W0 处理器，像素上下限 200704 和 1806336。为保留硬截止前的回答，DocVQA W1 另加了原生 CLI 的 `--verbosity DEBUG`；启动器已经恢复 Stage 1 的 SHA-256。

### OCRBench 细类

| 历史原生细类 | 分母 | W0 命中 | W1 命中 | 对→错 | 错→对 |
|---|---:|---:|---:|---:|---:|
| Text Recognition | 300 | 241 | 247 | 9 | 15 |
| Regular Text Recognition | 50 | 48 | 48 | 1 | 1 |
| Irregular Text Recognition | 50 | 42 | 46 | 0 | 4 |
| Artistic Text Recognition | 50 | 45 | 47 | 1 | 3 |
| Handwriting Recognition | 50 | 26 | 30 | 1 | 5 |
| Digit String Recognition | 50 | 33 | 28 | 6 | 1 |
| Non-Semantic Text Recognition | 50 | 47 | 48 | 0 | 1 |
| Scene Text-centric VQA | 200 | 176 | 167 | 15 | 6 |
| Doc-oriented VQA | 200 | 158 | 134 | 30 | 6 |
| Key Information Extraction | 200 | 178 | 144 | 37 | 3 |
| Handwritten Mathematical Expression Recognition | 100 | 30 | 27 | 10 | 7 |
| Final Score | 1000 | 783 | 719 | 101 | 37 |

Text Recognition 是六个识别细类的小计。原生 HME100k 命中 30 → 27，按大小写修复后为 46 → 39。OCRBench 总分的主要下降来自 Key Information Extraction（−34）与 Doc-oriented VQA（−24）。

## 逐题配对与视觉 token

| 题集 | 分母 | 对→对 | 对→错 | 错→对 | 错→错 |
|---|---:|---:|---:|---:|---:|
| OCRBench 历史原生 | 1000 | 682 | 101 | 37 | 180 |
| OCRBench 大小写修复 | 1000 | 693 | 106 | 38 | 163 |
| DocVQA W1 已完成前缀，ANLS=1 | 2614 | 1863 | 414 | 57 | 280 |

| 题集 | 去重图/页数 | 源图等权 #I（W0 → W1） | 逐题等权 #I（W0 → W1） |
|---|---:|---:|---:|
| OCRBench 全量 | 930 | 656.79 → 281.15 | 679.34 → 291.30 |
| DocVQA 全量 W0 | 1,286 | 2171.05 | 2185.95 |
| DocVQA 已配对前缀 | 992 | 2168.16 → 952.96 | 2186.49 → 960.42 |

DocVQA 在同一批 2,614 题上的 ANLS ×100 为 93.092 → 84.720。这是原生 Chat 按任务 prompt 排序后执行的前缀，题目构成有顺序偏差。W0 的全量官方分数仅与未来 W1 的全量官方分数对表。

逐题使用 doc_id 还原原生 Chat 顺序，核对输入像素张量 SHA-256、压缩前网格与任务 prompt。OCRBench 原始分片以源图字节 SHA-256 去重，同时对参考答案及两臂 native samples 逐条比对，32 题额外在 CPU 重建张量。DocVQA 使用 UCSF 文档 ID 与页码去重，W1 中断前的原生 DEBUG 日志含实际 prompt、原始回答与清洗回答。参考答案从与 W0 相同的固定分片读取；W1 的全量原生 sample 文件尚未生成。

### 错例、分桶与原始输出

- OCRBench 的逐题表使用历史计分列选错例，并保留修复后的分数。 全部配对（AutoDL `/root/autodl-tmp/vtc-lmms-clean/logs/s2a-ocr-complete/ocrbench-paired.jsonl`） · [各桶分母与双向转移](s2a-ocr-complete/strata.csv) · [典型错例](s2a-ocr-complete/examples.json) · [来源和两种评分](s2a-ocr-complete/summary.json) · 完整原始输出和命令（AutoDL `/root/autodl-tmp/vtc-lmms-clean/tmp/s2a-ocr-complete.tar.gz`）
- DocVQA 的部分配对按 W0 满分、W1 未满分筛选错例。 配对回答（AutoDL `/root/autodl-tmp/vtc-lmms-clean/logs/s2a-docvqa-partial/paired.jsonl`） · [分桶](s2a-docvqa-partial/strata.csv) · [典型错例](s2a-docvqa-partial/examples.json) · [连续 ANLS 差分直方图](s2a-docvqa-partial/summary.json) · W0 全量原生输出（AutoDL `/root/autodl-tmp/vtc-lmms-clean/tmp/s2a-docvqa-W0.tar.gz`） · W1 已完成的原生回答与 trace（AutoDL `/root/autodl-tmp/vtc-lmms-clean/tmp/s2a-docvqa-W1-partial.tar.gz`）

## 资源与复核

原生 CLI 的墙钟包含模型加载、推理、逐题视觉哈希和计分。OCRBench W0 / W1 分别为 15 分 07 秒 / 14 分 44 秒，峰值 allocated 为 7.83 / 7.62 GiB。DocVQA W0 为 1 小时 58 分 18 秒，峰值 allocated 为 7.84 GiB。W1 中断时 trace 已记录 2,615 个视觉前向，其中 2,614 题已产出回答。末题只计入原始 trace，配对表分母为 2,614。进程中断前尚未写出最终峰值显存。

在这 2,614 题上，连续 ANLS 有 470 题降低、82 题提高、2,062 题持平。例如，题目询问当年本土原料占比时，W0 回答参考值 20.77%，W1 回答 79.23%。样本不能确认这一错读由哪一步视觉运算引起。

本轮首检至关账检查 208.22 分钟，系统盘项目目录净新增 0.0000 GiB，数据盘项目目录净新增 3.4872 GiB。结束时 GPU 计算进程列表为 空。各原生 CLI 命令见上述原始输出包内的 command.txt。

[启动与预算保护](stage2_eval.py) · [CPU 配对与计分](stage2_diagnose.py) · [中断前缀恢复](s2a_partial_docvqa.py) · [七个分片 SHA-256](s2a-assets.json) · [关账快照](s2a-resources.json) · [独立测速脚本，GPU 未运行](profile_latency.py) · [五段汇总脚本](profile_summary.py)
