# E001 运行证据

运行登记覆盖 MME、TextVQA、OCRBench、DocVQA 和单页测速。DocVQA W1 的 2,614 题预算停靠与后续 5,349 题全量结果各有一条记录。OCRBench 历史原生分数与 HME100k 大小写修复复用同一批预测，分别登记。

OCRBench 的既有本机副本保存在研究者 Windows 工作区 Git 忽略的 `data/vtc-evidence/fourier-backbone-landscape/s2a-ocr-complete.tar.gz`。对副本复核 SHA-256，按 doc_id 配齐两臂 1,000 条题目，逐题核对输入和参考答案并重聚合原生计分，得到 W0 783、W1 719。副本包含预测、trace、命令、原生结果和配对记录。2026-12-07 复查时，已登记的 SSH 端口仍拒绝连接，当时有 11 条 Run 的关键证据待备份。 [OCRBench 原始紧凑记录](../s2a-ocr-complete/summary.json) · [全量配对汇总](../s2a-diagnostics/summary.json)

## 2026-12-15　Windows 历史证据补档

从迁移前的本机目录回收两份 DocVQA 原始归档，存入 Git 忽略的 `data/vtc-evidence/fourier-backbone-landscape/`。归档从目标路径重新读取并核对 SHA-256。登记保留 AutoDL 源 URI，新增本机持久化 URI、字节数和复核日期。15 条 Run 中现有 6 条关键证据已持久化，9 条仍待备份。

| 原始归档与登记 | SHA-256 | 回读核验 |
|---|---|---|
| [W0 全量](runs/legacy-autodl-s2a-full-docvqa-val-w0.json) · `s2a-docvqa-W0.tar.gz` | `d73557fd1a9449bff1efd9d84a276f83e9d1123aa7ece2051641d6ebcf23615c` | 5,349 个唯一 doc_id，逐题 ANLS 均值与既有汇总在 1e−13 内一致。另含原生命令、结果、日志和 trace |
| [W1 预算中断](runs/legacy-autodl-docvqa-w1-budget-stop.json) · `s2a-docvqa-W1-partial.tar.gz` | `b060d82000c321d7a4be68a69c31c0193684aae123985907b443821c319e92e4` | 2,615 条含图像的 trace，2,614 条已完成配对，双臂逐题均值与历史前缀一致。包内摘要与[历史摘要](../s2a-docvqa-partial/summary.json)一致 |

[W1 全量 5,349 题](runs/legacy-autodl-s2a-full-docvqa-val-w1.json)及[全量配对分析](runs/legacy-autodl-docvqa-val-pair-analysis.json)仍待补档。另保留 `s2a-driver.log`、`smoke-w0-trace.jsonl`、`smoke-w1-trace.jsonl`，两份 smoke 仅有 trace，未据此修改完整 Run 的持久化状态。旧 PPT 制作素材和预览位于同目录的 `legacy-ppt-assets/`。OCRBench 与 DocVQA 的两份散装配对文件已逐字节核对到相应归档成员。
