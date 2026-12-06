# E001 运行证据

运行登记覆盖 MME、TextVQA、OCRBench、DocVQA 和单页测速。DocVQA W1 的 2,614 题预算停靠与后续 5,349 题全量结果各有一条记录。OCRBench 历史原生分数与 HME100k 大小写修复复用同一批预测，分别登记。

OCRBench 的既有本机副本保存在研究者 Windows 工作区 Git 忽略的 `data/vtc-evidence/fourier-backbone-landscape/s2a-ocr-complete.tar.gz`。对副本复核 SHA-256，按 doc_id 配齐两臂 1,000 条题目，逐题核对输入和参考答案并重聚合原生计分，得到 W0 783、W1 719。副本包含预测、trace、命令、原生结果和配对记录。其他 AutoDL 产物仍按历史路径登记为待持久化，2026-12-07 复查时，已登记的 SSH 端口仍拒绝连接，11 条 Run 的关键证据待备份。旧实例或磁盘恢复访问时再补档。 [OCRBench 原始紧凑记录](../s2a-ocr-complete/summary.json) · [全量配对汇总](../s2a-diagnostics/summary.json)
