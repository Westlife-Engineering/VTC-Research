# V2 RESULTS

## 2026-12-03 · 两库全量质量诊断完成

OCRBench 1,000 题原生 783 → 719，HME100k 大小写复算 799 → 731。DocVQA validation 5,349 题官方 ANLS ×100 为 92.701 → 85.126。两库共 6,349 条配对记录，分桶与每库 25 条退步例均已验收。按用户指令停在质量诊断，等待审查。 [全量结果与逐题诊断入口](experiments/v2-lmms-clean/STAGE-2A-REPORT.md)

## 2026-12-03 · V2 Stage 2A 按预算停靠

OCRBench 原生 783 → 719 / 1000（对→错 101，错→对 37），仅修正 HME100k 后 799 → 731。DocVQA W0 全量 ANLS 92.701/100；W1 完成 2,614/5,349，保留同题前缀，不报全量分。3.5 小时预算停靠，测速与上探尚无 GPU 测量。两库质量、错例与脚本见[实测报告](experiments/v2-lmms-clean/STAGE-2A-REPORT.md)。

V1 旧实验代码与结果因配置与版本混杂已于 2026-12-03 清空，统一从 V2 `lmms-eval@9a895c44` 重来

## 2026-12-03 Stage 2A 登记
比较 W0 与 W1 在固定 OCRBench test 和 DocVQA validation 的官方得分与双向逐题变化。预测压缩后视觉 token 减少，细字与公式可能出现损失；以配对分数和桶内分母检验。独立固定长度测速比较 LLM prefill、TTFT 与干净端到端。预算为单 RTX 4090、3.5 小时、系统盘新增 1 GiB、数据盘新增 5 GiB。
