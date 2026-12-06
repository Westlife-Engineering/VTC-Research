# Fourier 实验记录

## 2026-12-03 · 单页分辨率阶梯待实测

按用户决定，测速范围收敛到同一 DocVQA 页的五个常规像素预算，W1 固定 ratio=2/3。记录分段延迟、端到端延迟及各档峰值显存。等待 GPU 测速指令。 [V2 实验计划](plans/GPT-EXP-PLAN-V2.md)

## 2026-12-03 · 两库全量质量诊断完成

OCRBench 1,000 题原生 783 → 719，HME100k 大小写复算 799 → 731。DocVQA validation 5,349 题官方 ANLS ×100 为 92.701 → 85.126。两库共 6,349 条配对记录，分桶与每库 25 条退步例均已验收。按用户指令停在质量诊断，等待审查。 [全量结果与逐题诊断入口](../experiments/E001-qwen-fourier-reproduction/STAGE-2A-REPORT.md)

## 2026-12-03 13:23 · DocVQA W1 全量重跑已启动

单卡 RTX 4090 从头运行 5,349 题。原生 Chat 使用默认日志级别。评测成功并验证 5,349 条原生样本后，后台顺序执行 OCRBench 与 DocVQA 两库 CPU 诊断。运行记录位于仓外 `logs/s2a-docvqa-restart-20261203T052337Z/`；旧 W1 目录完整移至 `logs/archive/20261203T052337Z/s2a-full-docvqa_val-W1/`，四个文件 SHA-256 均已复核。

## 2026-12-03 · 服务器仓库整理完成

服务器仓库已对齐 GitHub main 的 `29e759f`，V2 项目脚本和插件已归位，原生成果、环境与重资产留在仓外。已通过离线 CLI 入口和 Git 忽略规则核验。本次仅完成目录整理，DocVQA W1 全量与独立测速等待下一步指令。 [迁移记录](../experiments/E001-qwen-fourier-reproduction/SERVER-LAYOUT.md)

## 2026-12-03 · V2 Stage 2A 按预算停靠

OCRBench 原生 783 → 719 / 1000（对→错 101，错→对 37），仅修正 HME100k 后 799 → 731。DocVQA W0 全量 ANLS 92.701/100；W1 完成 2,614/5,349，保留同题前缀，不报全量分。3.5 小时预算停靠，测速与上探尚无 GPU 测量。两库质量、错例与脚本见[实测报告](../experiments/E001-qwen-fourier-reproduction/STAGE-2A-REPORT.md)。

## 2026-12-03 · V2 Stage 0–1 完成，停在两库对账点

MME 2148.43 → 2127.02（-21.41 原始分），TextVQA val 78.49 → 76.24（-2.25 个百分点）。 MME 两臂偏差分别为 +10.13 和 +16.22 分，方向与论文一致，满足预设继续条件。TextVQA 两臂偏差为 +0.89 和 +0.14 个百分点，论文的两臂差为 −1.50 个百分点。 MME 每图压缩 56.70%，TextVQA 每图压缩 57.10%。Table 4 给出的 553 → 236（−57.3%）是论文汇总均值，未披露这两库各自的绝对 #I。 [对账表、命令与原始日志定位](../experiments/E001-qwen-fourier-reproduction/RUN-REPORT.md)

本轮自首个远端资源核查至最后一个 CLI 结束用时 138:03（分:秒）。系统盘目录新增 1.42 GiB，数据盘目录新增 4.73 GiB。

## 2026-12-03 V1 旧实验已清空，等待 V2 Stage 0–1 启动

W0、W1 与 DocVQA、OCRBench、RefCOCO 数据已迁入 `/root/autodl-tmp/vtc-lmms-clean/`，34 个文件逐项校验通过。V2 环境待建，执行里程碑为 `not-run`。[V2 计划](plans/GPT-EXP-PLAN-V2.md) · [版本取证](../experiments/E001-qwen-fourier-reproduction/EVAL-VERSION-AUDIT.md)
