# Fourier 实验记录

## 2026-12-03 · V2 Stage 2A 按预算停靠

OCRBench 原生 783 → 719 / 1000（对→错 101，错→对 37），仅修正 HME100k 后 799 → 731。DocVQA W0 全量 ANLS 92.701/100；W1 完成 2,614/5,349，保留同题前缀，不报全量分。3.5 小时预算停靠，测速与上探尚无 GPU 测量。两库质量、错例与脚本见[实测报告](experiments/v2-lmms-clean/STAGE-2A-REPORT.md)。

## 2026-12-03 · V2 Stage 0–1 完成，停在两库对账点

MME 2148.43 → 2127.02（-21.41 原始分），TextVQA val 78.49 → 76.24（-2.25 个百分点）。 MME 两臂偏差分别为 +10.13 和 +16.22 分，方向与论文一致，满足预设继续条件。TextVQA 两臂偏差为 +0.89 和 +0.14 个百分点，论文的两臂差为 −1.50 个百分点。 MME 每图压缩 56.70%，TextVQA 每图压缩 57.10%。Table 4 给出的 553 → 236（−57.3%）是论文汇总均值，未披露这两库各自的绝对 #I。 [对账表、命令与原始日志定位](experiments/v2-lmms-clean/RUN-REPORT.md)

本轮自首个远端资源核查至最后一个 CLI 结束用时 138:03（分:秒）。系统盘目录新增 1.42 GiB，数据盘目录新增 4.73 GiB。

## 2026-12-03 V1 旧实验已清空，等待 V2 Stage 0–1 启动

W0、W1 与 DocVQA、OCRBench、RefCOCO 数据已迁入 `/root/autodl-tmp/vtc-lmms-clean/`，34 个文件逐项校验通过。V2 环境待建，执行里程碑为 `not-run`。[V2 计划](experiments/GPT-EXP-PLAN-V2.md) · [版本取证](experiments/v2-lmms-clean/EVAL-VERSION-AUDIT.md)
