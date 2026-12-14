# R1　作者路径与历史回归

执行[总计划 §2、§3、§5、§6.1](../../../../surveys/block-local-freq-spatial-vtc/designs/06-GPU41-INDUSTRIAL-ROUTING/PLAN.md)。历史父证据为[发布质量](../../../../surveys/block-local-freq-spatial-vtc/experiments/REPORT-GPU41.md)与[完整 POPE](../../../../surveys/block-local-freq-spatial-vtc/experiments/REPORT-GPU41-LATENCY.md)。先验证旧批次总体清单和 S²Prune 的补丁哈希。稳定性测试在内存中将相同八题及其余分片的选点、答案、分数同历史对齐，只留摘要和差异编号。正式推理独立生成逐题证据。

固定同一 7B BF16 eager、B1、672 方形直缩、作者提示与贪心规则。MMBench EN dev、POPE adversarial 各做 576、64、192。TextVQA val 做 576、192。通用开发组取图像 SHA-256 为键的哈希顺序，POPE 32 图、TextVQA 64 图均保留组内所有问题。前八条 MMBench 只接线。原图、问题、候选项与答案逐一对齐，分片为同图 SHA-256 首 12 位十六进制取模 24。未截断生成记录保留原始 argmax，评分走原函数。八种工作点完成小试后释出正式分片。

验收以预算、ID、答案解析、全层 KV 及原生前向一致性为准。旧分差不按论文数值调参。全项目预算共用，不训练。可复核入口见 `prepare.py`、`stability.py`、`replay.py`，实际命令与快照以 Run 为准。
