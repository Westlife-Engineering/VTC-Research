---
experiment_id: E001
topic_id: fourier-anomaly-detection
title: 工业微小缺陷需要多少分辨率？
stage: P0–P3 已完成
finding: 保留 M 档。高清直接取样相对放大对照提升像素 AP，微小图召回未可靠提高
next_step: 按计划停止，保留完整曲线和误报边界
---

# 工业微小缺陷需要多少分辨率？

冻结 Qwen2.5-VL-7B，区分输入几何、源图细节和编码位置数对微小缺陷召回的影响。开发选定 M，确认集两库等权的微小召回 26.29%、误报率 8.02%、视觉 P50 为 231 毫秒。两库的升档变化方向相反。

- [实验报告](REPORT.md) · [P0 准备报告](PREPARATION.md) · [数据分母与历史暴露](P0.md) · [运行手册](RUNBOOK.md)
- [三类首轮](P2a.md) · [七类选档](P2b.md) · [诊断和计时](DIAGNOSTICS.md) · [交互查看](results/explorer.html) · [完整数据字典](results/README.md)
- [执行计划](PLAN.md) · [冻结锁](results/p0.lock.json) · [Run 摘要](results/runs.jsonl) · [验收](results/acceptance.json)
- [实验矩阵](fad/protocol.py) · [预处理](fad/geometry.py) · [模型](fad/model.py) · [像素 AP](fad/pixel.py) · [配对统计](fad/stats.py) · [调度入口](fad/run.py)
