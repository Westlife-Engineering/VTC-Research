---
topic_id: fourier-anomaly-detection
title: Fourier Anomaly Detection
category: project
status: active
execution_milestone: bounded-repro-verified
started: '2026-12-25'
updated: '2026-12-26'
next_step: E001 已收尾，保留 M 参考基线，后续研究方向待定。
---

# 状态

2026-12-26 · **E001 已完成 P0–P3，保留 M 档。** 固定 M 正常参考和第 16 块时，升至 H 在 A2 新类别与 Real-IAD 同类新工件上的效果相反。两库等权，M 的微小召回为 26.29%，实测误报率 8.02%。H 相对同网格 U 的像素 AP 提高 1.17 点，微小召回未获得可靠改善。当前结果不支持统一升档，也不足以承诺低档不劣。[结论与边界](FINDINGS.md) · [报告](experiments/E001-resolution-sensitivity/REPORT.md) · [证据](experiments/E001-resolution-sensitivity/results/README.md)

本次 Tier 3 的有界验证仅指当前锁定的本地对照。资源在执行时为 `ready`，最近一次运行 `passed`，gpu41 的实验进程已经结束。两库均非外部盲测，未跑频域方法、路由或训练。研究保持 active，当前不追加实验。

## 决策历史

- 2026-12-25　从频域方法筛选转向先检验输入分辨率。P0 后按指示暂停，获准继续后完成流程检查和[三类首轮](experiments/E001-resolution-sensitivity/P2a.md)。
- 2026-12-26　[七类开发](experiments/E001-resolution-sensitivity/P2b.md)锁定 M，随后完成留出确认，按协议停止。P2b 短答计时及以后只在 0 号卡运行，CPU 读出并发经等值核验。[执行记录](experiments/E001-resolution-sensitivity/DIAGNOSTICS.md)
