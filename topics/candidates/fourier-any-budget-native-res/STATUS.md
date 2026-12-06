---
topic_id: "fourier-any-budget-native-res"
category: "candidate"
status: "paused"
execution_milestone: "not-run"
started: "2026-12-01"
updated: "2026-12-01"
title: "路线 1 · 可变预算与原生分辨率"
next_step: "保留多页先导及止损条件，主训练暂缓。"
---

# 路线 1 · 可变预算与原生分辨率 · 当前状态

**当前处置** **暂缓**（V2 主训练）

**执行与资源** `not-run` · 资源 `requirements-listed`（runner 待实现）

**起点**：攻克单图 Fourier 逐预算重训、原生 Qwen 接口失配与读字退化。**演变**：V1 冻结形变+iDCT/QR（`V=3.15`）已入 V2 黑名单；V2 放宽训练并改做多页实 Fourier 系数流直读+零重算尾部追加 KV+模板双界路由，A4 终审为 Conditional L3（`V=3.15, P=3, T=3`），因空间紧界在小支撑反例占优且 S-wide 估 886–1,562 A100 GPU·h，复议维持暂缓主训练。**后续/复用**：保留有停止条件的 2×80GB 7B 否证性 Pilot（≤46 GPU·h），须先在自然多页题击败局部精读与空间/Walsh 对照再议扩规模；文献与 Qwen 接口可复用。[V2 导读](literature/READABLE-GUIDE-V2.md) · [V2 协议](designs/03-V2-SCALE-EXPERIMENTS-V2.md)

[迁移前的权威状态与审查记录](history/versions/STATUS-V2.md)
