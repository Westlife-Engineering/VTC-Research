---
topic_id: "marginal-error-routed-video-dit"
category: "candidate"
status: "paused"
execution_milestone: "not-run"
started: "2026-12-01"
updated: "2026-12-02"
title: "后 Fourier 路 2 · 边际纠错双速长视频"
next_step: "先验证真实草稿计时、锚收益与逐层 K，再复议主轮。"
---

# 后 Fourier 路 2 · 边际纠错双速长视频 · 当前状态

**当前处置** **暂缓**（5B 主轮与 4–8 卡扩展）

**执行与资源** `not-run` · 资源 `requirements-listed`（候选训练器待实现）

Tier 1–2 形成一个 L3 方法（V=3.15, P=3, T=3）：对固定局部头学习等槽换位的成片纠错收益。MPEG-Diffusion 和 RelayVSR 已覆盖选区/锚点补全。官方 1.3B 的 50 步预演超过 5s/10s 两倍示例的仅采样余量 15/69 s，Wan 短序列训练路径待实现。保留 1×80GB、2.06–12 GPU·h 的单卡探针；真实草稿计时、真实锚净收益和逐层 K 验证通过后才恢复主轮。[导读](literature/READABLE-GUIDE.md) · [实验协议](designs/03-EXPERIMENTS-AND-SCALING.md)

[迁移前的权威状态与审查记录](history/versions/STATUS.md)
