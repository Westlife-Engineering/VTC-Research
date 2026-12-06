---
topic_id: "fourier-channel-space-asymmetric"
category: "candidate"
status: "pending"
execution_milestone: "not-run"
started: "2026-12-01"
updated: "2026-12-01"
title: "路线 3 · 通道与空间非对称压缩"
next_step: "等待研究者决定是否开展 Tier-P。"
---

# 路线 3 · 通道与空间非对称压缩 · 当前状态

**当前处置** **待拍板**（V2 建议 Tier-P，未授权）

**执行与资源** `not-run` · 资源 `requirements-listed`（双支 runner 待实现）

**起点**：打破全通道等带宽假设，探索通道–空间非对称频域压缩原语。**演变**：V1 冻结末层 3×3 PCA 打包（`V=3.30`）已封存；V2 接入[总版图方向 6](../../../knowledge/landscapes/2026-vtc-landscape.md) ViT 早压阿姆达尔墙，在 Qwen3-VL ViT 第 8 层后分叉（4×4 宽支 + 128 维 7-AC 窄支）并按需 1 父拆 4 独立子地址，A4 终审为 L3（`V=3.40, P=4, T=2`），建议推进 4×80GB Tier-P（116 GPU·h），Tier-S（1,088–1,160 GPU·h）有条件挂起。**卡点/后续**：尚待研究者/导师拍板并获 Tier 3 授权；2M 像素估算 TTFT 157.9 ms 略慢于等槽缩图 149.0 ms，且可学习空间打包数学上包含 DCT，须在等实测 TTFT 与同训空间对照下过 ≥+2 点门槛。[V2 导读](literature/READABLE-GUIDE-V2.md) · [V2 协议](designs/03-SCALE-EXPERIMENTS-V2.md)

[迁移前的权威状态与审查记录](history/versions/STATUS-V2.md)
