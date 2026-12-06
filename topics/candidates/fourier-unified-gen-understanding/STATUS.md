---
topic_id: "fourier-unified-gen-understanding"
category: "candidate"
status: "paused"
execution_milestone: "not-run"
started: "2026-12-01"
updated: "2026-12-01"
title: "路线 4 · 统一理解与生成"
next_step: "保留单卡保真探针，等待达到恢复主实验的条件。"
---

# 路线 4 · 统一理解与生成 · 当前状态

**当前处置** **暂缓**（V2 多卡主实验）

**执行与资源** `not-run` · 资产 `requirements-listed`，训练链 `blocked`

**起点**：将频域正交主干推广至统一理解–生成 MLLM（4A）与高分 DiT 加速（4B）。**演变**：V1 被 *SPEED/AViTS* 与 128 项 2×2 Haar=4 空间均值恒等击穿（`P=2`）而永久终止；V2 课题内转向长视频 DiT（S3，Wan2.2-5B 共动外观生成），但双精度复验（误差 ≤2.0×10⁻¹⁵）证实时域空间滤波与时间 DCT 逐项等价，仅余“按相对局部头的边际纠错收益分配全局槽”，且 W4 查出 5B 训练链未实现、四臂仅优化步即 89–267 GPU·h，W3 复议将 T 降至 2 并判暂缓（L3，`V=3.30, P=3, T=2`）。**后续/复用**：保留 1×80GB 物理保真探针（2–6 GPU·h）及受限先导恢复门槛；“边际纠错路由”原则与长视频资产可独立复用。[V2 导读](literature/READABLE-GUIDE-V2.md) · [V2 协议](designs/03-SCALE-EXPERIMENTS-V2.md)

[迁移前的权威状态与审查记录](history/versions/STATUS-V2.md)
