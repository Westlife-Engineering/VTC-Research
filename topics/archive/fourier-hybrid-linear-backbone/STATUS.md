---
topic_id: "fourier-hybrid-linear-backbone"
category: "archive"
status: "terminated"
execution_milestone: "not-run"
started: "2026-12-01"
updated: "2026-12-01"
title: "路线 2 · 频域记忆与混合线性骨干"
next_step: "当前 V2 方法终止。长视觉上下文仍可复用缓存账本。"
---

# 路线 2 · 频域记忆与混合线性骨干 · 当前状态

**当前处置** **已终止**（限当前 V2 方法）

**执行与资源** `not-run` · 资源 `requirements-listed`

**起点**：结合频域主干与[总版图方向 3](../../../knowledge/landscapes/2026-vtc-landscape.md)（Qwen3.5 等 GDN+Full 混合架构），研究线性层抗冲刷与 Full 层 KV 分工。**演变**：V1 2B 冻结短图回写（暂缓）已由 V2 排除；V2 升至 9B–35B、16K–128K 长上下文并提 GDN 四带写入+读回选位+Full 残差，但 Phase 3 检出 *DeltaS* 同宿主占坑（宽命题红灯），且代数与算账证明写后读回等于本页四带+旧态投影、128 页显式表仅 0.141 MiB、Full 存残差不省字节，判 L2 / Scope Fail 终止当前方法（跳过 W4，描述分 `V=2.60`）。**后续/复用**：**未否定长视觉上下文缓存压缩上位问题**；三宿主五档账本、0.141 MiB 显式表底线与公平干预对照可直接复用。[V2 导读](literature/READABLE-GUIDE-V2.md) · [V2 裁决](literature/02-SCALE-METHODS-AND-VERDICT-V2.md)

[迁移前的权威状态与审查记录](history/versions/STATUS-V2.md)
