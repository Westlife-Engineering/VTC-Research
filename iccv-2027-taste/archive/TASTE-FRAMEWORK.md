# ICCV Taste 指标评估框架（面向 VTC 选题与投稿校准）

> **用途**：将模糊主观的“顶会 Taste / 喜欢理论还是工程”转化为**可观测、可对比、可证伪的量化与定性指标体系**，供 GPT 执行大样本核验（见 [GPT-HANDOFF.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/iccv-2027-taste/GPT-HANDOFF.md)），并最终形成可嵌入 [vtc-literature-review-and-ideas/SKILL.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 阶段 5–7 的投稿契合度标尺。

---

## 一、核心方法论：为什么不能只看“ICCV 录用了什么”，必须做四组对照？

单纯盘点 ICCV 2025 录用了哪些 VTC 论文，会立刻掉进**两大统计陷阱**：
1. **时间基线错觉（Temporal Drift）**：ICCV 2025 截稿于 2025 年 3 月，当时 LLaVA-1.5 仍是普遍基线；若直接据此得出“ICCV 接受 LLaVA-1.5 免训剪枝”，到 2027 年 3 月投稿必死。
2. **幸存者偏差（Survivorship Bias）**：中稿论文呈现的是“合格线以上的并集”，既包含平庸擦边 Poster，也包含 AC 力保的 Oral；不对比 **Highlight/Oral vs Poster** 和 **被拒/Findings 稿件**，根本看不清“加分项”和“一票否决项”。

因此，本框架强制采用 **4 组对照组（Four-Contrast Design）** 来剥离出真正的 **ICCV Taste**：

| 对照组 | 对比样本 | 剥离出的真实信号 |
| --- | --- | --- |
| **C1 · 顶层梯度对照** | ICCV 2025 `Oral + Highlight` vs 同方向 `Poster`（辅以 CVPR 2026 同口径） | **AC 与顶层审稿人的真实审美（Ceiling）**：哪些特征能把论文从普通录用拉升到顶层认可？过滤普通审稿池抽卡噪声 |
| **C2 · 跨会阵营对照** | `ICCV 2025` + `ECCV 2026` + `CVPR 2026` vs `ICLR / ICML / NeurIPS 2026`（复用 `MLLM` 473 篇 13 轴编码） | **CVF 阵营 vs ML 阵营分化**，以及 **ICCV vs CVPR/ECCV 是否存在统计显著差异**（直接证伪或证实论坛传言） |
| **C3 · 录用 vs 淘汰/分流对照** | 主会录用 VTC vs `OpenReview 公开拒稿/撤稿 VTC` + `ICCV/CVPR Findings VTC` | **致命拒稿红线（Kill Switches）**：哪些短板会导致直接 Reject 或降档 Findings？ |
| **C4 · 跨届时间漂移对照** | `ICCV 2025`（2025.03 投）→ `CVPR 2026`（2025.11 投）→ `ECCV 2026`（2026.03 投） | **准入底线斜率（2027 Floor Projection）**：底座、任务、延迟指标和基线水位在 18 个月内抬升了多少？ |

---

## 二、六大维度 × 19 项可验证指标体系

每一项指标都定义了**精确口径（Operational Definition）**和**如何映射回“理论 vs 工程 / 洞察 vs 刷榜”等核心 Taste 判断**。

### 维度 D1：视觉中心度（Vision-Centricity vs LLM-Wrapper Index）
> 检验核心问题：ICCV 到底有多在意“视觉原生性”？把视觉 token 当普通 1D 序列处理是否天然吃亏？

| ID | 指标名称 | 精确测量口径 | Taste 判读标准 |
| :---: | --- | --- | --- |
| **M1.1** | **视觉前端占比** | `compression_location ∈ {vision_encoder, pre_projector, projector}` 占狭义 VTC 比例（对比 `llm_layers / kv_cache`） | 若 CVF 持续显著高于 ML 会（2026 CVPR `kv_cache` 仅 5.6%），证明纯 LLM 侧 KV 叙事在 ICCV 天然逆风 |
| **M1.2** | **视觉结构显式利用率** | 方法是否显式利用 2D 空间网格、窗口/Tile、多尺度金字塔、2D-RoPE、帧间运动/时空几何或 3D 对应关系（二值 `0/1` + 细分标签） | 检验在 Oral/Highlight 中该比例是否显著高于 Poster（视觉原生度 Lift） |
| **M1.3** | **视觉密集任务覆盖率** | 评测包含 `OCR-Document` / `Grounding-Spatial` / `High-Res (≥1K/4K)` / `Video` / `3D-Embodied` 的比例，vs **仅测 General-VQA** 的比例 | 衡量 ICCV 对“细粒度视觉保真”而非“粗粒度 VQA 蒙题”的硬门槛 |
| **M1.4** | **模态构成比（纯图 / 双测 / 纯视频）** | 严格互斥单选：`image_only`（单图/高分图/多图文档）vs `both`（图像+视频双测）vs `video_only`（纯视频 VLM） | 消除 `MLLM` 库偏图像视角的抽样偏差，实测 ICCV VTC 是否偏向纯视频，以及“图像+顺手加测视频”是否为加分项/标配 |

### 维度 D2：理论 · 洞察 · 工程光谱（The "Theory vs Insight vs Engineering" Spectrum）
> 直接回答用户核心问题：ICCV 到底更喜欢**数学理论**、**机理洞察**，还是**系统工程**？注意把“数学推导”与“机制洞察”拆开！

| ID | 指标名称 | 精确测量口径 | Taste 判读标准 |
| :---: | --- | --- | --- |
| **M2.1** | **贡献角色分布** | 沿 `MLLM` 口径统计 `method` / `mixed (诊断+方法)` / `analysis_diagnosis` / `benchmark_evaluation` 占比 | 检验 ICCV 是否和 CVPR（80.1% `method`）一样偏爱落到方法的论文，还是对 `mixed` 诊断+方法更有好感 |
| **M2.2** | **理论形式化等级（0–2 级）** | `0` = 纯直觉/经验启发式；`1` = 有明确数学建模/信息论或频谱公式动机（无严格定理）；`2` = 含正式 Theorem/Proposition/收敛或误差界证明 | **精准回答“喜欢理论还是工程”**：如果 ICCV Oral/Highlight 集中在 `1 级`而非 `2 级`，说明 ICCV 爱的是**“有原理感的干净建模”**而非 NeurIPS 式纯定理证明 |
| **M2.3** | **反直觉诊断开篇率（Aha-Insight Rate）** | 论文 Intro/§2 是否先揭示一个**可复现、反直觉或被忽视的视觉/压缩失效现象**（如 *FEATHER* 的空间偏置、*When Token Pruning is Worse than Random* 的深层信息地平线），再引出方法（`0/1`） | 检验“先破后立的洞察型叙事”相对“直接端出新模块”在 Oral/Highlight 中的胜率倍数 |
| **M2.4** | **方法复杂度与简洁度（Simplicity Proxy）** | 记录：① 新增独立子模块数（`1` / `2` / `≥3`）；② 引入的新超参数数量；③ 训练需求（`training_free` / `calibration_or_light` / `compressor_train` / `e2e_or_rl`） | 直接检验 Michael Black 假说：ICCV 究竟更奖赏**单核简洁改动（1 模块）**还是**多组件重工程系统（≥3 模块）** |

### 维度 D3：视觉叙事与可感知证据密度（Visual Storytelling Bar）
> 检验 CV 社区特有的“视觉审美”：图表和定性案例对录用/高分究竟有多大权重？

| ID | 指标名称 | 精确测量口径 | Taste 判读标准 |
| :---: | --- | --- | --- |
| **M3.1** | **Teaser（Fig. 1）类型分布** | 分类统计 Fig. 1 形态：`A` 问题失效可视化 + 方法对比 / `B` 帕累托效率-精度曲线 / `C` 纯架构流程图 / `D` 无 Teaser 直接进方法 | 统计 Oral/Highlight 中 `A / A+B` 占比，指导写作与配图优先级 |
| **M3.2** | **可视化机制证据占比** | 正文是否包含逐 token 保留/丢弃热力图、注意力/空间分布图、或成对前后对比的视觉定性案例（`0/1`） | 判断“让审稿人肉眼看到你在干什么”是不是 ICCV 隐性刚需 |
| **M3.3** | **非精度副收益维度** | 除主准确率+压缩比外，是否展示视觉可解释性、抗幻觉、鲁棒性、校准（ECE）或定位保真度 | 检验在压缩率内卷时代，“跨维度视觉收益”是否为 Highlight 常见加分项 |

### 维度 D4：实证水位与系统真实性（Empirical & Hardware Bar — 2025→2027 漂移）
> 划清 2027 年 3 月投稿绝不能触碰的“过时底线”。

| ID | 指标名称 | 精确测量口径 | Taste 判读标准 |
| :---: | --- | --- | --- |
| **M4.1** | **骨干模型代际占比** | 统计各届论文评测底座：`旧代`（仅 LLaVA-1.5 / 固定 576 token）vs `过渡代`（LLaVA-NeXT / InternVL2）vs `现代原生分辨率/混合代`（Qwen2.5-VL / InternVL3 / Qwen3-VL / Qwen3.5 / 混合 SSM） | 画出 2025→2026 淘汰曲线，确定 2027 必测底座组合 |
| **M4.2** | **跨架构泛化数** | 每篇论文评测的独立 MLLM 家族数（`1` / `2` / `≥3`）及模态数（单图 / 多图 / 视频） | 确定 ICCV 2027 防止被批 `limited evaluation` 的最小实验矩阵 |
| **M4.3** | **真实硬件账闭环度（0–3 级）** | `0` = 仅 token%/理论 FLOPs；`1` = 仅单图 prefill 延迟；`2` = 含 FlashAttention/SDPA 兼容的 TTFT + Decode 或 KV 显存；`3` = 含 Batch>1 吞吐与压缩器开销全拆账 | 检验“真实加速账”从加分项变成刚需的进度条 |
| **M4.4** | **公平协议卫生度** | 是否满足 `AGENTS.md §7` 关键项：显式写清 token 计数位置、训练数据/预算匹配对照、同延迟或同预算多点曲线 | 检验严密实验纪律对提升 Soundness 评分及防止 Rebuttal 翻车的作用 |

### 维度 D5：拒稿雷区与 Findings 分流特征（Kill-Switch Taxonomy）
> 专门针对负样本（C3 对照组）提取“怎么写必挂”。

| ID | 指标名称 | 精确测量口径 | Taste 判读标准 |
| :---: | --- | --- | --- |
| **M5.1** | **VTC Top-10 拒稿理由频次** | 对 OpenReview 公开拒稿/撤稿 VTC 审稿意见按固定词表编码（增量换指标 / 老底座 / 无真机加速 / 缺强基线 / 理论或动机牵强 / 细粒度任务掉点 / 写作晦涩 / 消融不全 / 算力或训练不公 / 泛化窄），统计出现频次与致命率 | 产出 **ICCV 2027 VTC 避坑红线清单** |
| **M5.2** | **Main Track vs Findings 边界特征** | 对比 ICCV 2025 / CVPR 2026 Findings VTC 论文与 Main Track（尤其 Highlight）在 M2.2–M2.4、M4.1 上的差异 | 明确“能中主会”与“被降档 Findings”之间的分水岭 |

### 维度 D6：周期竞争与转投动力学（Calendar & Crowding）
> 量化 ICCV 特有的两年一届 + 紧接 CVPR 放榜的生态特征。

| ID | 指标名称 | 精确测量口径 | Taste 判读标准 |
| :---: | --- | --- | --- |
| **M6.1** | **算子桶拥挤度与增长斜率** | 对比 ICCV 2025 → CVPR 2026 → ECCV 2026 各 `primary_operator_bucket`（01–08）占比变化 | 识别哪些桶正在极速饱和（审稿人最烦），哪些桶处于上升早期 |
| **M6.2** | **CVPR/ICLR 二战转投代理比例** | 查询 ICCV 2025 录用 VTC 论文对应的 arXiv `v1` 首次提交日期：若 `v1` 落在 2024-09 至 2025-01（早于 ICCV 截稿 ≥2 个月），记为“高概率历届转投/长期打磨稿”，统计占比并与初投稿对比实验完整度 | 验证“ICCV 面临大量二战精修稿竞争”是否属实，反推 2027-03 前预留的实验与打磨周期 |

---

## 三、待 GPT 实证检验的 6 条可证伪假说（H1–H6）

为防止 GPT 做成漫无目的的文献摘抄，所有统计分析必须明确围绕以下 **6 条可证伪假说** 给出 `支持 / 部分支持 / 证伪 / 证据不足` 的硬裁决：

1. **H1（去魅假说：ICCV ≈ CVPR，真正差异在 CVF vs ML）**：在 `framework.md` 的压缩位置、算子桶与贡献形态上，ICCV 2025 与 CVPR 2026 的分布差异小于 CVF（ICCV+CVPR）与 ML（ICLR+ICML+NeurIPS）之间的差异。
2. **H2（“洞察”压倒“纯定理”与“纯堆料”）**：在 ICCV 2025 高评价（Oral/Highlight）VTC 及邻近 MLLM 论文中，**M2.2 理论等级 = 1（原理动机清晰）+ M2.3 反直觉视觉诊断 = 1** 的出现率显著高于 `M2.2 = 2`（重数学定理）和 `M2.4 ≥ 3 模块`（纯工程堆料）。
3. **H3（视觉中心度溢价）**：涉及视觉前端（`vision_encoder / pre_projector`）、2D 空间/分辨率结构或细粒度视觉任务（OCR/Grounding/Video/3D）的 VTC 论文，在 ICCV 的录用占比和 Highlight 比例显著高于纯 1D LLM-layer/KV-cache 启发式剪枝。
4. **H4（2025→2027 底座与系统账门槛硬抬升）**：从 ICCV 2025 到 CVPR/ECCV 2026，“仅测 LLaVA-1.5”与“仅报理论 FLOPs（M4.3=0）”的录用占比断崖下跌，到 ICCV 2027 已构成事实上的硬拒稿触发器。
5. **H5（Findings / Reject 的核心分水岭是“无反直觉洞察的增量换指标”）**：在 OpenReview 拒稿与 Findings 分流样本中，“打分启发式增量替换 + 缺乏深层机理/视觉洞察”是压倒性第一大负因，权重高于“没刷到绝对第一 SOTA”。
6. **H6（转投竞争强度显著）**：ICCV 2025 录用的 VTC 论文中，有相当比例（预期 >30%）在截稿前 2–6 个月已有 arXiv `v1`（对应 CVPR/ICLR 周期转投或长期精修），且其评测底座数与实验矩阵显著大于仓促首投稿。

---

## 四、指标如何闭环反哺后续 `IDEAS.md` 筛选？

GPT 完成实证核验后，本框架不会停留在报告里，而是直接转化为 **2 个可操作组件** 接入 [vtc-literature-review-and-ideas/SKILL.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/.agents/skills/vtc-literature-review-and-ideas/SKILL.md)：
1. **在阶段 5（生成候选想法）与阶段 6（新颖性审计）**：增加 **ICCV 2027 Kill-Switch 预检**（源自 M5.1 & M4.1/M4.3），提前枪毙或强制改造“注定被判增量/套壳/仅老底座/伪加速”的构想。
2. **在阶段 7（评分排序）**：**不篡改原科学价值轴 `V` 和冲刺可行性轴 `T`**（保持科学严谨性），而是新增独立的 **第三列 `Venue Fit (ICCV-27)`（1.0–5.0 分 + 叙事包装建议）**，由 GPT 实证校准后的权重决定，确保我们最终选出的题目**既有高科学价值 `V`，又踩准 ICCV 2027 的审美上限与实证底线**。
