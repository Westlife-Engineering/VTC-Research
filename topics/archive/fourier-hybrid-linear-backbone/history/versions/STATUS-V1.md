# 路线 2 运行记录

2026-12-01（台北）。Tier 1 + Tier 2。Phase 0–4 已完成。A4 已回读修订并放行，路线最终结论为 **暂缓**。Execution `not-run`，Latest run `n/a`。

## 种子与检索入口

- [方向 3](../../../../../knowledge/landscapes/2026-vtc-landscape.md) 指向 InfiniteVL、TimeViper、DTP、HEED；473 篇为旧库分母。
- [Resource Ledger](../../../../../../MLLM/wiki/efficiency/Resource-Ledger.md) 给出 GQA、MLA 和跨层共享的不同核算边界。精确层数、维数、dtype 另从官方配置及实现读取。
- [Fourier 导读](../../../../projects/fourier-backbone-landscape/literature/reading-guide.md) 提供全图低频支撑、细字损失和适配开销的线索，未建立混合宿主上的效果。
- 近半年检索窗 2026-06-01 至 2026-12-01。arXiv / CVF / OpenReview / NeurIPS / ECCV；检索 `linear attention / Gated DeltaNet / Mamba / SSM + VLM / visual token + compression / pruning / frequency / state`、`Qwen3.5 / DeepSeek-VL2 + visual token compression`，另查 `Qwen3.5 state pruning hybrid after:2026-05-31 before:2026-12-02`。初判黄灯：V-CoLA、CAR、δ-Vision 已直接触及混合层写入或状态重建，交 Phase 1 优先回读。一般压缩论文仅使用 Qwen3.5 作实验时另列。检索索引有滞后，计数只反映本次去重命中。

## 防扎堆结果与检索口径

**黄灯。** 窗内按首发日计数，版本归并。严格计“用混合 VLM 的内部递归写入做视觉压缩、补偿或重建”，本次实际确认 3 项：δ-Vision（9 月）、V-CoLA（10 月）、CAR（11 月）。纳入有混合宿主实证且只路由 Full 层的 Reroute（6 月），为 4 项。若再纳入在宿主外新增抗干扰视频记忆的 IA-DeltaNet，为 5 项。后三种口径为包含关系。阈值是直接近邻 >8，检索所得没有触发；完成机制已被数项占据，故选黄灯。HEED 为 5 月首发、11 月修订，TimeViper / InfiniteVL 的会议时间与首发时间分别核算。Braco 进入频域对手栏，Glance-ETD 进入高分辨率系统对手栏。当前是 12 月 1 日，无后续 12 月记录。
    
进一步核对了 ACL Anthology、CVF、NeurIPS 官方目录与 arXiv 固定版，实质判读来自正文而非摘要。Qwen3.5、DeepSeek-VL2 两组关键词存在大量“只拿它测性能”的命中，逐项是否入数见[版图](../../literature/01-LANDSCAPE-AND-PRIMITIVES.md)。既有四会 473 篇中的 4 项只作种子。该计数是可复核下界。

## 静态核查与纠错链

| 原判断 | 一手证据与修订 | 状态 |
|---|---|---|
| 混合骨干的视觉状态压缩几乎无人做 | V-CoLA §3、CAR C.14、δ-Vision K、Reroute §4.3 均有实证；将四者纳入查新。V-CoLA 身份由预印本修订为 EMNLP 主会，arXiv 与 ACL 归并。 | verified |
| 固定容量状态容易受高频冲刷 | GDN Eq.10 和 IA-DeltaNet §3 指向方向重叠、纠错残差、全态衰减；空间频率与上述量的关系改为待证。IA 实验用对角近似。 | verified |
| CAR 的 replay 代价和效果可直接用于 2B | 原文只给 9B 指定口径的 <2% FLOPs，grounding 与 VQA 的增益也不同；改成 2B 须实现对齐、逐项测量。 | verified |
| DTP / HEED 仅与 Mamba 有关 | DTP 原作与迁移结果分列；HEED 附录有 3∶1 GDN 学生，未配同规格无加权控制。 | verified |
| InfiniteVL 需从头训练；TimeViper 有可直接用的最终权重 | InfiniteVL v2 从 Qwen2.5-VL 改造/蒸馏；Online 的固定开头位置与近期窗口分列。再查 Model Zoo 与 HF：TimeViper 已公开 18.7 GB 的 wo-TransV 基座；带 TransV 的成品仍待核。 | verified |
| 权重公开就算单卡实跑过 | 对 2B/4B 固定版本的每个权重分片分别查询远端树和 HEAD，不传输权重。均收到 302 下载地址，对应 revision 和 x-linked-size。2B 文件 4,548,221,488 bytes；4B 两片 5,329,398,688 与 3,990,429,408 bytes。只证实公开入口和文件清单，运行环境与目标卡均未测。 | verified |

A1 独立核查复算 2B 的 12 KiB/KV 位置、18 MiB FP32 递归矩阵、0.84375 MiB BF16 卷积尾部；从 1,024 到 256 全注意力槽的 9 MiB 仅是 KV 释放的逻辑张量量。来源与账本在 [01](../../literature/01-LANDSCAPE-AND-PRIMITIVES.md) 与 [02](../../literature/02-METHODS-AND-VERDICT.md)。

## 执行层级与可恢复边界

题目专用计划连续授权 Phase 0–4，主进程单写；同时活跃的子代理不超过 2 个。W1 的两条调研、A1 独立核查采用具名 explore 角色（配置 gpt-6.2-sol / high）。A1 放行后进入 W2（具名 deep-review，配置 gpt-6.2-astra / high）。后续裁决记录在下文。主会话由宿主分配，界面没有向本任务提供可独立校验的主模型精确标识与推理档，故不登记为已验证的 Astra/high。未安装包、未下载模型/数据、未启动推理或训练。

## 中期决策

- Phase 1（W1、A1）已闭环。增加真实的 4B/vLLM 单张 RTX 4090 视觉推理外部证据（YOTO Table S2），主宿主 2B 的目标运行仍未验证。
- Phase 2（W2，deep-review）交付 1 个方法。对宿主 GDN 粗格快照做低秩边界恢复，Full KV 保留同预算粗细槽。另两条题设方向未形成独立候选。
- Phase 3a（W3 Scout，explore）补核 HLA-WM、SDG、快权重子空间擦除、两类混合缓存因果诊断等，保留完整方法与数学原语的证据差别。
- Phase 3b（W3 Judge，独立 deep-review）判 L3 下沿，可证伪性通过、Scope conditional。修订链：最初把 δ-Vision 主要视作视觉 adapter → 回读 v1 App. K Eq.17、Fig.5 → 升为图末回退的直接近邻及常规 QA 上的反证 → 已核原文并更新 01–02。结论「暂缓」，保留候选给 W4 静态核查。Stage B 不给分；无全灭或结构性重构。

- Phase 4a（W4，explore）证实 2B 可用“三次原生前缀 + 图后一 token 一步”设计区分性探针，保留已知初态与 Full KV，不需假设原生多 token 续写可用。已写 [03](../../designs/03-FIRST-PROBES.md)。当前 runner 仍是规格，实测显存和每步时间未知；未推翻可行性前提，维持 W3 的「暂缓」。
- Phase 4b：主进程已完成[决策导读](../../literature/READABLE-GUIDE.md)，A4（独立 deep-review，gpt-6.2-astra / high）完成终审，回读修订并放行。

## 终审纠错

| 审查点 | 证据、修订与复查对象 | 状态 |
|---|---|---|
| 从 CAR 的定位增益推成单独的“顺序敏感” | C.14 的 replay 同时改写入次数、被重复的值和短卷积输入，无独立置换实验。01 保留实验本义，02 和导读回收因果归因。 | verified |
| 把局部 DC 当成独立于均值池化的频域收益 | 局部 DC 重标度后等于块均值。02、03 加入同槽栅格交错与普通原 patch 键，排除只修复自造排序损失。 | verified |
| 设备费用和实现入口 | 以固定源码字节核对物理行及符号，Transformers 建模文件 blob 为 `3a0d81c9b7bca2599b943c0e561e319d147fac60`。02 的 GDN 与 Full FLOPs、固定状态和每槽 KV 均由 A4 独立重算。 | verified |
| 热探针中普通键的来源及对照数 | 后段原 patch 键会混入不同扫描时刻和卷积历史。03 改为固定同位置、用原 patch 替换块均值的独立取键前缀；所有评分分支用原 $S_c,S_d$。先筛 3 臂、再补 2 臂，合计同一五臂热窗口，供键前向记入 90 秒非单步预算。 | verified |

**关闭记录。** W1-Hybrid、W1-Cross、A1、W2、W3-Scout、W3-Judge、W4、A4 按任务书角色执行，W3-Judge 与 A4 均独立审查。A4 复核同位置供键、5 臂/8 题、缓存边界与三处源码定位，确认无发布阻断；本地链接与计算常数已复查。5 份交付齐备。首日探针仍为静态规划，目标卡与方法收益均未实测。研究决策为「暂缓」，Tier 1/2 任务至此结束。
