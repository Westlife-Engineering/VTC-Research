# 长视觉上下文分层缓存｜权威状态

**2026-12-02 · 已终止（当前双坐标尾部精读版本）。** 查新与独立红队完成，按任务书结局 B 跳过 Phase 4a/W4。Phase 4b 终止版导读已定稿，A4 独立学术与结构终审完成。复议仅在自然多页题上出现可归因于错绑的复读，且普通页号、统一重索引与等父页质量对照仍无法修正时重开。立项 2026-12-01；本次授权 Tier 1–2，实际 GPU 用量 0。

[决策导读](../../literature/READABLE-GUIDE.md) · [方法、账本与处置](../../literature/02-METHODS-AND-VERDICT.md) · [近邻与实现](../../literature/01-LANDSCAPE-AND-PRIMITIVES.md) · [任务书](../plans/GPT-TASK-PLAN.md)

| 进度轴 | 状态 |
|---|---|
| Literature | `partial`，定义、图表、实现和附录按 01/02 逐项定位。 |
| Code | `core-path-verified` 仅限 01 所列固定 SHA 的上游命中、分叉和位置路径。自定义算子未实现。 |
| Resources | `requirements-listed`，记录了条件工作点与原始卡数预算。硬件、权重、数据、评分器均未验可运行。 |
| Execution Milestone / Latest Run Outcome | `not-run` / `n/a`。GPU 实验、训练、权重和数据下载均未启动。 |

## Phase 0 · 黄灯偏红

截至 2026-12-01，用「multimodal visual KV cache document prefix caching」「multi page document query adaptive zoom multi-query」「128K KV offloading append tiles」「coarse global fine local persistent prefix」，覆盖 2026-06-01 起的 arXiv 与会议出版页，并用早期工作反查。重点碰撞为 QV-PIC（多档预编译）、Doc-V*（页面缩图和按需阅读）、VisMemo / Conduit（相似或改变前缀时的复用）、PKR+IVE（迭代裁图缓存）。组合是否有独立价值转 Phase 1–3 全文裁决。搜索命中只作筛查。[QV-PIC](https://arxiv.org/abs/2608.12121v1) · [Doc-V*](https://aclanthology.org/2026.acl-long.2129/) · [VisMemo](https://arxiv.org/abs/2610.25136) · [Conduit](https://arxiv.org/abs/2609.05821)

## 继承边界

路 2 V2 的 9B/27B 在 128 Ki 个合并后视觉位置分别需 4/8 GiB BF16 Full KV，另计 GDN。128 页 BF16 目录的 0.140625 MiB 只覆盖四带摘要及键的载荷。路 1 V2 提供不改旧 KV、只在尾部增加证据的协议。场景固定在 50–128 页或同量级多图的 16K–128K；排除单图缩小场景、向固定递归态写索引、问题改变共享前缀、隐藏预编译或搬运、跨问携带答案或检索态。[混合架构账本](../../../fourier-hybrid-linear-backbone/literature/02-SCALE-METHODS-AND-VERDICT-V2.md) · [尾部协议](../../../../candidates/fourier-any-budget-native-res/literature/READABLE-GUIDE-V2.md) · [方向 4](../../../../../knowledge/landscapes/2026-vtc-landscape.md)

Q1 固定后问并区分直接取证、检索趟和上下文化摘要的间接暴露。Q3 要求依赖指代的问题保留必要历史，另立连续追问协议。Q4 将名义位宽、实占、相对 BF16 的翻转和相对真实标签的质量分列。资源账本从用户上传计入排队、编码、搬运、prefill、生成与同步。[Q1](../../../../../../MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q1.md) · [Q3](../../../../../../MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q3.md) · [Q4](../../../../../../MLLM/maintenance/research/visual-token-compression-research/synthesis/directions/Q4.md) · [Resource Ledger](../../../../../../MLLM/wiki/efficiency/Resource-Ledger.md)

## 阶段审查记录

| 原判断 | 核查所得与修订 | 状态 |
|---|---|---|
| QV-PIC 搬运是否计时、InfoFlow 的 16K 是否为视觉 | 见 [01](../../literature/01-LANDSCAPE-AND-PRIMITIVES.md)。QV-PIC 已计请求内 H2D，整文档冷建另计；InfoFlow 表 4 单图质量、表 5 四 H100 长文本延迟分列。 | verified（A1 核原文） |
| 9B 文本压缩率可当视觉共享后端 | 区分原 SPECTRA 的元数据口径与后续 SPECTRA-Flash v0.3 的 6.9× Full KV；后者 text-only、TP=1，关闭 prefix caching。 | verified（A1 核作者文档） |
| 混合模型每请求一份固定状态 | 原窗口 w=4，9B/27B 各 49.5/147.75 MiB；无推测的 vLLM 形状可取 w=3，49.125/146.8125 MiB。两份 27B 分别为 295.5/293.625 MiB，越过单请求 256 MiB。 | verified（A1 核形状及 COW 分叉） |
| 目录容量就是总索引，已有论文尚无逐问隔离 | 0.140625 MiB 是裸载荷。SparseVILA 已逐轮清理旧 QA，带检索回写及混合状态的协议仍须隔离并打乱先问做重放检验。 | verified（A1） |
| 三层缓存和尾追构成独立主方法 | InSight-doc 已实现长文档低清＋按页/框尾追，Q-Zoom 已处理父图坐标，Hogwild! 已实现按键块只转新 Q。仅保留 ROI 新 Q 双坐标、K 保留尾序的预测。 | verified（Phase 3b 回读） |
| ID-Align 的质量结果可视作冻结模型免训验证 | [正式版 App.C 的预训练、微调脚本](https://aclanthology.org/2026.findings-emnlp.87.pdf#page=14)启用位置重排。修订为“规则无新增参数，冻结移植效果未验证”。 | verified（主进程回读） |
| 短前缀下的几何可能直接加速 | 固定同像素时 M 与 D+ 的容量及上传量相同，共同归一化还可能只提高整页权重。只有少走工具调用、少读块或提高符合质量门的有效 QPS 才产生相应服务收益。 | verified（Phase 3b 审核及主进程复核推导） |
| 归因对照在两次完整前向中也能匹配父页总注意力 | 简化 λ 只对单层、单头、同一查询及固定 Q/K/V 与非父 logits 的回放成立。分开回放归因和端到端正确率；Qwen3.5 的旋转只作用于原生部分通道。Hogwild 的已有实现限文本。 | verified（A4 独立回读 02 与导读） |
| 上传、恢复次数及逐题保留率存在歧义 | 所有臂客户端上传同一 PDF，H2D 各自计；N 问付一次 D2H，首问能沿用建库态时后续恢复 N−1 次，否则 N 次。跨问只保留文档决定的状态；保留率分母固定为 D+ 原对题。 | verified（A4 独立复算及回读） |

## 裁决与恢复点

Phase 0 黄灯偏红，Phase 1 双路核查经 A1 复核配置、元数据、冷建与泄露后放行。Phase 2 形成一个冻结权重候选。Phase 3a 查新倾向 L2，Phase 3b 独立红队认为仅在入站／出站不对称这一点有 L3 下沿的可证伪差异。采用后者，Scope 失败，V=2.75/5（N/S/P/C=3/3/2/3，T/R=3/3）。没有能在相同信息和质量约束下直接减少读取或状态占用的具体重构，按结局 B 终止本版。五道墙、反事实与恢复判据见 02。Phase 4a 条件未触发，03 按任务书不生成。

**Phase 4b 验收（2026-12-02）。** 独立审查复算四宿主 Full KV、两种混合状态窗、784 槽候选小计、128 页目录、H2D 与 N=1…10 的归一化回本条件；回查近邻机制、论文与实现边界及冻结移植假设。01/02、终止版导读、权威处置与工作区索引一致。本版本全部适用阶段已完成。资源与执行状态见页首。
