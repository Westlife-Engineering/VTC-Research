# 物理块稀疏反向塑形｜权威状态

**2026-12-02 · 已终止。** 路线级处置为终止本版“固定后继块 + 按预算做交换训练”。高档读原件、低档读预写副本即可通过全部三项交换测试，现有方案缺少预算触发写入的鉴别性。研究裁决走任务书结局 B。立项日为 2026-12-01。[决策导读](../../literature/READABLE-GUIDE.md) · [裁决和双账本](../../literature/02-METHODS-AND-VERDICT.md) · [文献与源码](../../literature/01-LANDSCAPE-AND-PRIMITIVES.md) · [原任务书](../plans/GPT-TASK-PLAN.md)

| 维度 | 状态 |
|---|---|
| 工作层级 | Tier 1 研究与 Tier 2 静态核查 |
| Literature | `partial`，逐项检查的版本、章节与表见 01、02 |
| Code | SCOPD、MoBA 等已定位的上游路径 `core-path-verified`；本版候选 `unchecked` |
| Resources | `requirements-listed`；训练卡、数据、运行环境和实际吞吐未验证 |
| Execution Milestone / Latest Run Outcome | `not-run` / `n/a`；本课题实耗 0 GPU·h |

## 立项决定与用户约束（2026-12-01）

- **立项决定**：用户批准将本方向作为「后 Fourier 4 路并发调研」之**路 4（后训练物理块稀疏塑形 · 高撞车预警）**独立立项并落盘自主闭环任务书。鉴于 2026 下半年 *SCOPD*（~56 L40·h）等近邻紧逼，Phase 0/3 若核实缺口已闭合，授权主进程果断熔断止损。
- **算力偏好约束**：**低 GPU·h 优先（以 *SCOPD* 为上限标杆，主力单臂 ≤20–50 GPU·h，避开 883 A100·h 全参重训）**，同时保留完整的 **4–8×A100/H100（80GB）Scaling 蓝图（7B/8B→32B、2M 像素、跨架构与 10%–50% 连续前沿）**。
- **只读承接与复用边界**：
  - 只读复用 [总版图方向 2](../../../../../knowledge/landscapes/2026-vtc-landscape.md)、[路线 1 V2 增量表](../../../../candidates/fourier-any-budget-native-res/literature/01-V2-DELTA-LANDSCAPE-V2.md)（*Sparsity Forcing / SCOPD / EPIC / GRIP-VLM / MARC / TPRL*）及 [EPIC-SYNTHESIS.md](../../../../../knowledge/classic-vtc/EPIC-SYNTHESIS.md)（*Rescuing Your Pruning* Table 2 恢复归因）。
  - 严禁修改任何既有课题目录与只读 `MLLM/`。

## 阶段恢复点与审核纠错链

- **Phase 0（2026-12-01）**：黄灯，进入 Phase 1。SCOPD 已用 LoRA、稀疏学生轨迹和全视觉教师。Sparsity Forcing 的 §3.2 保持全 KV，附录 Alg.1 则明确返回选中 token 的 K/V。GRIP-VLM 的预算条件评分器在冻结 LLM 上训练。以 2026-05-01 至 12-01 为窗口追查 on-policy visual pruning、block-sparse VLM post-training、GRPO physical KV eviction、LoRA sparsity forcing，补获 LT-OPD（已有多预算课程及整请求定长回放）和 FastOCR（整页转录的强反证）。这些工作已覆盖“低秩 + 多预算 + 剪后适配”的大半卖点，仍须独立检验驱逐前能否学到有区别的证据保留机制。[SCOPD 附录 G](https://arxiv.org/html/2609.34044v1#A7) · [Sparsity Forcing pp.5、13](https://proceedings.iclr.cc/paper_files/paper/2026/file/fc034d186280f55370b6aca7a3285a65-Paper-Conference.pdf#page=13) · [GRIP-VLM §5.1](https://arxiv.org/html/2605.13375v1) · [LT-OPD 附录 E](https://arxiv.org/html/2609.32353v1) · [FastOCR 表 4](https://arxiv.org/html/2605.17447v1)
- **Phase 1（2026-12-02）**：双路台账和独立事实审计完成。S²Prune 已做首层后真实删除，DiFiT 已做单评分器多档硬剪，Foveated 已做低成本块内蒸馏。仅放行驱逐之前、可定点验证的跨块证据写入；源论文的口径与纠错见 [01 台账](../../literature/01-LANDSCAPE-AND-PRIMITIVES.md)。
- **Phase 2–3（2026-12-02）**：建立训练与推理双账本，检验五道硬墙；预算相关换块候选送增量查新和独立红队。最强三项工作覆盖 OCR 写入、交换训练、OCR 干预诊断。结论 L2，N/S/P/C=2/4/2/3，V=2.75，T/R=2/2，Scope Fail。无具体替代写入规则，不启用可选重构。
- **Phase 4（结局 B）**：W4 与 03 实验蓝图按条件跳过。终止版导读已写，终审记录见下。

## 审核纠错链

| 初始判断 | 证据、修订与影响 | 状态 |
|---|---|---|
| Sparsity Forcing 只提供一个推理阈值，且始终保全 KV | p.5 §3.2、p.7 图 3–4、p.13 Alg.1/2。阈值可调；正文实现全 KV，附录返回短 KV。移除这两个过宽的新颖性依据。 | verified |
| SCOPD 依赖外部剪枝，可能只有逻辑 mask | 固定 overlay 对嵌入、掩码、位置同步 gather。默认 VisionZip 与 RandomPruner 辅助路径已分开。 | verified |
| FlashPruner 第二阶段冻结选择器 | 作者稿式 9–10、表 4 为联合更新；OCR 从 83.80 降至 5% 档 33.80，未计入其五项均值。终审交叉核实 NeurIPS 2026 官方目录题名及 poster 152441。 | verified |
| 块内核的读取比可换算真实加速 | NSA 正式表 4 为预期读量比；LT-OPD 表 5 另有定长实测。Tessera 的 mask/tile，缓存页，图像块，真实请求时间分别登记。 | verified |
| 双向换块足以证明写入迁移 | 既有 OCR 表 1 只证实下一 token logit 位移。本候选即便实现完整答案翻转，也有固定副本反例。终止范围限定在该机制版本。 | verified |
| 将四臂预算当作可达测量 | 每臂 10k 页、8 GPU·h 要求 ≤2.88 GPU 秒/页。相同暴露与相同实测成本单列，昂贵的额外竞争臂还须入账。 | verified（算术），吞吐未测 |

**恢复点。** 只有出现能和等容量预写副本、普通条件合并产生不同预测的具体训练原理，才值得重评此版。届时同时检查证据归属、同槽数自然文档收益、真实页回收和定长 decode。当前结论不依赖 Tier 3 测量。

## 终审 · 2026-12-02

**独立 A4 终审通过。** 复核结局 B、静态副本反例、硬门和 2.75 分、四训练臂加零训练参照、2.88 GPU 秒/页换算、自然生成与定长回放、逻辑 KV 与真实回收区分，确认跳过 W4/03 符合任务书。按审核意见更正 OCR 交换的观测量，补入 Carry 固定排名的补偿消融，校正 S²Prune 附录 A.6 与 §5.4 表 3，核实 FlashPruner 的会议入口，并同步四路最新处置和整轮/单臂费用口径。以上修订均已独立复核；本文件和[课题总索引](../../../../README.md)状态一致。Tier 1–2 的全部适用阶段完成。
