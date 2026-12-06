# 混合视觉语言骨干、直接对手与可借用的原语

## 一页读懂版图

视觉序列先经 ViT、空间合并，再进入语言解码器。同一张图在 Qwen3.5 的两类层里留下不同的东西。全注意力层保存逐位置的 K/V，后续问题可以逐槽寻址。Gated DeltaNet（GDN）层把经过的 token 写进每个头的一块固定矩阵，留下短卷积尾部。删一个位置可同时省下游前馈、投影、部分扫描与全注意力缓存，但也会改变剩余写入的时间间隔和内容。哪个位置值得留下，取决于随后要读的证据。[官方 2B 配置](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json) · [Transformers 固定实现](https://github.com/huggingface/transformers/blob/aad13b87ed59f2afcfaebc985f403301887a35fc/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

**已有工作改变了立项理由。** V-CoLA 已直接以 GDN 记忆评估视觉 token 的独特贡献。CAR 在保留少量 KV 的同时，沿原位置把代表 token 的写入重放给 GDN。δ-Vision 已经能在不同类型的解码层独立构造视觉记忆。频域一侧，Fourier Compressor 能产生低通粗格，Braco 已把频域骨架与空间补充槽结合起来。对手已经做到了状态打分、分层处理和细节补充，候选需要说明相同成本下由哪一步带来不同的可检验结果。[V-CoLA](https://aclanthology.org/2026.emnlp-main.2593/) · [CAR 附录 C.14](https://arxiv.org/pdf/2611.29489v1#page=37) · [δ-Vision 附录 K](https://arxiv.org/pdf/2609.34972v1#page=20) · [Fourier](https://arxiv.org/pdf/2508.06038v3#page=6) · [Braco](https://arxiv.org/pdf/2609.35232v2#page=6)

**方法上需要区分三种“频率”。** 二维空间频率描述图上特征变化的快慢。把图按顺序送入 GDN 后，写入会随时间衰减，两个相似的投影键还会互相覆盖。空间基在整张图上正交，经非线性投影、短卷积与输入依赖门后，学习到的键并无正交保证。HiPPO 的历史投影和线性时不变系统的频响能提供对照与数学工具。把空间频带直接解释成 GDN 的记忆寿命，仍属待检验的 `workspace-inference`。

## 原始证据与状态口径

下表论文机制与论文内结果为 `primary-paper`，仅对所列段落记 `partial`。配置、仓库与文件索引是官方一手资产，静态推算与本文判断均为 `workspace-inference`。全表资源最高 `requirements-listed`，Execution `not-run`，Latest run `n/a`。未单列的工作 Code `unchecked`、Resources `unchecked`。网页访问日 2026-12-01，页码从 PDF 封面起算。

| 直接对手或对照 | 已核版本和定位 | 算子、信号、输出与成本边界 |
|---|---|---|
| V-CoLA，EMNLP 2026 主会 | [正式目录](https://aclanthology.org/2026.emnlp-main.2593/)；[作者 v2](https://arxiv.org/pdf/2610.11251v2#page=4)，pp.4–6 §3、Fig.5–6、Eq.6–10；pp.7–8 Tables 1–2、6–7；p.16 Table 10 | 当前 token 的长期状态可重建性结合短期写入变化，用于连续分组合并，深处再早退。免训，比较时要对齐压缩层和早退层。作者 9B 的深层读出衰减诊断有据，归因到“高频背景”仍缺证。官方仓库所查版本的 V-CoLA 子目录只有占位文件，按论文复现需单列。 |
| CAR，2026 预印本 | [v1](https://arxiv.org/pdf/2611.29489v1#page=37)，pp.37–39 App. C.14、Tables 34–37 | 入口选覆盖代表，Full 层施加 attention logit bias，GDN 在原时间线上重放代表的投影，经卷积和扫描后只取保留位置。9B grounding 消融中，选择后 20.3、加 replay 42.7、再加 AR 43.1。作者所报 replay 相对直接删的额外 FLOPs <2%，分母为视觉编码器加 prefill；目标模型实测延迟另计。 |
| Just MLPs / δ-Vision，2026 预印本 | [v1](https://arxiv.org/pdf/2609.34972v1#page=8)，pp.7–8 Table 3、pp.20–21 App. K Eq.12；[适配源码](https://github.com/declare-lab/delta-Vision/blob/252aa51c2e93d64687c95a939efb4c215beab976/src/qwen35.py) | 用轻量适配器从初始视觉嵌入构造逐层视觉记忆，能保留全部空间槽。4B 该表均分 74.7（全量）、71.6（δ-Vision）、62.7（DivPrune 保留 5%）。三行的 KV、适配与处理工作量不同。 |
| Fourier Compressor，ECCV 2026 | [出版版](https://link.springer.com/chapter/10.1007/978-3-032-37035-8_16)；[v3](https://arxiv.org/pdf/2508.06038v3#page=6)，pp.5–7 Fig.4、§4 | 按通道对二维网格做 DCT，保留左上矩形后逆变换为粗空间格；算子无需参数，作者的模型做了适配。同预算基线应复用这种空间输出，并记录适配。 |
| Beyond Selection / Braco，NeurIPS 2026 录用 | [v2](https://arxiv.org/pdf/2609.35232v2#page=6)，pp.5–6 Eq.13、§4；[会议目录](https://neurips.cc/Downloads/2026) | 低频基槽加在原空间特征上学习池化的补充槽；两种槽进入同一语言接口。对“低频 + 空间细节”具有优先权；没有给出 GDN 写入保真或独立 Full 缓存路径的对照。 |

## 公开宿主与代码路径

| 模型资产 | 可复核的静态事实 | 对本路线的用途 |
|---|---|---|
| [Qwen3.5-2B 固定树](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | Apache-2.0，官方单分片 Safetensors 及索引。HF API 计 BF16 2,274,067,232 项、F32 2,592 项；约 4.55 GB 十进制。24 层，18 GDN、6 gated GQA；GQA 8 个 Q 头、2 个 KV 头，头宽 256。GDN 16 个值头，每头 128×128；视觉 patch 16、空间合并 2、输出宽 2048，交错 M-RoPE，DeepStack 注入索引为空。 | 首日优先宿主，固定权重载荷约 4.24 GiB。单卡适配程度取决于 kernel、上下文、激活和实际设备，未加载。 |
| [Qwen3.5-4B 固定树](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | 官方两分片与索引。4,659,861,248 个 BF16 加 3,840 个 F32 标量，约 9.32 GB。32 层中 24 GDN、8 gated GQA；GQA 为 16/4 个 Q/KV 头，头宽 256；GDN 16 键头、32 值头，128×128。 | 首日信号可重复后用于规模迁移，不能挪用 2B 的每槽成本。 |

两个宿主的 Code 均为 `core-path-verified`（静态阅读）。Transformers v5.3.0 固定在 [aad13b87ed59f2afcfaebc985f403301887a35fc](https://github.com/huggingface/transformers/blob/aad13b87ed59f2afcfaebc985f403301887a35fc/src/transformers/models/qwen3_5/modeling_qwen3_5.py)。同文件中 `Qwen3_5DynamicCache` 分别保存 key/value、conv 和 recurrent states；`Qwen3_5GatedDeltaNet.forward` 先 causal conv，再构造 β 与 log-decay，随后调用 chunk/fused 或 Torch fallback；`torch_recurrent_gated_delta_rule` 给出读写次序；`Qwen3_5Attention.forward` 对全注意力的 Q/K 施加 RoPE 并更新 KV；`Qwen3_5TextModel.forward` 按层选 mask，整网默认同一残差序列。模型接口为 `Qwen3_5ForConditionalGeneration`。V-CoLA 对应的 [固定仓库目录](https://github.com/alibaba/EfficientRL/tree/b55e791e9bf3b7a35f8a3fd8c681377541158efa/V-CoLA) 记为 `docs-browsed`。

## 混合架构与竞争方法补表

| 工作与归并版本 | 机制、核查边界与资产判断 |
|---|---|
| TimeViper，CVPR 2026，[正式版](https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_TimeViper_A_Hybrid_Mamba-Transformer_Vision-Language_Model_for_Efficient_Long_Video_CVPR_2026_paper.pdf#page=3)，pp.3–5 Fig.2、§3.1–3.3 | 27 个 Mamba-2、4 个自注意力和 25 个单列 MLP 模块。先合并至每帧 16 槽，浅层均匀、深层按注意力选择，用可学习门控交叉注意力把待删视觉信息转给指令。长视频、需训练的完整系统。[源仓库](https://github.com/xiaomi-research/timeviper/tree/aeb6fdaee9aa48be8017ec82b6bbba1f3334f742)的Model Zoo 指向[不含 TransV 的公开权重](https://huggingface.co/Boshenxx/TimeViper-9B/tree/00ea1c18bb7708f2b44808a20ff318d808d7ee14/TimeViper-9B-wo-TransV)，其中 pytorch_model.bin 约 18.7 GB；带 TransV 的最终权重待核；Code 只作 `docs-browsed`。 |
| DTP，ICLR 2026，[正式版](https://proceedings.iclr.cc/paper_files/paper/2026/file/78bee25eb4309dedc6f2066eb0e2a76c-Paper-Conference.pdf#page=4)，pp.4–7 §4–5.1、Figs.2/3/5，pp.8–9 Tables 1–3 | 在 Cobra、RoboMamba 的 Mamba 路径用输入步长 Δ 筛选，先选后丢，深层去掉全部视觉槽；隐式注意力辅助定位层。GDN 的标量衰减与按键校正是两个动作。Cobra 是纯 SSM 视觉语言对照。DTP 压缩仓库待核。 |
| HEED，NeurIPS 2026 录用，[v2](https://arxiv.org/pdf/2605.17093v2)，§4.1–4.3 Figs.3–4、§5.2 Table 1、App. A.4 Table 6；[会议目录](https://neurips.cc/Downloads/2026) | 把 Qwen3-VL 教师蒸馏为 3∶1 混合学生；主配置是 Mamba-2。在训练时按视觉邻域差异加权残差对齐，改善细字信息。未在推理中按频带删槽。v1 5 月、v2 11 月计一篇。[实现](https://github.com/jha-lab/HEED/tree/c1dee6e93495479aca0257588f46e0e9b1d4e1ee) `docs-browsed`，未核实成品学生权重。 |
| InfiniteVL，NeurIPS 2026 录用，[v2](https://arxiv.org/pdf/2512.08829v2#page=4)，pp.4–6 Fig.2、§3，首发 2025-12；[会议目录](https://neurips.cc/Downloads/2026) | 从 Qwen2.5-VL 替换部分层并蒸馏/SFT，Base 用 3 GDN 配 1 个 Full；Offline 选远程块并保留局部因果窗口，Online 用近期滑窗，并保留固定数量的开头位置作为 attention sinks。官方 [模型目录](https://github.com/hustvl/InfiniteVL/tree/053e8f9abdc07dddddb6e9caf36b80780b920111)及 [Stage 2 SFT](https://huggingface.co/hustvl/InfiniteVL/tree/3d705618aabb1ac60bae75fab6ad0e4679aff58d) / [Stage 3 LongSFT](https://huggingface.co/hustvl/InfiniteVL-LongSFT/tree/7b2679ba5cd3f6bb9d116182f6d7fd7bec9cf926) 均见分片、索引、建模文件。公开检查点与论文全部模式的一一关系待核，Code `docs-browsed`。 |
| Reroute, Don’t Remove，2026 预印本，[v1](https://arxiv.org/pdf/2606.12412v1)，§4.3 Table 2(b) | 可恢复的视觉路由。混合宿主版本在 softmax 层旁路部分视觉计算，GDN 保留原序列，允许重新进入。与缩短 GDN 写入时间线的预测不同。 |
| Interference-Aware DeltaNet for Streaming Data，2026 预印本，[v1](https://arxiv.org/pdf/2611.34985v1#page=3)，pp.3–6 Eqs.4–16、§4.1，pp.7–9 Tables 1–2 | 给 Qwen3.5-4B 在编码器和 LLM 之间增设训练过的时间记忆，按历史键协方差调整写入方向，同一当前键保持校正，降低对旧键的干扰。实证表明视觉递归可以主动降低干扰；修改位置、训练和缓存与改宿主内部 GDN 不同。 |
| Glance, then Select，2026 预印本，[v1](https://arxiv.org/pdf/2611.20006v1)，§3、App. S14 Fig. S2 | 问题条件的低分辨率初看、局部高清重编码和证据筛选，配合自蒸馏；是端到端成本与高分辨率效果对手。需要单列问题条件和视觉编码开销。 |
| VisionZip，CVPR 2025，[正式版](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.html) | 直接迁移作空间筛选/合并对照。混合宿主比较用 V-CoLA Table 7 与 CAR Tables 34–37 各自协议。此处部署数值不从原宿主外推。 |

**底座排除与备选。** Qwen3.5-0.8B 也有[官方分片与视觉配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)，18 GDN + 6 Full，可作接口调试。Zamba2-VL 提供 Mamba-2 与共享 Transformer 的另一种混合方式，见[作者预印本](https://arxiv.org/abs/2606.00390)，仅 `screened`。VL-Mamba、Jamba-VL 是任务书的检索别名，未作为可用宿主入账。DeepSeek-VL2 Small/main 使用 MLA，Tiny 用 MHA；[原文 §3、Table 1](https://arxiv.org/pdf/2412.10302#page=5)。同一宿主同时具备 GDN 与 MLA 的公开模型本轮未锁定。

## 跨域原语与反例

每行只对列出的正文部分记 `partial / primary-paper`。迁移判断为 `workspace-inference`；论文内比较保持各自分母。

| 原文与定位 | 可以借用的原语 | 移到混合 VLM 时的边界 |
|---|---|---|
| HiPPO，NeurIPS 2020 [正式版](https://proceedings.neurips.cc/paper_files/paper/2020/file/102f0bb6efb3a6128a3c750dd16729be-Paper.pdf)，pp.3–5 §2.2–3，Defs./Theorems 1–2；[补充 D.4](https://proceedings.neurips.cc/paper/2020/file/102f0bb6efb3a6128a3c750dd16729be-Supplemental.pdf) | 给历史定义测度和正交子空间，递推维护投影；LegS 与固定窗对应不同历史加权。 | 必须先指定要保住哪段历史、供谁读出，才有“最优投影”的含义。 |
| S4，ICLR 2022 [正式版](https://openreview.net/attachment?id=uYLFoz1vlAC&name=pdf)，pp.3–5 §2.3–3.2、Eqs.3–5 | 线性时不变递推与一维时间卷积等价；可用生成函数及逆 FFT 构造核。 | 只在固定算子下谈频响，GDN 的键、写门和衰减由输入决定。 |
| How to Train Your HiPPO，ICLR 2023，[v2](https://arxiv.org/pdf/2206.12037v2)，p.7 Theorems 6–8、pp.11–13 Table 2 / Figs.5–7 | 固定窗 Fourier 基与指数扭曲时间轴 Legendre 基适合不同尺度，窗尺度改变重建结果。 | 可以用早/晚证据的间隔作实验变量。空间 DCT 仍需独立的写入机制。 |
| Gated Delta Networks，ICLR 2025，[正式版](https://openreview.net/pdf/3b2c0abfb1a7e49a0aec0aacedcce4ef8fbd620d.pdf)，pp.3–6 §2.2、3.1–3.3、Eq.10 | 全状态衰减与按键纠错分开，可以分别构造门控制和键冲突的反事实。 | 低频高能量不推出写入后保真。IA-DeltaNet 给出了直接的键几何对照（见上表）。 |
| FourierMamba，ICML 2025，[正式版](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25be/li25be.pdf#page=9)，pp.3、5 Fig.2、p.9 Table 4 | 在去雨上组合渐进、双侧频带扫描及反向扫描。相同计算比较中，两种单策略 PSNR 39.28/39.31，组合为 39.73。 | 这些比较不能确定单向 GDN 最优写入序；低到高、逆序、有序栅格均应受检。 |
| Wave-Mamba，ACM MM 2024，[作者版](https://openreview.net/pdf/2a4884999ea02c85c26a42c1b1d43cc87dec8174.pdf#page=8)，pp.4–6 §4、p.8 Table 3 | 低频交给 SSM，高频由低频引导匹配与增强，再做逆小波。UHD-LL 仅低频模块 25.94 dB，完整 27.35 dB。 | “低频给状态、细节给另一支”已有完整架构先例；其像素恢复任务没有 VLM KV/问答账本。 |
| DiMSUM，NeurIPS 2024，[v4](https://arxiv.org/pdf/2411.04168v4#page=9)，pp.5–7 §3、pp.9–10 Table 2 | 空间与小波 Mamba 融合。图像生成的空间分支 Sweep-4 FID 5.27，单独 zigzag-8 为 6.17；简单双路拼接 5.87，跨注意力融合 4.92（越低越好）。 | 扫描或加支路本身可以使结果变差。把融合、扫描、总算力拆开检验。 |

详见[状态保真推导与裁决](02-METHODS-AND-VERDICT.md)。

## 会改变比较设计的限定

- **CAR 的 replay 与任务有关。** 上表 20.3 → 42.7 → 43.1 是 9B、保留 9.9% 的 grounding（全量 87.6）；同附录保留 11.1% 的 VQA 增量较小。9B 的 <2% 是作者按视觉前端及 prefill 计算的 replay 开销，2B 是否同样便宜取决于分辨率、长度及实现。[CAR App. C.14、Tables 34–37](https://arxiv.org/pdf/2611.29489v1#page=37)
- **IA-DeltaNet 的完整协方差是理论解。** 实验用累计键平方作对角近似，视觉对齐器之后加两层 mixer/FFN，语言模型同时做 LoRA；“写入少伤害旧键”已在视觉系统上验证。固定投影、冻结宿主的比较仍要另做。[IA-DeltaNet §3.2–4.1](https://arxiv.org/pdf/2611.34985v1#page=4)
- **DTP 与 HEED 都已有 GDN 邻接证据。** V-CoLA 的实验还把 DTP 迁移到 Qwen 混合宿主；HEED App. A.4 Table 6 有 3∶1 GDN 学生 C6，缺少同配置的均匀对齐控制，不能单由该行归因。Cobra 的[官方实现](https://github.com/OpenHelix-Team/cobra)和[作者权重](https://huggingface.co/han1997/cobra)公开，可作纯 Mamba 对照。[V-CoLA Tables 1、7](https://arxiv.org/pdf/2610.11251v2#page=7) · [HEED 附录](https://arxiv.org/pdf/2605.17093v2)

**单卡视觉推理另有实证。** *You Only Think Once*（2026 预印本 v1，`primary-paper / partial`）p.15 Table S2 在单张 RTX 4090、vLLM 下报告 Qwen3.5-4B 对 MathVision 图题的逐题延迟。它补上了紧凑混合 VLM 在 24 GB 级单卡实际跑过视觉输入的证据。本路线采用的 2B Transformers 路径、GDN 分段和显存峰值仍为 `not-run`；该文长推理时间也不能用来估算本探针。[原文附录 Table S2](https://arxiv.org/html/2611.28100v1#A4) · [PDF p.15](https://arxiv.org/pdf/2611.28100#page=15)

**直接反证来自 δ-Vision。** 附录 K 在 Qwen3.5-4B 的图末把 24 个 GDN 层的递归矩阵全部恢复到各自图前值，Full KV 保持正常。对所测 RWQA、MMStar 的影响有限；仅阻断 Full 层 11 和 15 的视觉读出，退化反而明显。候选若只在自身保护的方向上减小误差，未必改变一个答案。CAR 在另一模型、预算和 grounding 下的 replay 收益则给出了不同的工作点。两项证据支持按任务分层设问，原论文间没有同协议对照。[δ-Vision v1，pp.20–21 Eq.17、Fig.5](https://arxiv.org/pdf/2609.34972v1#page=20) · [CAR v1，p.37](https://arxiv.org/pdf/2611.29489v1#page=37)
