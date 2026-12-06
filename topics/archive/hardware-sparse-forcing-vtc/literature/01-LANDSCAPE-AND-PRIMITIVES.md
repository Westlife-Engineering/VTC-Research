# 哪些稀疏能力已经有了？

**2026-12-01 至 12-02｜Tier 1–2｜阅读范围见各行定位。** 在固定剪枝器上做廉价后训练已有强基线。在早层删掉视觉槽也有可直接对照的算法。剩下的问题是，训练能否在一次不可逆删除之前改变幸存块携带的证据，并在同硬件、同答案长度下改善质量与延迟的折中。

- **训练最近邻**是 SCOPD/SCOPD+、静态带剪续训和 LT-OPD。它们分别控制稀疏轨迹学习、数据暴露和预算课程。普通 LoRA、稀疏学生对齐稠密教师、多档训练均已有出处。
- **部署最近邻**是 Sparsity Forcing 附录的短序列和标准打包后的逐 token 剪枝。一次 gather 后，散点 token 同样能排成连续的短张量。若两边实际槽数相同，后续层获得相同形状；原图相邻性只能通过选块、压紧代价、读写局部性或证据保留建立额外价值。
- **最强反例来自密集阅读。** 在整页转录中，每一步只访问少量字块也可以依赖随时间移动的焦点。固定早删要同时满足多个解码步。字段问答、整页转录、一般问答应分别计分。
- **训练与部署成本须分别问。** 一臂 56 L40·h 是训练记录，24.7% 是某设置的活跃视觉比例。二者均无法回答上线后请求能快多少。LT-OPD 有定长整请求回放，恰能展示理论算量下降和墙钟变化的差距。[LT-OPD v2 §4.5、附录 E](https://arxiv.org/html/2609.32353v2)

## 后训练与物理剪除台账

下表带一手链接的数值与机制为 `primary-paper`，预算乘法是按所列原数求积的 `estimate`。本地复用入口为[总版图方向 2](../../../../knowledge/landscapes/2026-vtc-landscape.md)、[路 1 V2](../../../candidates/fourier-any-budget-native-res/literature/01-V2-DELTA-LANDSCAPE-V2.md)、[路 3 V2](../../../candidates/fourier-channel-space-asymmetric/literature/01-DELTA-LANDSCAPE-V2.md)与[经典归因表](../../../../knowledge/classic-vtc/EPIC-SYNTHESIS.md)。硬件差异保留原卡型。未定位的账目只记“未核”，禁止补零。行内“物理”指对象和时点，包含短序列、缓存张量以及端到端实测三种不同证据。

| 工作、版本及阅读定位 | 信号、输出、训练与成本 | Prefill / KV / Decode | 视觉质量与预算边界 |
|---|---|---|---|
| Sparsity Forcing，ICLR 2026 正式版，partial，[§§3.2–4 pp.4–6、附录 A.1 p.13](https://proceedings.iclr.cc/paper_files/paper/2026/file/fc034d186280f55370b6aca7a3285a65-Paper-Conference.pdf#page=5) | 不同阈值的 rollout 共组，用正确性和有条件的节省率奖励更新模型。Qwen2.5-VL-7B 883 A100·h，LLaVA-Video-7B 164 A100·h。 | §3.2 描述实现保全 KV，解码按需取。Alg.1 选择 token 集 T 后以 Q[T]、K[T]、V[T] 做 FA，返回 K[T]、V[T]；Alg.2 在返回缓存上追加。两段各自入账，论文的显存/速度未逐测项归因到本课题整块驱逐。 | Table 1 Qwen2.5-VL-7B 活跃视觉比例 24.7%，OCRBench 847 vs dense 845。p=.975 是报告工作点，阈值调节没有逐例承诺物理块数。 |
| SCOPD / SCOPD+，2609.34044v1 预印本，partial，[§§3.2–4.3，附录 C、F、G 表 9](https://arxiv.org/html/2609.34044v1) | 稀疏学生采样；同前缀全视觉教师给软目标。加号版临时增加视觉预算，选择对增加证据最敏感的输出位置。LoRA，4×L40×约14 h≈56 L40·h。默认教师无真值答案。 | 测试继承底层剪枝器；训练干预前向移除。附录 G 的 25.02/25.13 GiB 是单 L40、batch 32 的训练测量。按部署算子另测短序列、KV 和时延。 | 10% 训练测试、跨率及跨剪枝器；13 项主表覆盖推理和高分感知，OCRBench/DocVQA 须另验。500 题平均生成长度 vanilla 155.27、SFT 111.25、SCOPD 153.00。 |
| LT-OPD，2609.32353v2 预印本，partial，[§§3.2–3.4，p.8 表 5、附录 B/E](https://arxiv.org/html/2609.32353v2) | 冻结全量教师在稀疏学生轨迹上监督，逐步降低保留率。8×A100 80GB PCIe×15.1 h≈120.8 A100·h。 | Qwen3.5-4B、5% 档，8 个全注意力层的 prefill 后 KV 张量 26.59→3.93 MB；LLM prefill 理论 6.002→0.878 TFLOPs。共享 128-token 回放整请求 1331.51→1293.69 ms（约 1.03×）。包含 24 个线性层状态的总解码状态另列。 | 5% 是视觉槽保留率；正文九任务相对保留 82.3%。课程与多设置转移已有实证。新问题落在删除前写入与整块证据。 |
| Rescuing Your Pruning，2610.33688v1 预印本，partial，[§§3–5 pp.4–10，表 2–3](https://arxiv.org/pdf/2610.33688v1#page=8) | 282K，单配置约 8×H20×4 h≈32 H20·h。比较从同一模型出发的密集训练和带剪训练。 | 表 3 原生 Qwen2.5-7B，B1、SDPA、产生一 token；TTFT dense 213.06、单用 projector P10 为 154.54、encoder E70+P10 为 138.61 ms。适用于 TTFT。 | 表 2 的 LLM-PDrop、20% keep 归一化 ATR，原 dense 100、直接剪 65.1、dense 续训后剪 72.5、带剪续训 87.5。是跨任务归一值。 |
| EPIC，NeurIPS 2025 正式版，partial，[pp.4–8，p.19 表 6–7](https://papers.nips.cc/paper_files/paper/2025/file/6518f9339196e172fa0ceef48a85543a-Paper-Conference.pdf#page=19) | 参数共享师生、渐进一致性蒸馏；随课程调教师和学生可见视觉量。表 6 约 8×A100×12.2 h≈97.6 A100·h。 | 选定层后短序列；表 2 用 POPE 的 CUDA 时间，KV 的工具估计不能证明 allocator 峰值。 | 同表、同骨干比较；随机选择也可从蒸馏受益，提示必须锁住选择器。 |
| GRIP-VLM，2605.13375v1 预印本，partial，[§§4–5、表 1、附录 B/E](https://arxiv.org/html/2605.13375v1) | LLaVA 主干冻结，带预算输入的评分器先蒸馏再 GRPO；首阶段 10 epochs，GRPO 的 G=16，无已核总 GPU·h。 | 编码端一次或解码器多层渐减。不等同于宿主注意力改变。 | 多个 token 档和 OCRBench；单 token 分类/组合评分路线已经拥挤。 |
| RUTA，2608.04132v1 预印本，partial，[§3、表 1、§4.3](https://arxiv.org/html/2608.04132v1) | query 条件裁块、学习保留率、被删 donor 按语义及空间邻近度聚合到锚点。训练代价本轮未核。 | 进入 LLM 前就输出短的锚序列；裁图与聚合成本须计入。 | Qwen3-VL-8B TextVQA 1337→70.4 平均槽，82.3→73.1 分。动态平均码率与确定整块预算需分别看。 |
| MARC，ICLR 2026，[v3 §§3.2、4、附录 B](https://arxiv.org/pdf/2510.07915v3#page=6) | 视频记忆合并、C-GRPO、长教师对短学生；所查 RL 配方无总时长，4×H100 是另列的 SFT。`secondary-relay`，复用路 1 V2。 | 视频时间维压缩，未核单图 OCR 解码预算。 | 5k 视频、G=8，不能替代静态文档对照。 |
| FastOCR，2605.17447v1 预印本，partial，[§§3–4、表 2/4](https://arxiv.org/html/2605.17447v1) | 免训，解码期逐步移动焦点，跨层及相邻步复用。 | 全量底存，选读局部 KV。H800 上表 2 的注意力和整个 decode 分别测量；一次性早删须另测内存。 | 表 4 Qwen2.5-VL 在 OmniDocBench 的 dense / FastV / FastOCR 为 72.76 / 10.69 / 71.34。整页转录单列为压力测试。 |
| FEATHER，ICCV 2025 正式版，partial，[pp.4–6 早层顺序和提前删除实验](https://openaccess.thecvf.com/content/ICCV2025/papers/Endo_Feather_the_Throttle_Revisiting_Visual_Token_Pruning_for_Vision-Language_Model_ICCV_2025_paper.pdf#page=5) | 两阶段选 token，诊断保留相同位置、改在进入 LLM 前删除的结果；观察因果掩码下前部内容可流入靠后位置。 | 选中位置和发生删除的层位都影响质量；与证据提前转移的假设最有关。 | TextVQA 和定位更易暴露损失；普通问答允许弱选点获得接近的分数。 |

TPRL 的外部逐点 PPO、LLaVolta 的课程和 Matryoshka 的多尺度训练只作已有设计参照，沿用[总版图](../../../../knowledge/landscapes/2026-vtc-landscape.md)和[经典综合](../../../../knowledge/classic-vtc/EPIC-SYNTHESIS.md)的 `secondary-relay` 记录。未作领域覆盖率统计。

### 低成本与解码的额外对手

| 工作 | 可直接挑战的主张 | 核查边界与证据 |
|---|---|---|
| AsymVLM，预印本 2605.29535v1 | 冻结主干，在 1 张 A100 上用 1,500 条 DocVQA 训练评分器不足一小时。训练全头共享 soft mask，推理在 LLM 前物理取子序列，可逐样本调预算。 | 所查表 2 的 28/39/54% 是估计 FLOPs 节省，对应 75/65/50% 保留。文档结果涉及训练评分器的样本，复验要按文档隔离。[pp.7–8 表 2、p.12 附录 C/D](https://arxiv.org/pdf/2605.29535v1#page=12) |
| TGV-KV，预印本 2606.03075v1 | 文本引导的逐 token KV 驱逐是直接内存对照。 | §4.3 表 4 的 8k 设置，5% 档缓存尺寸 3.91→0.20 GB，不能据此推算 prefill 或分配器峰值。[表 4](https://arxiv.org/html/2606.03075v1) |

## 硬件原语与注意力塑形

| 原语、核查版本与定位 | 对本题究竟提供什么 | 部署/因果边界 |
|---|---|---|
| Native Sparse Attention，2502.11089v1，[§§3、5，表 4](https://arxiv.org/pdf/2502.11089v1#page=13) | 在压缩摘要、选块、局部窗口多路径上做可训练的硬件对齐稀疏注意力；8×A100，8k→64k 测试中的 attention 前向 2.1→9×、反向 1.1→6×。 | 表 4 的 decode 11.6×源自 65536/5632 等效读取比，列名为 Expected Speedup。随 query 再选块须保存候选；不能用其数字承诺 Qwen 早删的 decode ms。 |
| Mixture of Block Attention，2502.13189v1，[§§3.3–3.4 pp.9–10](https://arxiv.org/pdf/2502.13189v1#page=9) | 块级路由选择旧上下文，1M 长度最高约 6.5×，边界为 prefill 中的注意力。 | 所述生成用全注意力；所选块随查询而变。没有给 1–2M 像素图像或永久 KV 回收阈值。 |
| PyTorch FlexAttention，[v2.9.0 实现](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/nn/attention/flex_attention.py) | `create_block_mask` / `BlockMask` 描述注意力分块。默认稀疏掩码块 128。内核 tile、缓存 allocator 页、图像二维块和 LLM 已打包序列的长度分属不同坐标系。 | 只改变 mask 不会销毁 K/V 存储。16/32/64 个视觉槽的交叉点须按输入长度、卡型、密度、batch、索引生成与搬移开销测。 |
| 低秩注意力投影，[2608.26052v1 分析](https://arxiv.org/html/2608.26052v1) | 在 Q/K 上加低秩更新可改变 logits；可表示的分布变化还与输入协方差、softmax 饱和及跨头共享相关。 | 对 OCR 证据跨块可恢复性的外推属 `workspace-inference`。缩放 Q/K 范数即可降熵，必须配对受控换字、去块和保持长度的任务质量测量。 |
| 定长回放与自然生成，[LT-OPD v2 附录 E](https://arxiv.org/html/2609.32353v2)、[SCOPD 附录 G](https://arxiv.org/html/2609.34044v1#A7) | 共享同一参考输出前缀、同 token 数可以比较单步 decode；自然生成另外报告长度、提前 EOS、截断、正确率及 tok/s。 | 定长回放本身没有自然生成准确率。固定 max_new_tokens 仍允许不同 EOS 时间，不能单靠这个选项配平。 |

**缓存算例（`estimate`）**。Qwen2.5-VL-7B 的 28 层、4 个 KV 头、128 维头、BF16 对应每视觉槽每层 2×4×128×2=2,048 B。假设 1,280 个视觉槽，前 2 层仍留全 KV、后 26 层留 128 槽，视觉张量由 70 MiB 降至 11.5 MiB。如果前 2 层的历史 KV 也能在生成前安全切短，则持久张量另算。这里没有计文本、页尾空槽、视觉特征、内存池、临时双缓冲。晚释放只能改变释放后的常驻值，prefill 的全程峰值可能仍由前两层或视觉塔决定。[固定模型配置](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json)

### 源码、粒度与可复核入口

- **SCOPD** 可记 `core-path-verified`（静态）。作者训练仓库 `Enmingzz/scopd-repo@f9f3842a6ac66244c53d7d9e15a47d5b71914a96` 中，`train_scopd.py:training_step` 先让稀疏学生生成，随后在同一输出 ID 上计算教师、学生及可选的额外预算前向。`forward_kl`、`budget_jsd`、`select_response_tokens` 决定预测目标和输出位置。`build_config` 的 LoRA 含 Q/K/V/O 与 MLP 的 gate/up/down。包装器 `forward_pruned`、`generate_pruned` 对应稀疏前向和生成。默认 VisionZip 通过 patched Transformers 的 `generate(enable_visionzip=True,...)`，`cached_generate_pruned` 只用于 RandomPruner 辅助分支。因此新候选必须击败“固定同一个块算子 + SCOPD”，并清楚标出统一适配范围的移植臂。[训练路径](https://github.com/Enmingzz/scopd-repo/blob/f9f3842a6ac66244c53d7d9e15a47d5b71914a96/train_scopd.py#L116) · [短序列包装器](https://github.com/Enmingzz/scopd-repo/blob/f9f3842a6ac66244c53d7d9e15a47d5b71914a96/qwen_wrapper.py)
- **MoBA**，`moba_attn_varlen` 用块内均值路由后 gather，加上因果块内分支。它接收原始 K/V；存储释放由调用方决定。NSA 的正式版也将 decode 项列作预期读取比。[MoBA 固定源码](https://github.com/MoonshotAI/MoBA/blob/b5d58363311d3ca946f1ec444182727c15e338b5/moba/moba_efficient.py) · [NSA，ACL 2025 pp.7–9 表 4、§7](https://aclanthology.org/2025.acl-long.1126.pdf#page=7)
- **Tessera** 在 A100/H100 分别测试动态块掩码，H100 Q32/K16 和 A100 Q64/K64 对粗化的收益随形状和密度变化。**Block-Sparse FlashAttention** 的另一条实现先算 QK 再跳过低分 V/PV，A100 的 BM128/BN64 是实现配置。两项主要解释内核门槛，均没有给视觉槽数或 VLM 的缓存回收门槛。[Tessera 2609.25869v1 pp.8–11 图 6–8、表 2–5](https://arxiv.org/pdf/2609.25869v1#page=8) · [BSFA 2512.07011v1 pp.7–8 表 1–2](https://arxiv.org/pdf/2512.07011v1#page=7)
- **FlashPruner + LoFT**，可访问的作者稿 §§3.1–3.2 和附录 C 表 4 描述先训练投影后逐 token 选择器，再按式 9–10 联合更新选择器与语言模型，稀疏学生对齐冻结的稠密教师，同时支持提前退出和自投机解码。表 1 中 OCRBench 从 dense 83.80 降到 5% 档 33.80，OCR 未计入其报告的五项均值。两阶段均列 8×A800，时长未核。评分器内部的块稀疏与最终保留的图像整块需区别，decode 还含投机贡献。NeurIPS 2026 官方目录已核同题 poster 152441，机制定位来自所链接的作者稿副本。[会议目录](https://neurips.cc/Downloads/2026) · [论文入口](https://neurips.cc/virtual/2026/poster/152441)。[公开稿 PDF](https://pdfs.potentialhedge.com/pdf/8d078b7aa8324a3c9abcc08cf65bc6f0bf13a7ff2b1c3684105538a3de51bfb5.pdf)
- **复现状态**。Rescuing 的作者仓库在检索时未提供实现，RUTA 固定版本只含说明文件，均按 `docs-browsed`；复用原文配方的对照须标为移植。其余工作除明确列出代码路径者外均无本题运行验证。[Rescuing 仓库](https://github.com/EIT-NLP/Rescuing-Your-Pruning) · [RUTA 固定版本](https://github.com/Multimedia-Analytics-Laboratory/RUTA/tree/50de621160c662932c75b7b0acef873a5f4a0147)

补核记录（2026-12-02）。SCOPD 默认移植的 VisionZip 按 `img_mask` 同时 gather 位置、注意力掩码与输入嵌入，后续 LLM 确实接收短张量；训练脚本的默认保留率列表只含一个档。核心对手因此已经拥有稀疏后训练和入口处物理缩短两项。[SCOPD 固定 overlay](https://github.com/Enmingzz/scopd-repo/blob/f9f3842a6ac66244c53d7d9e15a47d5b71914a96/runtime/overlays/train/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L1586) · [训练配置](https://github.com/Enmingzz/scopd-repo/blob/f9f3842a6ac66244c53d7d9e15a47d5b71914a96/train_scopd.py#L311)

**低秩与长度的额外对照**。DoRA 在 LLaVA-1.5 的实验同时开放注意力和 MLP，表 4/10 的 rank 128、平均 67.6 对 LoRA 66.9 不能反推浅层 Q/K/V/O 就足以重排视觉证据。Dr. GRPO 展示按回答长度归一化会改变更新权重和输出分布。实验应同时登记自然回答与定长回放。[DoRA，ICML 2024，v1 pp.6–7、13](https://arxiv.org/pdf/2402.09353v1#page=6) · [Dr. GRPO，COLM 2025，v1 pp.6–8](https://arxiv.org/pdf/2503.20783v1#page=6)

### 与整块训练和早层驱逐直接相关的工作

**Foveated Compression**（2610.07729v2）冻结 Qwen2.5-VL-7B，将每个 3×3 区域蒸馏为 1 个摘要，再选择哪些区域恢复原分辨率，视觉塔全量运行。均匀压缩的 11.11% 入口预算与等槽缩图缺少显著差异；20.99% 选择优于随机区域，仍落后整体缩图。附录 A 分列 merger 6.9 RTX A5000·h、穷举生成标签 18.1 RTX A5000·h，尚有教师缓存及 selector 训练费用。因此“低成本、相邻块、蒸馏”已有完整 VLM 对照。[§§3.2–4.3、附录 A](https://arxiv.org/html/2610.07729v2)

**OmniSparse**（AAAI 2026，arXiv 2511.12201）联合处理不同注意力头的 Q/KV 稀疏与缓存缩减。长视频采用 256-token 块探测、块级注意力、逐 token 的 KV 压缩及按头读，作者列 256×H100 训练，总时数未核。块稀疏、可训练、缓存变短在同一系统中已有先例。文档 OCR、低成本的物理整块保留以及训练监督信号须另行比对。[§§3–4、附录](https://arxiv.org/html/2511.12201)

代码交叉核查还包括 [LT-OPD 预算配置](https://github.com/Yrxxxxxxxx1007/LT-OPD/blob/bfaafbaca89cfeb64dea8dd56d31d2faf7b0a6a0/src/training/v8.yaml#L56)、[短输入路径](https://github.com/Yrxxxxxxxx1007/LT-OPD/blob/bfaafbaca89cfeb64dea8dd56d31d2faf7b0a6a0/src/verl/models/transformers/qwen3_5.py#L287)、[EPIC 的 LLaVATrainer_KD.compute_loss](https://github.com/ZichenWen1/EPIC/blob/b2ed9cdfda546bd10c0100e92624d30ccf58af59/llava/train/llava_trainer_KD_from_pretrain_dart.py#L159) 与 [MARC 中的 compress_video_hidden_states_global](https://github.com/Gimlettt/MARC/blob/2ad32c5b5a45f845ef6e498db81800af137b34cd/qwen2_5_vl/modeling_qwen2_5_vl%28compress%29.py#L498)。MARC v3 p.8 Fig.5 的 A6000 数字是整模型峰值和视频生成时延；不能与单图逻辑 KV 字节混用。

**Sparsity Forcing 的预算纠错。** 正式版 p.7 图 3、图 4a 与 p.8 已扫推理阈值，含训练区间外设置；p.7 表 3 还包含 MoBA block=256 与按块锐化的对照。`p=.975` 应称论文默认点。逐请求预定整块数、驱逐前的监督机制及等物理槽数下的收益仍可单独问。图 4c 的 prefill 延迟曲线至 200k；图 4d 展示的解码显存横轴至 64k，p.8 文字将最高倍数概括到 200k。图文分列，此处不用这些倍数估计本题收益。[正式版 pp.6–8](https://proceedings.iclr.cc/paper_files/paper/2026/file/fc034d186280f55370b6aca7a3285a65-Paper-Conference.pdf#page=7)

**S²Prune**（2609.01224v1，附录 A.6、§5.4 表 3）在 decoder 第 0 层后真实删除，同步切该层 KV、hidden、掩码与 M-RoPE。RTX 5090、POPE、Qwen2.5-VL-7B 的 576→64 槽，prefill 56.97→28.66 ms，KV 31.50→4.50 MB。它是零训练的浅层驱逐对手。**DiFiT**（2611.15069v1，§§III、IV、VI）冻结主干，以全视觉概率监督同一评分器，嵌套多档训练、硬 top-k 并评 OCRBench、DocVQA、TextVQA。其讨论明确提出可让保留 token 聚合丢弃区信息；泛称“未来尝试聚合”已缺少区分度。[S²Prune](https://arxiv.org/html/2609.01224v1) · [DiFiT](https://arxiv.org/html/2611.15069v1)

**LearnPrunerV2**（2610.36986v1）冻结 VLM，训练逐层评分器并使用文本 shadow token；将平均预算展开为各层槽数。表 6 的 6.2× prefill、3.7× 总时间、8.7× KV 对应 A100 上 LLaVA-NeXT-7B/POPE 的 2880→160 配置。**DiFiT** §IV 报单 RTX 5090 上约 144k 样本一轮，表 IV 含 MVBench 的 prefill 和整模型峰值显存，训练时长未核。上述设置不支持本课题硬件预算外推。[LearnPrunerV2 §§3.3、4.3](https://arxiv.org/html/2610.36986v1) · [DiFiT §IV](https://arxiv.org/html/2611.15069v1)
