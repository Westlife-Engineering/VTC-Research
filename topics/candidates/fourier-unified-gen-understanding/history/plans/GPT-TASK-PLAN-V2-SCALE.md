# V2 增量探索任务书（路 4 / 4 · Scaling 版）：放宽零训练与 1K 尺度——统一多模态正交频谱共享表征、2K–4K / 长视频 DiT 训练感知频域流

> **给执行主进程（GPT Orchestrator）的独立增量运行约定**：本任务是 [V1 任务书](GPT-TASK-PLAN.md) 的**高格局 Scaling 增量版**，**独立连续运行 Phase 0–4（已获连续执行授权）**，仅复用 [vtc-literature-review-and-ideas/SKILL.md](../../../../../.agents/skills/vtc-literature-review-and-ideas/SKILL.md) 中 `Method` 轨道的查新判据、`Scope Gate` 与评分公式，不引入段间人工选题暂停。主进程握有本路线内最终处置权（`推进` / `暂缓` / `终止`）。
> **核心增量定位**：V1 判「终止（`V=2.75, P=2`）」，源于三道人为窄墙：① 4B 锁在 1024² 免训步进正面撞死 *SPEED*/*AViTS*；② 4A 因不敢做轻中量训练/动表征接口，放弃了核心矛盾（理解–生成双编码器冲突），叠在 *UniLongGen*+*TaylorSeer* 后退守到仅省 37.5% 局部流量的旧图 V 跳读；③ 2×2 局部 Haar 被 4 个空间均值代数等价击穿。本轮**正式放宽至 4–8×A100/H100（80GB）轻中量训练/后训练/接口适配 + 2K–4K 超高分 / 长视频 DiT / 统一表征重构 / 10–50 轮长编辑**，保留 Fourier/小波正交主干，冲刺 **`L3+ / L4` 顶会主文方法**。
> **严禁覆写 V1**：保留 V1 全部 5 份文件只读不动，V2 所有增量产出统一使用 `*-V2.md` 独立命名，最终交付 2 页可读导读 `../../literature/READABLE-GUIDE-V2.md`。

---

## 0. 全局硬约束、V1 复用边界与 V2 放宽清单

1. **工作层级与只读红线（遵循 `VTC Research/AGENTS.md` §1–§6）**：
   - 限定 **Tier 1（增量文献、训练型原语与方法架构）+ Tier 2（多卡规模实验协议与静态资产核查）**；严禁安装依赖、下载权重或启动 GPU 运行；未实跑命令标 `unverified`，显存/GPU·h 估测标 `estimate` 并写明依据。
   - 兄弟库 `c:\Users\ZENGZX\Desktop\MLLM` 及其他路线目录**严格只读**；本目录 V1 档案（`../versions/STATUS-V1.md`、`01`、`02`、`../../literature/READABLE-GUIDE.md`、`GPT-TASK-PLAN.md`）**只读复用，绝不覆写**。
   - 证据标签与正交状态纪律同 V1；摘要仅作初筛，严禁冒充全文证据。
2. **V1 资产强制复用与“三条永久禁回头路”黑名单**：
   - **直接继承，严禁重扫**：V1 `01`/`02` 已核的 20+ 篇免训推理/缓存对手（*SPEED*、*AViTS*、*SpecKCast*、*FreqCa*、*SeaCache*、*DDiT*、*MrFlow*、*FreqEdit*、*UniCache*、*UniLongGen*、*G²TR*、*UniCompress*、*TACT-KV*、*ReadKV*、*SANTA*、*BSFA*、*BLASST*、*ScoutCache*、*RefineKV*、*MC-Sparse*、*CVSA*）、BAGEL 固定源码 `qwen2_navit.py#L505-545` 及 128 项有理数等价教训。
   - **V2 三条永久禁入红线**：
     1. 禁止再做「1024² 单图冻结 DiT 免训渐进分辨率 / 仅换正交基（DCT/DWT/FFT）/ 简单叠加 TeaCache」（已被 *SPEED* 附录 F + *AViTS* 表 4 封死）；
     2. 禁止再做「叠在 *UniLongGen* + *TaylorSeer* 之后、仅压历史 V 带宽的局部读优化」（已被 $1-0.375fa+b$ 与 `P=2` 证伪）；
     3. 禁止任何在 2×2 等极小局部块上可被空间均值/位置对均值代数等价复现的伪频域方案。
3. **V2 明确放宽的 4 项边界**：
   - **算力与训练自由度**：从“单卡 24G 零训练 + BAGEL NF4”升级为 **4–8×A100/H100（80GB）学术主流多卡**，允许冻结大主干主体 + 数十至数百 GPU·h 级的轻中量训练/后训练/LoRA/频域桥接器/残差解码头（仍禁止百卡从头预训练 7B+ LLM 或 12B DiT）。
   - **解除 V1 A1 的窄对象约束**：取消 `../versions/STATUS-V1.md` L23“只做有源图/历史可回读对象”的限制，允许通过**训练感知的条件高频残差生成**攻克像素级保真硬墙。
   - **Scaling 主战场**：聚焦 **统一双端共享表征、2K–4K 超高分图像（16k–64k latent token）、长视频 DiT（40k–150k+ 时空 token）、或 10–50 轮超长交错编辑**。
   - **重构不锁死宿主**：若 Phase 3 触发至多 1 轮重构，明确授权跨 `4A`/`4B` 子切口或更换宿主重构（避免重演 V1 被焊死在 BAGEL 旧图 V 里的结局）。
4. **重点探索的 4 个 V2 高格局切口（Phase 2 择优聚焦 1–2 个最强主方法，绝不摊大饼）**：
   - `S1` **统一 MLLM 的「低频语义–高频纹理」正交频谱共享桥接器（4A 破局）**：直面双视觉编码器冗余与 *UniCompress* 硬压掉画质（FID 12.73→17.22）的死结。用多级 2D-DWT 或全图/大块 2D-DCT 将潜特征正交拆解为「低频全局语义基底（理解端 4×–16× 压缩输入）」+「稀疏高频残差谱带（生成/编辑/读字按需条件叠加并可逆重建）」，在 4–8×A100/H100 上仅训轻量谱桥接器 + 高频注入头 + LoRA，实现单套频域表示同时推进理解与生成帕累托前沿。
   - `S2` **2K–4K 超高分辨率 DiT 的「训练感知多级频域稀疏流匹配」（4B 图像 Scaling 破局）**：突破 *SPEED* 晚步仍须回 4K 稠密全图自注意力的硬顶。基于开源 1K/2K DiT（FLUX / Qwen-Image / SD3.5 / SANA），用轻量微调/LoRA 把 2K–4K 生成重构为多级小波/大块 DCT 渐进流——全局自注意力全程只在 4×–16× 缩减的低频子带上跑，高频子带仅在晚步走稀疏能量路由的局部窗口/谱残差分支，用训练直接把频带演化次序写稳，在 2K–4K 冲击 **3×–6× 真实端到端加速**。
   - `S3` **长视频 DiT 的「3D 时空小波/DCT 训练感知稀疏化与可逆重建」（4B 视频 Scaling 破局）**：针对 5–10 秒 720p/1080p 视频 DiT（Wan2.1 / HunyuanVideo / CogVideoX，40k–150k+ 时空 token），利用跨帧极高时空低频冗余，在 DiT 入口/内部做多级 3D 小波（或时间 1D-DCT + 空间 2D-DCT），全留时空低频 LLT + 按运动/文本能量保留紧凑 Top-$p$ 高频序列（原生兼容 FlashAttention，不写复杂稀疏核），经轻量 LoRA/步蒸馏微调直接预测稀疏频谱速度场，末步精确逆变换回视频潜空间。
   - `S4` **超长 10–50 轮图文编辑的「训练感知层次频谱视觉记忆」（4A 长编辑破局）**：把压缩从冻结读 V 前移到历史写入与跨轮记忆路由——极低频全历史常驻槽（永不丢早期布局）+ 按块稀疏高频谱库 + 训练得到的指令条件频带检索门，**同时砍掉历史 K+V 驻留与 QK 长度**，正面超越 *UniLongGen*（逐出丢旧细节）与 *FreqEdit*（多轮保真与遵从冲突）。
5. **并发、单写者与模型分派**：
   - 同一时刻并行活跃子代理 ≤ **2 个**（上限 ≤ 3）；子代理不再派发下级代理；主进程统一写盘。

| 角色 / 代理名 | 所属阶段 | 并发方式 | 指定模型与推理档 | 核心权责 |
| --- | --- | --- | --- | --- |
| **主进程 Orchestrator** | 全程统筹、路线处置与起草 `../../literature/READABLE-GUIDE-V2.md` | 串行主控 | **`gpt-6.2-astra (high)`** | V1 继承、增量防扎堆快检、文档总装，握有红灯处置、至多 1 轮重构授权、是否启动 `W4` 与最终「推进/暂缓/终止」定论权 |
| `W1-V2-Unified-And-4KVideo` | Phase 1（增量扫训练型统一视觉 Tokenizer/桥接器 + 2K–4K/长视频 DiT 训练型频域压缩与渐进流） | 与 `W1-V2-PostTrain` 并行 | `gpt-6.2-sol (high)` | 补齐 *UniTok/TokenFlow/SemHiTok/Show-o2/OpenUni/WF-VAE/DC-AE/SANA/Pyramid Flow/DFM/Diffusion-4K* 等（上限 ≤25 篇，跳过 V1 已有） |
| `W1-V2-PostTrain-Primitives` | Phase 1（生成端后训练/蒸馏压缩对手 + 理解端频域主干跨向迁移原语） | 与 `W1-V2-Unified` 并行 | `gpt-6.2-sol (high)` | 补齐 *HiLo-Token*(同算力 SFT+蒸馏)、*Edit-R2*、*REPA* 频域蒸馏，以及 *Fre-Res/FreshMem/FMVR/Braco* 跨向原语（上限 ≤12 篇） |
| `A1-Fact-Audit` | Phase 1 审核（聚焦 2K–4K/视频 DiT 真实端到端加速口径、统一模型双端分数与撞车核查） | 独立干净上下文 | `gpt-6.2-sol (high)` | 严查 *Pyramid Flow*/*DFM*/*WF-VAE*/*UniTok* 等训练型强对手是否已覆盖核心切口 |
| **`W2-Method-Architect`** | Phase 2（择优锁定 1–2 个高上限主战场、4 道硬墙推演、起草 1–3 个 `L4` 潜力完整 `Method`） | 单路深度推理 | **`gpt-6.2-astra (high)`** | **刀刃 1**：设计免疫 2×2 均值等价、直接砍主干注意力/消除双编码器、整机上限 ≥2× 或双端 Pareto 突破的大方法 |
| `W3-Novelty-Scout` | Phase 3a（继承 V1 + V2 `W1` 台账，仅补候选特有组合的增量完整近邻） | 串行辅助 `W3-Judge` | `gpt-6.2-sol (high)` | 精准增量查重，重点排查 2024–2026-12 训练型统一表征、4K/视频小波 DiT 完整对手 |
| **`W3-Judge-Redteam`** | Phase 3b（完整方法 Δ 裁决、反空间均值等价门、主干瓶颈占比门、Scope Gate、Method 评分 + **路线级裁决**） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 2**：前置锁死 `P≥3`（冲 `P≥4`）与反空间均值等价门，全灭时允许跨子切口/换宿主重构 1 轮 |
| `W4-Scale-Exp-Designer` | Phase 4a（核查两级多卡验证设计：Tier-P 单卡 80GB 小时级物理上限探针 + Tier-S 4–8 卡微调主实验） | 串行（仅存活时启动） | `gpt-6.2-sol (high)` | 核实开源 2K–4K/视频 DiT 或统一模型微调显存、FlashAttention 兼容、GPU·h 与强对照；若不可行退回 `W3-Judge` 复议 |
| **`A4-Final-Audit`** | Phase 4b（**在导读完成后**终审全部 V2 文档、代数不等价验证、端到端加速账本与导读真实性） | 独立干净上下文 | **`gpt-6.2-astra (high)`** | **刀刃 3**：终审反空间等价证明、真实整机加速算账、训练公平锁与导读结论 |

---

## 1. V2 目标交付物清单（全部独立落盘于 `topics/candidates/fourier-unified-gen-understanding/`）

| 文件 | 阶段 / 负责人 | 核心内容 |
| --- | --- | --- |
| `../versions/STATUS-V2.md` | Phase 0 建档，全程更新 | V1 继承与禁入黑名单、V2 增量防扎堆快检结果（分列统一表征/4K DiT/长视频 DiT）、审核纠错链与最终恢复点 |
| `01-V2-DELTA-LANDSCAPE.md` | Phase 1（主进程合并） | 顶部 1 页增量摘要 + ① 训练型统一 Tokenizer & 2K–4K/视频 DiT 增量台账（≤25 篇）+ ② 后训练蒸馏与频域跨向原语库（≤12 篇） |
| `02-V2-SCALE-METHODS-AND-VERDICT.md` | Phase 2–3（主进程收口） | 顶部「1 分钟 V2 裁决表」+ 4 道新硬墙推演（反空间均值等价、主干瓶颈占比 ≥2× 上限、同训空间对照、多卡预算）+ 1–3 个完整 `Method` + 完整近邻 Δ 矩阵、Scope Gate、Method 评分与**路线级裁决** |
| `03-V2-SCALE-EXPERIMENTS.md` | Phase 4a（仅存活时产出） | **两级多卡验证设计**：Tier-P（1×80GB 小时级物理探针：多级小波/DCT 稀疏重建误差上限或理解–生成频带敏感度扫描）+ Tier-S（4–8×A100/H100 天级轻中量微调主实验、画质/指令遵从/细字回指完整评测与固定资产，命令标 `unverified`） |
| **`../../literature/READABLE-GUIDE-V2.md`** | Phase 4b（主进程写稿 → `A4` 终审定稿） | **2 页高信噪比决策导读**：① 放宽零训练与 1K 后本路是否翻盘（`推进/暂缓/终止`）；② 首选 Method 大白话解读（为何不再撞 *SPEED* 且免疫 2×2 均值等价）；③ 相对 *Pyramid Flow*/*DFM*/*WF-VAE*/*UniTok*/*TeaCache* 的真实赢面；④ 4–8 卡 GPU·h 账本与 Tier-P 探针；⑤ 统一 **V2 四路横向 PK 卡** |

---

## 2. 分阶段增量任务编排

### Phase 0：继承 V1 档案 + 增量防扎堆快检（主进程直执，`astra`）
1. 只读复核本目录 V1 `../versions/STATUS-V1.md`、`../../literature/02-METHODS-AND-VERDICT.md`、`../../literature/READABLE-GUIDE.md`，固化“三条永久禁入红线”。
2. **2026-06 至 2026-12 增量防扎堆快检**：分别针对 ① 训练型统一频域 Tokenizer/桥接器、② 2K–4K 超高分 DiT 训练感知频域流、③ 长视频 DiT 3D 小波/DCT 稀疏化做快速密度排查，标出拥挤度分级。

### Phase 1：双路增量调研（2×`sol` 并行 → `A1` `sol` 审核）
- **`W1-V2-Unified-And-4KVideo`（`sol`，上限 ≤25 篇，跳过 V1 已收）**：
  1. **训练型统一视觉 Tokenizer 与轻量双端桥接**：*UniTok*、*TokenFlow*、*SemHiTok*、*DualViTok / ILLUME+*、*Show-o2*、*OpenUni / BLIP3-o / MetaQuery*，并深读 V1 仅浅核的 *SpectralAR* 与 *Spectral Image Tokenizer*（ICCV 2025）；
  2. **2K–4K 与长视频 DiT 训练型频域/高压缩潜空间与渐进流**：*WF-VAE*（CVPR 2025）、*DC-AE / SANA / SANA-Video*、*Pyramid Flow*、*Decomposable Flow Matching (DFM)*、*Diffusion-4K*、*VideoDiffCR*、*FreqFlow* 及 2026 下半年新作。
- **`W1-V2-PostTrain-Primitives`（`sol`，上限 ≤12 篇，跳过 V1 已收）**：
  1. **同算力后训练/蒸馏对手**：将 *HiLo-Token*（SFT+8 步蒸馏）、*Edit-R2*（多轮编辑后训练/RL）升级为正面同算力对手，并查 REPA 系表征对齐与少步频带蒸馏；
  2. **理解端频域跨向迁移原语**：回查种子 `fourier-backbone-landscape/GUIDE.md` 已核但 V1 未用的 *Fre-Res*、*FreshMem*、*FMVR*、*Braco* 参数化机制。
- **`A1-Fact-Audit`（`sol`，独立干净上下文）**：核实关键训练型对手的真实算力、画质指标（FID/GenEval/DPG/VBench）与端到端延迟口径，确认未漏重大新作后放行 Phase 2。

### Phase 2：择优定主战场、4 道硬墙与完整 `Method` 起草（`W2-Method-Architect`，`astra`）
- 择优聚焦最有赢面的 1–2 个切口，起草 **1–3 个真正高上限的完整 `Method`（允许仅交 1 个最强方案或诚实判无解）**，须全部过以下 **4 道新硬墙**：
  1. **反空间均值等价门（前置拦截，不等到 A4 爆雷）**：每个候选必须主动构造最强同存储空间替代（局部均值、拉普拉斯/多尺度空间金字塔、位置残差），自证多级/全局正交基或 3D 时空频谱的不可替代预测；
  2. **主干瓶颈占比硬门槛（前置锁死 `P≥3`，冲 `P≥4`）**：禁止切入占总耗时 <15% 的末梢子段；必须直接压减 **DiT/MLLM 主干注意力序列长度 $N$**、**消除双视觉编码器冗余**，或在 2K–4K/长视频上具备经数据流核算的 **整机端到端理论加速上限 ≥ 2.0×**（或理解–生成双端帕累托前沿实质推进）；
  3. **同训练条件与强工程对手双对齐（`AGENTS.md §7 #4, #7`）**：强制配齐**同初始化、同数据暴露、同参数量的空间压缩对照**（剥离微调红利）；4A 正面对比原生双编码器、轻量桥接器（*OpenUni/MetaQuery*）与 *UniCompress/G²TR*；4B 正面对比训练型对手（*Pyramid Flow/DFM/DC-AE+SANA/WF-VAE*）与推理缓存对手（*SPEED/TeaCache/TaylorSeer/FreqCa*，含正交叠加行），端到端时间必须计入正反变换、数据重排与 VAE；
  4. **FlashAttention 兼容与学术多卡现实算力**：优先生成紧凑连续序列原生兼容 FlashAttention（规避复杂手写稀疏 V 内核），明确给出 4–8×A100/H100 的可训参数量、数据规模与 GPU·h 估测（`estimate`）。

### Phase 3：增量完整查新与路线级裁决（`W3-Novelty-Scout` `sol` → `W3-Judge-Redteam` `astra`）
1. **`W3-Novelty-Scout`（`sol`）**：继承 V1 + V2 `W1` 台账，仅补 Phase 2 候选特有组合的增量完整查重（2023–2026-12）。
2. **`W3-Judge-Redteam`（`astra`，独立干净上下文）**：执行 Stage A（Novelty `≥L3` 冲 `L4` + Falsifiability + Scope Gate + 反空间均值等价门 + 主干瓶颈占比门）、按 `Method` 公式 **`V = 0.30*N + 0.30*S + 0.25*P + 0.15*C`** 打分（目标冲 `P ≥ 4`，单列 `T` 与 `R` 备注），并必交**路线级裁决**；若全灭，允许主进程授权 `W2` **跨子切口/换宿主至多重构 1 轮**，仍不过则直接终止。

### Phase 4：两级多卡验证设计 → 撰写 V2 导读 → 独立终审（`W4` `sol` → 主进程写导读 → `A4` `astra` 终审）
1. **`W4-Scale-Exp-Designer`（`sol`，仅存活时启动）**：设计 `03-V2-SCALE-EXPERIMENTS.md`——① **Tier-P（1×80GB 小时级物理上限探针）**：跑 4K/视频潜空间多级小波/DCT 稀疏重建误差上限或统一模型理解–生成频带敏感度扫描，先证伪物理假设；② **Tier-S（4–8×A100/H100 天级轻中量微调/适配主实验）**，含画质、指令遵从、细粒度文字与定位回指完整协议；若算账翻车或显存不可行，退回 `W3-Judge` 定向复议。
2. **主进程起草 `../../literature/READABLE-GUIDE-V2.md`（`astra`）**：2 页平实中文，正面回答路 4 在放宽训练与 2K–4K/长视频后是否实现翻盘，附统一 **V2 四路横向 PK 卡**。
3. **`A4-Final-Audit`（`astra`，独立干净上下文）**：终审 `../../literature/READABLE-GUIDE-V2.md` 及全部 V2 文档、反空间均值等价自证、端到端加速上限与训练公平锁；主进程修正定稿后闭环。

---

## 3. 三种结局的自主处置闭环（全程无需人工介入）
1. **结局 A · Phase 0 红灯**：主进程将最接近完整工作交 `W1` 优先深核，自主收敛或提前产出终止版 `../../literature/READABLE-GUIDE-V2.md` 经 `A4` 终审交付。
2. **结局 B · Phase 3 全灭 / 窄化熔断**：`W3-Judge` 写清淘汰依据；仅当存在具体替代机制时主进程授权 `W2`（可跨 `4A`/`4B` 或换宿主）至多重构 1 轮并复评；否则跳过 `W4`，产出终止版 `../../literature/READABLE-GUIDE-V2.md` 经 `A4` 终审交付。
3. **结局 C · 有候选存活**：`W3-Judge` 给路线首选 → `W4` 核查两级多卡验证可行性（若推翻假设由 `W3-Judge` 复议）→ 主进程起草 `../../literature/READABLE-GUIDE-V2.md` → `A4` 终审定稿。**终审定稿即全部完成，直接交付最终路线结论。**
