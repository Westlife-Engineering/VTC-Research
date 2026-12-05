# Fourier-Backbone VTC 调研进度

## 2026-12-05 11:14 · gpu39 Fourier-LLaVA 原计划与 RefCOCO 验收完成

**已完成**（gpu39 Tier 3 本轮）。执行进度 `bounded-repro-verified`，资源 `ready`，最近运行 `passed`。原计划 85/85 单元，20 格全量质量与 3,600 条测速记录验收。Vanilla ScienceQA-IMG +2.66 pp 单列未对齐，保留正式和 CQM-A 对照。RefCOCO validation 180/180 分块，每臂 25,080 条，逐题对齐与七项原生分数重聚合通过。本轮 GPU 进程释放。 [运行与验收报告](experiments/fourier-llava/RUN-REPORT-GPU39.md) · [实验计划](experiments/fourier-llava/EXPERIMENT-PLAN.md)

## 2026-12-05 03:03 · 原计划验收，RefCOCO validation 五臂运行中

**进行中**（gpu39 Tier 3）。四库与正式效率 85/85 单元已验收，原计划 GPU 进程释放。Vanilla ScienceQA-IMG +2.66 pp 为唯一未对齐格。用户授权追加锁定 val 的五臂 RefCOCO，每臂 36 个分块、25,080 条表达式。数据分块与锁定源文件已复核，五臂 tmux 作业已启动。原计划执行进度 `bounded-repro-verified`，RefCOCO 资源 `ready`。继续按分块验收、保留原始输出和故障证据，最终停在 Git 提交前。[原计划结果](experiments/fourier-llava/RUN-REPORT-GPU39.md) · [增量计划](experiments/fourier-llava/EXPERIMENT-PLAN.md#6--refcoco-validation-五臂全量定位评测)

## 2026-12-05 00:06 · gpu39 更新验收停靠规则

**进行中**（gpu39 Tier 3）。用户授权跑完可独立验收的全部单元。校准 ±2 pp 改为诊断阈值，每个超限格最多两次单因素诊断，正式有效但偏差超限就单列未对齐并继续。补测与测速优先定位并复测受影响单元，无法修复的缺项保留证据，其余独立单元继续。Vanilla ScienceQA-IMG 正式 69.46% 与同卡 CQM-A 64.90% 分开留档。资源 `ready`，执行进度 `small-scale-eval-done`（校准运行中）。[gpu39 运行记录](experiments/fourier-llava/RUN-REPORT-GPU39.md)

## 2026-12-04 23:26 · Fourier-LLaVA gpu39 获准续跑

**进行中**（gpu39 Tier 3）。用户授权将 Vanilla ScienceQA-IMG 的 +2.66 pp 单列为未对齐并续跑，其余校准格保留 2 pp 门槛。原评测记录继续作为正式结果，CQM-A 提示对照单独保存。对账偏差优先排查评测协议差异，硬件归因仍缺实证。正式调度器复用 34 个已验收单元，动态配对卡 0–9 的空闲设备。执行进度为 `small-scale-eval-done`，资源为 `ready`。[gpu39 运行记录](experiments/fourier-llava/RUN-REPORT-GPU39.md)

## 2026-12-04 · Fourier-LLaVA gpu39 停在首轮论文校准

**待拍板**（LLaVA 校准门槛）。Tier 3 在双卡 RTX 2080 Ti FP16 上通过短跑、五臂同页探针和四库冒烟，完成 Vanilla/F144 的 GQA 与 ScienceQA-IMG 四格全量校准。Vanilla 的 ScienceQA-IMG 为 69.46%，高于论文参照 2.66 pp，超过 2 pp 门槛。原生逐题重聚合、同题输入和选项解析审查均已通过。其余六格校准、两库补测和正式测速待校准裁决。本轮 GPU 进程已释放。[实测和校准排查](experiments/fourier-llava/RUN-REPORT-GPU39.md)

LLaVA 的执行进度为 `small-scale-eval-done`（首两臂两库全量，五臂冒烟），资源为 `ready`。最近一次调度结果为 `failed`（首轮校准门槛，四个任务单元各自通过产物验收）。续跑从正式根目录已验收的 34 个单元继续，剩余阶段以对该校准偏差的明确裁决为恢复条件。

## 2026-12-03 · Qwen 单页测速收官；Fourier-LLaVA 3090 方案与配置就绪

Qwen2.5-VL-3B 单页五档分辨率阶梯测速（DocVQA qid 56438，共 1,250 次请求）已完成：最高档纯 LLM prefill 加速 2.36×（116.3 → 49.3 ms），因 ViT 占 TTFT 63–67%，16-token 端到端 1.02×、64-token 0.97×。 [单页测速报告](experiments/v2-lmms-clean/s2a-profile/SINGLE-PAGE-LATENCY.md) · [Qwen 汇总入口](experiments/v2-lmms-clean/README.md)

下一阶段切至实验室 `gpu41`（RTX 3090）推进 Fourier-LLaVA-1.5-7B 五臂评测与效率实验；已完成跨机环境脚本、权重锁、可审计 `llava_compat.py`（`cache_position` + 本地绝对路径 CLIP）及实验计划审查，待 `gpu41` 实机验证。 [LLaVA 实验计划](experiments/fourier-llava/EXPERIMENT-PLAN.md) · [跨机配置](experiments/fourier-llava/README.md)

## 2026-12-03 · 两库全量质量诊断完成

OCRBench 1,000 题原生 783 → 719，HME100k 大小写复算 799 → 731。DocVQA validation 5,349 题官方 ANLS ×100 为 92.701 → 85.126。两库共 6,349 条配对记录，分桶与每库 25 条退步例均已验收。按用户指令停在质量诊断，等待审查。 [全量结果与逐题诊断入口](experiments/v2-lmms-clean/STAGE-2A-REPORT.md)

## 2026-12-03 13:23 · DocVQA W1 全量重跑已启动

单卡 RTX 4090 从头运行 5,349 题。原生 Chat 使用默认日志级别。评测成功并验证 5,349 条原生样本后，后台顺序执行 OCRBench 与 DocVQA 两库 CPU 诊断。运行记录位于仓外 `logs/s2a-docvqa-restart-20261203T052337Z/`；旧 W1 目录完整移至 `logs/archive/20261203T052337Z/s2a-full-docvqa_val-W1/`，四个文件 SHA-256 均已复核。

## 2026-12-03 · 服务器仓库整理完成

服务器仓库已对齐 GitHub main 的 `29e759f`，V2 项目脚本和插件已归位，原生成果、环境与重资产留在仓外。已通过离线 CLI 入口和 Git 忽略规则核验。本次仅完成目录整理，DocVQA W1 全量与独立测速等待下一步指令。 [迁移记录](experiments/v2-lmms-clean/SERVER-LAYOUT.md)

## 2026-12-03 · V2 Stage 2A 按预算停靠

OCRBench 原生 783 → 719 / 1000（对→错 101，错→对 37），仅修正 HME100k 后 799 → 731。DocVQA W0 全量 ANLS 92.701/100；W1 完成 2,614/5,349，保留同题前缀，不报全量分。3.5 小时预算停靠，测速与上探尚无 GPU 测量。两库质量、错例与脚本见[实测报告](experiments/v2-lmms-clean/STAGE-2A-REPORT.md)。

## 2026-12-03 · V2 Stage 0–1 完成，停在两库对账点

MME 2148.43 → 2127.02（-21.41 原始分），TextVQA val 78.49 → 76.24（-2.25 个百分点）。 MME 两臂偏差分别为 +10.13 和 +16.22 分，方向与论文一致，满足预设继续条件。TextVQA 两臂偏差为 +0.89 和 +0.14 个百分点，论文的两臂差为 −1.50 个百分点。 MME 每图压缩 56.70%，TextVQA 每图压缩 57.10%。Table 4 给出的 553 → 236（−57.3%）是论文汇总均值，未披露这两库各自的绝对 #I。 [对账表、命令与原始日志定位](experiments/v2-lmms-clean/RUN-REPORT.md)

## 恢复点 · 2026-11-30

| 阶段 | 状态 | 已有产物 / 下一步输入 |
|---|---|---|
| 0 · 本地种子 | 完成 | 下列 SEED-INVENTORY 与双路检索表 |
| 1a · 变换主干 / 谱信号 | 通过 A1 | [01 全景](01-FOURIER-LANDSCAPE.md)。用户已授权各阶段通过独立审核后连续执行至 A4。 |
| 1b · Extra Idea 血统 / A1 | 通过 A1 | [02 血统](02-EXTRA-IDEA-GENEALOGY.md)。21 个目标、53 个机制行、87 篇非 Fourier 邻居。 |
| 2 · 任务与基线 / A2 | 通过 A2 | 以过审论文的主表为计数母集 |
| 3 · 开源复现 / A3 | 通过 A3 | [04 资产与复现](04-REPRO-PLAYBOOK.md)，7 个 Fourier 版本、12 项优先基线和 6 项固定评测。 |
| 4 · 综合 / A4 | 通过 A4 | [研究总览](SYNTHESIS.md)。独立复核数字、权重、成图与修订项已完成。 |

本次使用 Tier 1 文献整理与 Tier 2 静态核查。六会范围内核到 3 个变换主干、11 个谱近邻与 2 个缓存表示边界，近六个月预警另列 7 族。主表对手计数涵盖 43 个基线家族。全部方法的执行状态为 `not-run`，最近结果为 `n/a`。实际硬件与环境情况 `unchecked`，各方法公开资源在[复现手册](04-REPRO-PLAYBOOK.md)分别标记。主进程直执 Phase 0，客户端未提供可独立核验的主进程型号与推理档位回执。分工与交付规格见[任务书](GPT-TASK-PLAN.md)。

## SEED-INVENTORY

以下论文信息沿用旧资料时标为 `secondary-relay`。本轮本地清点数量为文件数量，旧档的论文阅读状态与本专题的原文复核进度单独记录。

| 只读入口 | 盘点结果 | 进入下一阶段时的用途 |
|---|---|---|
| [05-transform-coding](../../../MLLM/maintenance/research/visual-token-compression-research/cards/05-transform-coding/) | 已查 5 张卡的机制字段。TACT-KV 对三轴视觉 KV 做 DCT 并按频率配比特。AttentionPack 的候选信号为截断 SVD 与动态解压秩。另三张分别使用高斯、稀疏字典、按语义标签量化。 | TACT-KV 核验输出表示和缓存字节；AttentionPack 核验谱参与压缩的具体步骤。分别登记槽数、秩与比特。 |
| [06-hybrid](../../../MLLM/maintenance/research/visual-token-compression-research/cards/06-hybrid/) | 已查 29 张卡的机制字段。Beyond Selection 对应 Braco。FreshMem 的历史视频表示含多尺度频率系数与稀疏残差，应回查保留的时间轴及送入 LLM 的内容。VisionTrim 与 RESTORE 提供空间选择和回收的血统检索入口。 | Braco 以一个身份出现；FreshMem 加入视频主干候查。卡片归档桶与论文纳入资格分别判定。 |
| [Fourier / Braco 资产记录](../../../MLLM/maintenance/research/2026-11-14-fourier-questions/assets.md) | 2026-11-14 固定了两套代码、Fourier 144 槽权重清单、Braco 训练入口与 LLaVA 的 POPE 评分链。 | 提取下表的版本；Phase 3 再查官方发布和权重分片。POPE 子集按图片分组，预测与标签须同 ID、同序。 |
| [经典 VTC 索引](../../classic-vtc/INDEX.md) | 22 个论文身份，其中 17 条增量记录与 5 条四会库映射。 | 用 FastV、DivPrune、VisionZip 等回查层内预算、选择与合并谱系；进入频次榜需有目标论文主表的实列。 |
| [已有频域–空间综述](../freq-spatial-hybrid-vtc/LITERATURE.md) | 提供论文原页、两个 Fourier 稿本页码、分底座训练记录、更新后的 5 个 Fourier checkpoint 版本及多条边界候选。 | 直接沿版本与页码回读。旧综述的论文池、阶段计数和选题判断各有自己的分母。 |

### 论文种子与分流

| 送核对象（均为既有记录线索） | 初步去向与待判项目 |
|---|---|
| Fourier Compressor / Fourier-VLM，2508.06038；Braco / Beyond Selection，2609.35232 | 变换主干。Fourier v1/v3 与 ECCV 章按同一身份比对，v3 的 15 页与本地 17 页稿分别引页。Braco 核 NeurIPS 名录及正文两支路。 |
| WaveZip，2607.23265；FreshMem | 视频变换主干候选。前者查 DWT 调制、逆变换、插值各自在缩短序列中的作用及录用状态；后者查时间系数与事件记忆。 |
| CLSE，2606.24165；FlashCache，2511.16786；SpecFlow | 近邻。分别是原 patch 的 FFT 变化分、原视觉 KV 的低通重建误差、图上扩散的选点信号。查实际入口 K、缓存位置、附加摘要槽。 |
| ST-Pruner，2610.38303；SVD-Prune，2604.11530 / 2611.02284；PromPrune，2603.14892 | 候查近邻。ST-Pruner 原记录标为 WACV 2027 录用；SVD 两编号登记扩展关系并逐稿引表；PromPrune 三月首投，核六会身份再决定主表资格。 |
| SWIFT（ECCV 章）；AttentionPack；TACT-KV，2611.07593 | 边界复核。SWIFT 的既有证据止于初筛，并与 SwiftVLM 分开。缓存压缩若只改变字节数，单列预算单位。TACT-KV 同时涉及变换编码与频率配额，由主干路读原文，近邻路引用同一身份。 |
| Frequency-Aware Token Reduction（NeurIPS 2025） | 既有记录为 ViT 分类。仅在目标论文提供直接借鉴证据时作为上游祖先引用。 |

### 固定源码与资产

| 方法 | 本阶段核对范围 | 复现时需要保留的条件 |
|---|---|---|
| Fourier Compressor | 本地固定快照 `3e30ffa8dd24fde54f1326cacf217529344f6a16`，`core-path-verified` 限 [compress.py · compress / compress_square](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/compress.py) 及[单图入口](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/examples/infer_llava.py)。 | demo 默认 vanilla LLaVA-1.5-7B，`reserve=12` 是边长，方格输出 144 槽。旧记录已分别列出 LLaVA 36/64/144/256 和 Qwen2.5-VL-3B 轴保留比约 2/3 的分片清单。发布档数与各档从何初始化须分别取证。LLaVA、Qwen 的插点、训练模块和类级 patch 各自核查。 |
| Braco | 本地固定快照 `05ef563f7720ca29bd5f58e081e141489d955bea`，`core-path-verified` 限 [src/braco/compressor.py · _spatial_residuals](https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/src/braco/compressor.py#L301-L315) 与[默认配置](https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/configs/braco.yaml#L41-L44)。 | L314 的加权对象是传入的 tokens；回读附录时要区分定义的投影误差与池化的张量。总槽 25 对应 C=4、S=9、low_idct=false。旧记录称首次训练开放的 mm_projector 含压缩器及 MLP，后续开放 LLM；公开预算权重待查。 |

### 双路检索协议

接下来以 2026-11-30 为检索截点。六会为 CVPR、ICCV、ECCV、ICLR、ICML、NeurIPS，按 2024–2026 实际举办年份逐届登记入口与命中，另查近期预印本。预警默认按首个公开版本落在 2026-05-30 至 2026-11-30；旧工作在窗口内有实质扩展时列关系与日期，再决定是否增列预警。每条保留首次公开日、检索渠道、录用证据、原文版本和访问日。

| 负责人 | 词组与证据入口 | 交叉项如何归档 |
|---|---|---|
| W1-Core-Transform | 主体词 visual token / vision token / multimodal / VLM / MLLM × DCT / Fourier / FFT / DFT / wavelet / DWT / Haar / frequency domain / transform coding / orthogonal basis / token parameterization / spectral compression；另加 video、document、memory。查会议目录、作者稿、Related Work 与 cited-by，记引用来源、查询日及不可得项。 | 变换系数或其重建参与形成供宿主消费的压缩表示。混合方法按同一身份登记各支路。涉及 KV 的候选另记单位。 |
| W1-Neighbor-Spectral | 同组主体词 × spectrum / singular value / SVD / leverage / spectral entropy / frequency band / high-pass / heat flow / reconstruction error × pruning / merging / allocation / KV cache；对别名、无 Fourier 标题、长视频与动态分辨率补检。 | 频谱用于打分或配额，保留原 patch、合并槽或原 KV。交叉候选用 arXiv ID、DOI、题名作者核并，交由实际输出的主责路线精拆。 |

## 审核问题台账

### A1 · 全景与血统

独立补检使用三组入口：ICCV 2025 的 rank/PCA/nuclear norm/effective rank；ECCV 与 NeurIPS 2026 的 spectral/memory/token/transform；公开预印本的 subspace/low rank/adaptive budget。回读 3/3 个主干工作、TACT-KV 与 10/10 个可取全文的近邻。SWIFT 的录用身份已核，全文、主表与模块出处尚不可审。其余原文页码及版本见 [01](01-FOURIER-LANDSCAPE.md)。

| 原判断 | 核查定位 | 修正与影响 | 状态 |
|---|---|---|---|
| 第一版未纳入 METEOR | ICCV 2025 正式 p.4 §3.2、Fig.6(b) | 离线期望矩阵秩进入编码器/层配额；纳入近邻精拆、血统与主表统计。SparseVLM v4 p.4 Eq.7 用在线秩定预算，另作独立身份。 | verified |
| 将 FreshMem 混入单图物理槽数；TACT-KV 写作 34 页 | FreshMem v2 Fig.2 和历史记忆配额；TACT-KV v1 PDF p.35 App.J | 单图物理入口 2、历史表示 1；字节变换表独立，修正 PDF 总页数。 | verified |
| Braco 的拼接后归一化在正文与默认代码间混写 | 论文 Eq.37；固定代码 post_concat_norm=False、残差专用 LayerNorm | 分列公式、默认值与分支操作。直接池化原网格 X 的事实仍由固定代码支持。 | verified |
| AgilePruner 与 PruneSID 的方法卡漏写附录底座 | Agile 会议版 pp.16、19–20 Tables 14–16；PruneSID v2 p.8 Tables 3–4、Tables 11–12 | 前者补 Qwen2.5-VL、较大 LLaVA；后者补 Mini-Gemini 与 Video-LLaVA。 | verified |
| E-AdaPrune 按 v1 首发日列窗外 | v2 p.5 Fig.5(a)、p.10 实现细节，2026-07-30 新增 Qwen2.5-VL-3B | 按窗口内有实质扩展的规则纳入预警，一个家族计一次；旧版计时独立。 | verified |

A1 清单第 1–3 项已独立复核通过。固定分母为 3 个变换主干、11 个谱近邻（10 个精拆和 1 个初筛）、2 个缓存表示边界。预警 7 个工作族含 2 个边界。

| 血统表初稿 | 核查定位 | 修正与影响 | 状态 |
|---|---|---|---|
| 89 个非 Fourier 邻居、124 次命中 | MedSTP Ref.44 将 Sobel–Feldman 列作报告；SVD-Prune 扩展 p.2 只提定理名 | 两项留在技术史，从严格论文榜移除。METEOR 的 BRAVE 依 §3.3 改为明确对照，Cambrian-1 的依据在 §4.2/Table 3。现 87 篇、121 次。 | verified |
| Braco Eq.37 与空间加权和并写 | v2 Eq.13/36/37，GitHub 原文件 blob e2feed32ec16e0e39485e814759b4840e4a08f4b 物理行 301–315 | Eq.13 池化原 X，Eq.36 定义权重，Eq.37 拼接归一并投影；L314 einsum。QViD 排程出处另补 p.16 App.F，两个窗外方法独立成卡。 | verified |

A1 四项均已通过。独立重建并逐一复核 87 篇的次数、引用等级及覆盖身份，差异为 0。121 次命中分为采用或明示动机 42、明确对照 25、背景 50、未引机制相似 4。

### A2 · 任务与基线

| 核查前口径 | 一手反证 | 修正及对结论的影响 | 状态 |
|---|---|---|---|
| Fourier Table 3 中同名义 144 槽可全部视作固定入口对照 | PruMerge ICCV p.6 T1、p.8 T6；ATP-LLaVA CVPR §§4.1–4.2/T1；MQT NeurIPS pp.4–5/T1 | Qwen/LLaVA 配方与转引来源分列。PruMerge 两个 144 行是 PruMerge+、六任务平均 25%、图像 LoRA；ATP 用 32 层和输入的动态均值，且训练过。固定入口仅 MQT；10+5 个比较格落为同名义配额。 | verified |
| FreshMem 原宿主统称 dense、Braco 与 CLSE 两项关键消融不全 | FreshMem v2 T1–4；Braco v2 p.20 T6；CLSE v1 p.19 T6 | FreshMem 按宿主原策略配对；补 Braco 4/5 槽单分支与 CLSE 双 judge 共 22 格；展开热图补齐列头。 | verified |

A2 通过。逐任务账本复对 813/2,085 行。逐格比较随机抽 614/1,674，加入全部 245 个对手胜项、453 个至少 10% 的目标胜项和核心主表，去重共核 1,138 行。1,534 个 dense 比、控制比、差值及 1,674 个胜负方向已复算。Fourier v3 Table 4 Qwen2.5 的作者 Avg 与等权展示列无法闭合（open-disagreement），单项分数保留。[03 与可复算账本](03-TASKS-AND-BASELINES.md)


### A3 · 开源资产、评分与资源

| 核查前口径 | 固定来源与复核方法 | 手册内的修正及影响 | 状态 |
|---|---|---|---|
| 旧台账列 Fourier 5 个 checkpoint | 官方 HF 模型 revision、siblings、权重索引及仓库 README | 补 13B-144、Qwen2-VL-2B-0.67，总计 7。Braco 的公开训练路径与缺预算权重单列。 | verified |
| 通用 question_id 作为 RefCOCO 的逐行键 | lmms 0584277，refcoco/utils_rec.py 的表达展开及框解析 | 原图分组，按区域与表达共同配对；解析失败的零框与非法数值框另记。 | verified |
| OCRBench 只需记录得分单位 | 同提交 ocrbench/utils.py 模块计数器与聚合返回值 | 逐臂开评分进程；全量保留 /1000，小样本另算命中数/N。 | verified |
| 两个 POPE 入口可共享 yes/no 指标解释 | 同提交 pope/utils.py；LLaVA c121f04 的 eval_pope.py | 明列未识别字符串对准确率及 FN 的不同影响，保留原预测和无效数。 | verified |
| 默认以通用 lmms 加载同版原生 LLaVA 跑 dense | 两个项目固定 pyproject 明确要求不相容的 accelerate/transformers | 首日命令改为 LLaVA 自带 run_llava；单独环境统一评分。 | verified |
| DivPrune 前置裁减仅验长度、TokenPacker 以模型路径直接加载 | DivPrune 799e2d9 llava_arch.py 写死视觉起点 35 并从 batch[0] 选；TokenPacker 13B-144 原配置为作者机视觉塔绝对路径 | 增加视觉段/互异索引/文本保真验证，13B 改本地固定视觉塔并记录差异。 | verified |
| Qwen2.5 视频只需核对粗网格 | Fourier processor 缺 second_per_grid_ts，原生 4.51.3 的处理器及 M-RoPE 使用每格时间间隔 | 单图首跑；视频需核 FPS、保留时间元数据，并对照完整时间位置。 | verified |
| 显存估计另加整座视觉塔，AgilePruner 高分 tile 直接列 M | Fourier 144 的 HF index 含塔；AgilePruner 固定 llava_arch.py 的 squeeze(0) 与 torch.mm 接口 | 区分整模、短时副本与 KV；NeXT 多 tile 分支记待适配。 | verified |
| PruMerge 只记录名义平均配额 | 8989c43 clip_encoder.py 的 IQR、规则补点与 append summary 两个返回路径 | 加一摘要、去重、零比例或零步长，分别记录每图实出 K。 | verified |

A3 通过。独立取回全部 12 项优先基线及已标实作的近邻源码，逐项复核 7 个 Fourier、3 个 PruMerge、1 个 MQT、7 个 TokenPacker 适配快照的完整 revision 与真分片。六个数据集的版本、划分与三个命令入口均已静态回查。单图模板最终对齐为 llava_v1，原生 POPE 正式路径使用 vicuna_v1。以上通过项均为静态证据，执行状态 not-run。


### A4 · 跨分册终审

| 核查前表述 | 回查位置 | 修正 | 状态 |
|---|---|---|---|
| 单图比较写成同解码长度；两组论文多个图表共用首页页锚 | 04 的生成协议；Braco v2 Fig.5 p.9 / T6 p.20；Fourier v3 T3 p.10 / T4 p.11 | 总览改为统一生成上限并记录各臂实际输出长度；四处页锚独立。 | verified |

独立重建血统榜 87 行（引用等级 42/25/50/4），复算 2,085 个任务记录中的 1,534 个 dense 比、371 个控制比及 1,967 个差值，以及 1,674 个比较格与图中 64 个单元。12 个优先基线核心文件和 7 个 Fourier 固定 Hub revision 已复核，分片数依次为四个 7B 各 3、13B 为 6、Qwen2 为 1、Qwen2.5 为 2。A1–A3 的 18 条修订记录均已回查；Fourier Qwen2.5-VL 的原表聚合公式继续保留 open-disagreement。

A4 独立终审通过（verified）。本任务至此完成，Tier 3 实验尚未开始。
