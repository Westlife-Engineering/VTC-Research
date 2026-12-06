# 课题总览与关系索引

本文件是 `topics/` 的**唯一仓库级导航入口**（已合并原状态表与关系图），用于快速回看全部课题的起点、当前处置、执行进度、作用层、恢复条件与材料承接。

- **权威源口径**：各课题的最新判断以**课题目录内的权威状态文件**为准——标准工作流看 `LOG.md` 顶部决策块，多版本或独立任务书看最新版 `STATUS[-V2].md`（配读同版 `SYNTHESIS.md` 或 `READABLE-GUIDE[-V2].md`）。本页只作跨课题同步索引；若与课题内最新带日期决定冲突，以课题内权威记录为准并回修本页。
- **证据口径**：下表中的“当前处置”与原因属于项目判断（`workspace-inference`）；实验进度与资产就绪度按 [AGENTS.md](../AGENTS.md) §4 正交单列，不以评审建议替代实际运行。

## 处置状态口径

| 处置状态 | 判定标准（何时使用） |
| --- | --- |
| **进行中** | 已获授权且正在推进当前阶段（调研、静态准备或 Tier 3 实跑）；不得把“建议做实验但未授权”写成进行中。 |
| **待拍板** | 当前阶段已交付并停在检查点，存在明确可执行提案，等待研究者/导师决策或 Tier 3 授权。 |
| **暂缓** | 已明确决定当前不推进下一步，但保留具体、可检验的恢复或小规模验证条件（须写明暂缓哪一层）。 |
| **已完成** | 立项约定的调研或研究边界已终审完结，产出作为可复用底座或定论保留，不再按本课题继续推进。 |
| **已终止** | 经硬证据（代数/系统等价击穿、L1/L2 撞车、物理上限不足或实测触发止损）淘汰；必须限定作用层，不株连上位问题。 |
| **已归档** | 因赛道拥挤、切口过窄或与当前投稿/研究目标不匹配而主动收口封存；仅在目标变化时考虑重启。 |

## 课题状态总表（按立项时间）

| 立项 / 更新 | 课题（权威入口） | 当前处置 | 执行进度（§4） | 最初问题、最新判断与后续条件 |
| --- | --- | --- | --- | --- |
| 2026-11-29 / 2026-11-29 | [特征级粗压缩与按需局部展开](archive/coarse-to-fine-feature-expansion/history/decisions.md) | **已归档**（整题收口） | `not-run` · 资源 `unchecked` | **起点**：源自[总版图方向 1](../knowledge/landscapes/2026-vtc-landscape.md)，检验免 ViT 重编码的特征级粗压缩+按需展开在何种负载与端到端成本下占优。**判断**：2026-10/11 arXiv 密集撞车，两条方法候选（Idea 1/3）均判 L2 淘汰，仅余两条 L3 纯归因诊断（Idea 4 `V=3.65`、Idea 2 `V=3.00`）；与首篇 CV 方法文目标偏离，用户于 11-29 主动止损归档。**后续/复用**：保留 28 篇设计矩阵、查新增量与 3 项源码核查作反例参考；仅当转向纯分析/ML 会时从 Idea 4 重启。[候选裁决](archive/coarse-to-fine-feature-expansion/IDEAS.md) |
| 2026-11-29 / 2026-11-30 | [频域–空间混合压缩](archive/freq-spatial-hybrid-vtc/history/decisions.md) | **已归档**（原独立方案搁置） | `not-run` · 资源 `unchecked` | **起点**：原拟评估[总版图方向 5](../knowledge/landscapes/2026-vtc-landscape.md)（无干扰回填+RoPE），快检防扎堆后升维至频域–空间混合并与 Fourier/Braco 合流。**判断**：段 E 查新后 I2/I4 淘汰，I1 收窄为“粗格构造×选点规则”2×2 交互（L3，`V=3.50`），I3 仅作附属模块；用户于 11-30 认为 I1 作为独立课题太窄，决定原方案搁置、留作消融，转向拓宽 Fourier 主干调研。**后续/复用**：已核的正交幅值 $\sqrt{L/K}$、Braco 源码真实现、5 组 Fourier 权重与 Qwen 接口持续供下游复用。[段 E 裁决](archive/freq-spatial-hybrid-vtc/IDEAS.md) · [文献台账](archive/freq-spatial-hybrid-vtc/literature/LITERATURE.md) |
| 2026-11-30 / 2026-12-06 | [Fourier 压缩主干全景](projects/fourier-backbone-landscape/history/decisions.md) | **待拍板**（四基线评测、测速、两项单因素诊断、补充实验、追加对照单元及锚点对照单元已交付；诊断本轮 2026-12-06 23:06 收尾并按授权提交，未 push；等待的是暂缓的各项工作何时恢复、论文提示校准是否做） | 四基线 `small-scale-eval-done`（五库六臂全量与六臂正式测速全部验收）；RefCOCO 位置映射与 ScienceQA 裁剪诊断、补充单元与追加对照单元 `small-scale-eval-done`（27 个验收记录 0 个问题）；LLaVA 原计划及 RefCOCO `bounded-repro-verified` · 资源 `ready`（gpu39）；Qwen Stage 1/2A 与单页测速完成（4090） | 四基线五库六臂与六臂测速通过严格验收，新旧锚点 41,888 条回答零差异；VisionZip 与 CDPruner 在 RefCOCO 上 ACC@0.5 约 4.8%（Vanilla 56.2%；lmms-lab val 25,080 条按原打包方式直接评分）；按标准 UNC val 10,834 条筛选、并把预测框从补边坐标还原到原图后评分，原版是 VisionZip 3.89%、CDPruner 4.38%（Vanilla 74.64%），诊断报告的主表用这个口径并列出原版成绩，诊断变体单列；单因素诊断显示只改位置编号即升到 54.35% 与 39.48%（128 张图子集）；补充与追加对照实验（两个臂 × 八种位置方案）显示：增益的大半需要每个视觉 token 的位置由它自己的原索引决定，不要求 token 回到自己位置的布局（尾部、打乱、散布、等距）只拿回 16%–47%，原位置与 RPME（本机按论文公式重建）没有可分辨的差别；VisionZip 的锚点对照（上下文 token 只保留各自锚点的原特征）为 38.85%，对原位置的 38.01% 差 +0.84 个百分点（区间 −1.06 到 +2.80），去掉上下文 token 的聚合项后定位正确率没有可分辨的变化（对 15–16 个百分点差距的贡献至多约 2.8 个百分点的上界）；位置对应时 CDPruner 比 VisionZip 高 15–16 个百分点，位置不对应时 3–8 个百分点；同一子集上 Vanilla 为 75.18%；ScienceQA 中心裁剪使 Vanilla 降 1.54 个百分点，eager 注意力、官方题面与解析器都不改变结果，对历史 66.8 的差距仍是 +1.12 个百分点。[四基线运行记录](projects/fourier-backbone-landscape/experiments/E003-llava-baseline-comparison/RUN-REPORT-GPU39.md) · [诊断报告](projects/fourier-backbone-landscape/experiments/E003-llava-baseline-comparison/DIAGNOSTICS-REPORT-GPU39.md) · 已核实的子集结论已写入 SYNTHESIS 与 FINDING（IDEAS 暂不改）。待定：是否做论文提示校准、暂缓的各项工作何时恢复；研究者 2026-12-06 晚决定本轮不再补跑并授权提交（已提交，未 push），暂缓：VisionZip 选点策略比较（A2）、RefCOCO 诊断扩到完整 UNC val 与 testA/testB、CDPruner 剩余差距、ScienceQA 旧环境复跑。此前四基线与两个锚点通过五库双卡短跑与同页计时（[交接说明](projects/fourier-backbone-landscape/experiments/E003-llava-baseline-comparison/README.md)）。LLaVA 四库评测、诊断与五臂正式测速 85/85 单元验收。Vanilla ScienceQA-IMG +2.66 pp 单列未对齐。RefCOCO validation 六臂各 25,080 条验收。Qwen2.5-VL-3B：OCRBench 783 → 719，DocVQA val 92.701 → 85.126（6,349 题配对）；单页最高档纯 LLM prefill 2.36×、16-token 端到端 1.02×。[LLaVA 实测](projects/fourier-backbone-landscape/experiments/E002-llava-fourier-budget-sweep/RUN-REPORT-GPU39.md) · [Qwen 单页测速](projects/fourier-backbone-landscape/experiments/E001-qwen-fourier-reproduction/s2a-profile/SINGLE-PAGE-LATENCY.md) · [Stage 2A](projects/fourier-backbone-landscape/experiments/E001-qwen-fourier-reproduction/STAGE-2A-REPORT.md) · [Stage 1](projects/fourier-backbone-landscape/experiments/E001-qwen-fourier-reproduction/RUN-REPORT.md) · [研究总览](projects/fourier-backbone-landscape/reports/research-synthesis.md) |
| 2026-12-01 / 2026-12-01 | [路线 1 · 可变预算与原生分辨率](candidates/fourier-any-budget-native-res/history/versions/STATUS-V2.md) | **暂缓**（V2 主训练） | `not-run` · 资源 `requirements-listed`（runner 待实现） | **起点**：攻克单图 Fourier 逐预算重训、原生 Qwen 接口失配与读字退化。**演变**：V1 冻结形变+iDCT/QR（`V=3.15`）已入 V2 黑名单；V2 放宽训练并改做多页实 Fourier 系数流直读+零重算尾部追加 KV+模板双界路由，A4 终审为 Conditional L3（`V=3.15, P=3, T=3`），因空间紧界在小支撑反例占优且 S-wide 估 886–1,562 A100 GPU·h，复议维持暂缓主训练。**后续/复用**：保留有停止条件的 2×80GB 7B 否证性 Pilot（≤46 GPU·h），须先在自然多页题击败局部精读与空间/Walsh 对照再议扩规模；文献与 Qwen 接口可复用。[V2 导读](candidates/fourier-any-budget-native-res/literature/READABLE-GUIDE-V2.md) · [V2 协议](candidates/fourier-any-budget-native-res/designs/03-V2-SCALE-EXPERIMENTS-V2.md) |
| 2026-12-01 / 2026-12-01 | [路线 2 · 频域记忆与混合线性骨干](archive/fourier-hybrid-linear-backbone/history/versions/STATUS-V2.md) | **已终止**（限当前 V2 方法） | `not-run` · 资源 `requirements-listed` | **起点**：结合频域主干与[总版图方向 3](../knowledge/landscapes/2026-vtc-landscape.md)（Qwen3.5 等 GDN+Full 混合架构），研究线性层抗冲刷与 Full 层 KV 分工。**演变**：V1 2B 冻结短图回写（暂缓）已由 V2 排除；V2 升至 9B–35B、16K–128K 长上下文并提 GDN 四带写入+读回选位+Full 残差，但 Phase 3 检出 *DeltaS* 同宿主占坑（宽命题红灯），且代数与算账证明写后读回等于本页四带+旧态投影、128 页显式表仅 0.141 MiB、Full 存残差不省字节，判 L2 / Scope Fail 终止当前方法（跳过 W4，描述分 `V=2.60`）。**后续/复用**：**未否定长视觉上下文缓存压缩上位问题**；三宿主五档账本、0.141 MiB 显式表底线与公平干预对照可直接复用。[V2 导读](archive/fourier-hybrid-linear-backbone/literature/READABLE-GUIDE-V2.md) · [V2 裁决](archive/fourier-hybrid-linear-backbone/literature/02-SCALE-METHODS-AND-VERDICT-V2.md) |
| 2026-12-01 / 2026-12-01 | [路线 3 · 通道与空间非对称压缩](candidates/fourier-channel-space-asymmetric/history/versions/STATUS-V2.md) | **待拍板**（V2 建议 Tier-P，未授权） | `not-run` · 资源 `requirements-listed`（双支 runner 待实现） | **起点**：打破全通道等带宽假设，探索通道–空间非对称频域压缩原语。**演变**：V1 冻结末层 3×3 PCA 打包（`V=3.30`）已封存；V2 接入[总版图方向 6](../knowledge/landscapes/2026-vtc-landscape.md) ViT 早压阿姆达尔墙，在 Qwen3-VL ViT 第 8 层后分叉（4×4 宽支 + 128 维 7-AC 窄支）并按需 1 父拆 4 独立子地址，A4 终审为 L3（`V=3.40, P=4, T=2`），建议推进 4×80GB Tier-P（116 GPU·h），Tier-S（1,088–1,160 GPU·h）有条件挂起。**卡点/后续**：尚待研究者/导师拍板并获 Tier 3 授权；2M 像素估算 TTFT 157.9 ms 略慢于等槽缩图 149.0 ms，且可学习空间打包数学上包含 DCT，须在等实测 TTFT 与同训空间对照下过 ≥+2 点门槛。[V2 导读](candidates/fourier-channel-space-asymmetric/literature/READABLE-GUIDE-V2.md) · [V2 协议](candidates/fourier-channel-space-asymmetric/designs/03-SCALE-EXPERIMENTS-V2.md) |
| 2026-12-01 / 2026-12-01 | [路线 4 · 统一理解与生成](candidates/fourier-unified-gen-understanding/history/versions/STATUS-V2.md) | **暂缓**（V2 多卡主实验） | `not-run` · 资产 `requirements-listed`，训练链 `blocked` | **起点**：将频域正交主干推广至统一理解–生成 MLLM（4A）与高分 DiT 加速（4B）。**演变**：V1 被 *SPEED/AViTS* 与 128 项 2×2 Haar=4 空间均值恒等击穿（`P=2`）而永久终止；V2 课题内转向长视频 DiT（S3，Wan2.2-5B 共动外观生成），但双精度复验（误差 ≤2.0×10⁻¹⁵）证实时域空间滤波与时间 DCT 逐项等价，仅余“按相对局部头的边际纠错收益分配全局槽”，且 W4 查出 5B 训练链未实现、四臂仅优化步即 89–267 GPU·h，W3 复议将 T 降至 2 并判暂缓（L3，`V=3.30, P=3, T=2`）。**后续/复用**：保留 1×80GB 物理保真探针（2–6 GPU·h）及受限先导恢复门槛；“边际纠错路由”原则与长视频资产可独立复用。[V2 导读](candidates/fourier-unified-gen-understanding/literature/READABLE-GUIDE-V2.md) · [V2 协议](candidates/fourier-unified-gen-understanding/designs/03-SCALE-EXPERIMENTS-V2.md) |
| 2026-12-01 / 2026-12-02 | [后 Fourier 路 1 · 地址 vs 内容解耦早压](candidates/address-content-decoupled-vtc/history/versions/STATUS.md) | **待拍板**（研究裁决推进 Tier-P，执行待授权） | `not-run` · 资源 `requirements-listed`（原型 runner 待实现） | VisionWeave 已覆盖同块一行或四行，Foveated 已做等语言预算换区。保留“先选哪些块花高清编码、再选哪些已取源块多花三个语言位置”的完整方法，L3，V=3.30（P=3, T=3），主文有条件通过。估算 2M 候选 119.31 ms，直接缩图 112.43–123.74 ms；优劣待实测。先以最多 28 GPU·h（P0–P2 仅 12 GPU·h）检验自然双向反转与可部署路由，达标后再议 Scaling。[决策导读](candidates/address-content-decoupled-vtc/literature/READABLE-GUIDE.md) · [先导与成本](candidates/address-content-decoupled-vtc/designs/03-EXPERIMENTS-AND-SCALING.md) |
| 2026-12-01 / 2026-12-02 | [后 Fourier 路 2 · 边际纠错双速长视频](candidates/marginal-error-routed-video-dit/history/versions/STATUS.md) | **暂缓**（5B 主轮与 4–8 卡扩展） | `not-run` · 资源 `requirements-listed`（候选训练器待实现） | Tier 1–2 形成一个 L3 方法（V=3.15, P=3, T=3）：对固定局部头学习等槽换位的成片纠错收益。MPEG-Diffusion 和 RelayVSR 已覆盖选区/锚点补全。官方 1.3B 的 50 步预演超过 5s/10s 两倍示例的仅采样余量 15/69 s，Wan 短序列训练路径待实现。保留 1×80GB、2.06–12 GPU·h 的单卡探针；真实草稿计时、真实锚净收益和逐层 K 验证通过后才恢复主轮。[导读](candidates/marginal-error-routed-video-dit/literature/READABLE-GUIDE.md) · [实验协议](candidates/marginal-error-routed-video-dit/designs/03-EXPERIMENTS-AND-SCALING.md) |
| 2026-12-01 / 2026-12-02 | [后 Fourier 路 3 · 分层持久化视觉 KV](archive/prefix-compatible-tiered-visual-kv/history/versions/STATUS.md) | **已终止**（本版双坐标尾部精读） | `not-run` · 资源 `requirements-listed` | 长文档 KV 成本成立。InSight-doc、Q-Zoom、Hogwild 已覆盖核心近邻。仅在新 ROI 读父页时换坐标达到 L3 下沿，方法主文体量未过（V=2.75/5）。相同缩图与裁块下欠缺减少实际读取的依据，按结局 B 跳过多卡设计。自然错绑复读无法由简单对照修正时可复议。[导读](archive/prefix-compatible-tiered-visual-kv/literature/READABLE-GUIDE.md) · [完整裁决](archive/prefix-compatible-tiered-visual-kv/literature/02-METHODS-AND-VERDICT.md) |
| 2026-12-01 / 2026-12-02 | [后 Fourier 路 4 · 物理块稀疏反向塑形](archive/hardware-sparse-forcing-vtc/history/versions/STATUS.md) | **已终止**（本版固定后继块交换训练） | `not-run` · 资源 `requirements-listed` | 独立红队判 L2、Scope Fail（V=2.75/5）。高预算读原件、低预算读静态副本即可通过三项交换测试，无法识别预算驱动的写入。按结局 B 跳过 Pilot/Scaling，保留字段交换诊断。出现能区分预写副本与普通合并的新写入规则时重评。[导读](archive/hardware-sparse-forcing-vtc/literature/READABLE-GUIDE.md) · [裁决](archive/hardware-sparse-forcing-vtc/literature/02-METHODS-AND-VERDICT.md) |
| 2026-12-02 / 2026-12-02 | [并行方向 1 · 弹性频空配比与异构接口](surveys/elastic-freq-spatial-interface/history/versions/STATUS.md) | **已完成**（Tier 1–2 + MLLM 10 篇已验收） | `not-run` · 资源 `requirements-listed` | **起点**：12-02 导师汇报衍生三路并行宽调研之一，聚焦性能优先中度压缩（20%–60%）与工业检测/仪表盘。**产出**：52 篇主卡 + 17 补读 + 16 工业项（115 KB），画出同一权重 `32+32` vs `16+48` 的物理行、M-RoPE 与分隔符占槽蓝图，核验 11 项源码核心路径与五臂路由协议；另于 MLLM 正式入库 `S084–S093`（10 篇）。**后续**：先单卡并排测 1A 系数直读与 1B 粗格两档及静态/Oracle 余量。[中文导读](surveys/elastic-freq-spatial-interface/literature/READABLE-GUIDE.md) · [机会与探针](surveys/elastic-freq-spatial-interface/designs/04-RESEARCH-OPPORTUNITIES.md) |
| 2026-12-02 / 2026-12-02 | [并行方向 2 · 分块局部频空混合压缩](surveys/block-local-freq-spatial-vtc/history/versions/STATUS.md) | **已完成**（宽调研及核心消融深读通过终审） | `not-run` · 资源 `requirements-listed` | 59 篇广度矩阵，25 个编号共 28 篇逐篇核读消融和附录。锁定同选区、同槽数和等训练的空间对照，工业质量与 TTFT 待实测。首轮 MLLM 本路入库 12 篇、复用 2 篇、S068 缺原件；本轮补读只列 7 页增强建议。[消融深读与横表](surveys/block-local-freq-spatial-vtc/literature/01B-DEEP-ABLATION-DOSSIER.md) · [中文导读](surveys/block-local-freq-spatial-vtc/literature/READABLE-GUIDE.md) · [四项实验设计](surveys/block-local-freq-spatial-vtc/designs/04-RESEARCH-OPPORTUNITIES.md) |
| 2026-12-02 / 2026-12-02 | [并行方向 3 · DCT+残差 vs 特征金字塔](surveys/freq-vs-feature-pyramid-vtc/history/versions/STATUS.md) | **已完成**（70 篇宽调研，33 篇消融深读；首轮 MLLM 入库 15 篇） | `not-run` · 资源 `requirements-listed` | **起点**：正面回应“DCT 全局+空域残差 vs 特征金字塔”的本质差异，拉通经典 CV 金字塔、现代 MLLM 多尺度/跨层融合与工业微缺陷实证。**产出**：70 篇定位矩阵 + 常量残差辨析与 $\ker A=\ker B$ 等价判据 + Qwen3-VL DeepStack 同网格跨层源码核查；另于 MLLM 入库 `S069–S083`（15 篇）。[逐篇消融与附录](surveys/freq-vs-feature-pyramid-vtc/literature/01B-DEEP-ABLATION-DOSSIER.md)覆盖 26 个编号、33 篇论文，独立终审回原页 27 篇。单卡方案优先区分同格早层、原像素采样与频带选择。[中文导读](surveys/freq-vs-feature-pyramid-vtc/literature/READABLE-GUIDE.md) · [机会与探针](surveys/freq-vs-feature-pyramid-vtc/designs/04-RESEARCH-OPPORTUNITIES.md) |
| 2026-12-02 / 2026-12-02 | [并行方向 4 · 超越 Haar 的小波与几何变换压缩](surveys/wavelet-geometric-vtc/history/versions/STATUS.md) | **已完成**（Phase 0–5；30 张精读卡、静态方案与导读已交付；12 项经典来源正式入库） | `not-run` · 资源 `requirements-listed` | **起点**：12-02 导师讨论衍生第 4 条并行路线，系统挖掘超越 Haar 的 6 大高阶小波家族（双正交 CDF、DTCWT、Contourlet/Curvelet/Shearlet、可学习 Lifting、Scattering）在中度压缩与工业裂纹/指针读数中的潜力；放宽检索至四级权威源（专业期刊/会议、OpenReview 被拒稿反思、权威技术博客/小波库文档、专业技术论坛）并一步内置 25–35 篇核心消融深拆与 MLLM 经典候选单。研究终审与知识库学术、结构验收已完成，新增 20 对主题整合关系。[任务书](surveys/wavelet-geometric-vtc/history/plans/GPT-TASK-PLAN.md) |

## 课题关系与材料承接

图中仅绘制经任务书或决策记录证实的课题间关系：**实线 `-->`** 为立项分支，**虚线 `-.->`** 为转向拓宽或只读复用既有文献/接口资产；**无连线**表示独立课题（不把单纯时间先后或换题画成学术继承）。无 Mermaid 渲染时，直接读下方核验表即可掌握全部来源与承接。

```mermaid
flowchart TD
    coarse["特征级粗压缩与按需局部展开（独立）"]
    hybrid["频域–空间混合压缩"]
    landscape["Fourier 压缩主干全景"]
    r1["路线 1 · 可变预算与原生分辨率"]
    r2["路线 2 · 频域记忆与混合线性骨干"]
    r3["路线 3 · 通道与空间非对称压缩"]
    r4["路线 4 · 统一理解与生成"]
    pf1["后 Fourier 路 1 · 地址 vs 内容解耦早压"]
    pf2["后 Fourier 路 2 · 边际纠错双速长视频"]
    pf3["后 Fourier 路 3 · 分层持久化视觉 KV"]
    pf4["后 Fourier 路 4 · 物理块稀疏反向塑形"]
    d1["并行方向 1 · 弹性频空配比与异构接口"]
    d2["并行方向 2 · 分块局部频空混合压缩"]
    d3["并行方向 3 · DCT+残差 vs 特征金字塔"]
    d4["并行方向 4 · 超越 Haar 的小波与几何变换压缩"]

    hybrid -.->|转向拓宽 + 复用文献| landscape
    hybrid -.->|复用幅值与接口核查| r1
    hybrid -.->|复用通道约束与接口核查| r3
    landscape --> r1
    landscape --> r2
    landscape --> r3
    landscape --> r4
    r3 -.->|松绑 DCT + 复用高分 TTFT 与近邻| pf1
    r4 -.->|去频域升维边际纠错路由| pf2
    r2 -.->|复用 KV 账本与 0.141 MiB 底线| pf3
    r1 -.->|复用尾追协议与多页近邻| pf3
    r1 -.->|复用 SCOPD 等后训练近邻线索| pf4
    landscape -.->|汇报衍生宽调研 + 复用底座| d1
    hybrid -.->|复用 I3 与动态配比线索| d1
    landscape -.->|汇报衍生宽调研 + 复用频域全景| d2
    r3 -.->|复用块粒度与退化教训| d2
    landscape -.->|汇报衍生宽调研 + 复用 DCT/Braco 底座| d3
    d2 -.->|复用基础 DWT 与工业数据台账| d4
    d3 -.->|复用金字塔与小波子带桥接线索| d4
```

| 关系类型 | 来源 → 去向 | 实际承接内容（与非继承边界） | 证明依据 |
| --- | --- | --- | --- |
| **独立课题（源自总版图）** | 总版图方向 1 → 粗到细 | 独立探索方向 1；归档后团队才另起新题评估方向 5，与频域–空间课题**仅有选题时间先后、无学术继承**，故图中不连边。 | [总版图方向 1](../knowledge/landscapes/2026-vtc-landscape.md) · [归档决定](archive/coarse-to-fine-feature-expansion/history/decisions.md) |
| **总版图升维** | 总版图方向 5 → 频域–空间 | 原拟查方向 5（无干扰回填+RoPE），前置快检发现纯空间回填拥挤后沿 `framework.md` 升维并与 MLLM 的 Fourier/Braco 线索合流。 | [段 A 契约](archive/freq-spatial-hybrid-vtc/history/decisions.md) |
| **立项分支** | Fourier 全景 → 路线 1 | 承接单图 Fourier 7 组权重、Braco 逐档成本、FMVR/Fre-Res 线索与复现资产，攻克单权重弹性预算与原生分辨率接口。 | [路线 1 V1 任务书](candidates/fourier-any-budget-native-res/history/plans/GPT-TASK-PLAN.md) · [V1 状态](candidates/fourier-any-budget-native-res/history/versions/STATUS-V1.md) |
| **资料复用** | 频域–空间 → 路线 1 | V1 Phase 0 只读复用已核的正交幅值 $\sqrt{L/K}$、Qwen2.5 网格更新、Qwen3 DeepStack 三路注入与 CAR 同索引原则。 | [路线 1 V1 任务书](candidates/fourier-any-budget-native-res/history/plans/GPT-TASK-PLAN.md) · [V1 状态](candidates/fourier-any-budget-native-res/history/versions/STATUS-V1.md) |
| **立项分支 + 总版图合流** | Fourier 全景 + 总版图方向 3 → 路线 2 | 承接频域主干与总版图方向 3（混合线性/全注意力骨干），V2 另回查全景导读中的 FreshMem/TACT-KV 等频域长上下文对手。 | [路线 2 V1 任务书](archive/fourier-hybrid-linear-backbone/history/plans/GPT-TASK-PLAN.md) · [V2 状态](archive/fourier-hybrid-linear-backbone/history/versions/STATUS-V2.md) · [总版图方向 3](../knowledge/landscapes/2026-vtc-landscape.md) |
| **立项分支 + 总版图合流** | Fourier 全景 + 总版图方向 6 → 路线 3 | V1 承接全景导读与 MLLM 通道频率预算假说；V2 另接入总版图方向 6（1M+ 像素 ViT 早压阿姆达尔墙）并回核 *Rescuing Your Pruning* 原表。 | [路线 3 V1 任务书](candidates/fourier-channel-space-asymmetric/history/plans/GPT-TASK-PLAN.md) · [V2 任务书](candidates/fourier-channel-space-asymmetric/history/plans/GPT-TASK-PLAN-V2-SCALE.md) · [V2 状态](candidates/fourier-channel-space-asymmetric/history/versions/STATUS-V2.md) |
| **资料复用** | 频域–空间 → 路线 3 | V1 Phase 0 只读复用 F3 通道打包 $K\times D$ 约束、Qwen2.5 非方网格与 Qwen3 DeepStack 固定接口定位。 | [路线 3 V1 任务书](candidates/fourier-channel-space-asymmetric/history/plans/GPT-TASK-PLAN.md) · [V1 状态](candidates/fourier-channel-space-asymmetric/history/versions/STATUS-V1.md) |
| **立项分支** | Fourier 全景 → 路线 4 | 承接单图理解侧频域性质与跨场景线索，推广至统一理解–生成与生成端；V1 终止后，V2 在同课题内转向长视频 DiT（S3）并回查全景跨向原语。 | [路线 4 V1 任务书](candidates/fourier-unified-gen-understanding/history/plans/GPT-TASK-PLAN.md) · [V2 任务书](candidates/fourier-unified-gen-understanding/history/plans/GPT-TASK-PLAN-V2-SCALE.md) · [V2 状态](candidates/fourier-unified-gen-understanding/history/versions/STATUS-V2.md) |
| **松绑转向 + 资料复用** | 路线 3 + 总版图方向 6 → 后 Fourier 路 1 | 松绑固定 DCT 与常驻窄支，只读复用路 3 V2 高分 TTFT 账本、Qwen 接口及 *RVLM/Glance-ETD/LLaVA-UHD v3* 近邻（并参考方向 1 淘汰反例），升维至“地址 vs 内容解耦”极早期 ViT 稀疏。 | [后 Fourier 路 1 任务书](candidates/address-content-decoupled-vtc/history/plans/GPT-TASK-PLAN.md) · [状态](candidates/address-content-decoupled-vtc/history/versions/STATUS.md) |
| **松绑转向 + 资料复用** | 路线 4 → 后 Fourier 路 2 | 彻底剥离路 4 V2 时间 DCT 与循环平移，只读复用长视频 DiT 近邻（*GRACE/VSA2/LC-VAE*）、Wan2.2 资产与“边际纠错路由”推导，留在原生潜空间做双速生成。 | [后 Fourier 路 2 任务书](candidates/marginal-error-routed-video-dit/history/plans/GPT-TASK-PLAN.md) · [状态](candidates/marginal-error-routed-video-dit/history/versions/STATUS.md) |
| **松绑转向 + 总版图合流** | 路线 2 + 路线 1 + 总版图方向 4 → 后 Fourier 路 3 | 放弃往 GDN 递归态塞频带，只读复用路 2 V2 的 4–8 GiB KV 账本与 0.141 MiB 显式表底线、路 1 V2 的严格尾部追加协议与 *QV-PIC/Doc-V\** 近邻，攻打 16K–128K 分层缓存。 | [后 Fourier 路 3 任务书](archive/prefix-compatible-tiered-visual-kv/history/plans/GPT-TASK-PLAN.md) · [状态](archive/prefix-compatible-tiered-visual-kv/history/versions/STATUS.md) |
| **总版图启动 + 撞车线索复用** | 总版图方向 2 + 路线 1 近邻线索 → 后 Fourier 路 4 | 启动总版图 T1 方向 2，只读复用路 1 V2 已核的 *Sparsity Forcing / SCOPD / EPIC / GRIP-VLM* 检索线索，升级为物理不可逆块稀疏低算力塑形（附高撞车熔断权）。 | [后 Fourier 路 4 任务书](archive/hardware-sparse-forcing-vtc/history/plans/GPT-TASK-PLAN.md) · [状态](archive/hardware-sparse-forcing-vtc/history/versions/STATUS.md) |
| **汇报衍生宽调研 + 资料复用** | Fourier 全景 + 频域–空间 → 并行方向 1 | 基于 12-02 导师汇报转向“中度压缩性能优先 + 工业检测/仪表盘 + 小尺寸 Qwen 落地偏好”，只读复用全景资产与 I3 动态配比线索，放宽时间与底座范围，平等深挖异构直喂（1A）与同构对齐（1B）。 | [并行方向 1 任务书](surveys/elastic-freq-spatial-interface/history/plans/GPT-TASK-PLAN.md) · [状态](surveys/elastic-freq-spatial-interface/history/versions/STATUS.md) |
| **汇报衍生宽调研 + 资料复用** | Fourier 全景 + 路线 3 → 并行方向 2 | 基于 12-02 导师汇报打破整图全局 DCT，只读复用全景与路 3 块粒度/退化教训，拉宽检索至 JPEG/Block-DCT/局部小波/空间分块 MLLM 与工业局部框数据监督轻打分器。 | [并行方向 2 任务书](surveys/block-local-freq-spatial-vtc/history/plans/GPT-TASK-PLAN.md) · [状态](surveys/block-local-freq-spatial-vtc/history/versions/STATUS.md) |
| **汇报衍生宽调研 + 资料复用** | Fourier 全景 → 并行方向 3 | 基于 12-02 导师汇报正面回应“DCT+空域残差 vs 特征金字塔”，只读复用全景 DCT/Braco 底座，拉宽检索至经典 CV 金字塔（拉普拉斯/FPN/ViTDet/小波）、MLLM 跨层融合（含 Qwen3 DeepStack）与工业微缺陷实证。 | [并行方向 3 任务书](surveys/freq-vs-feature-pyramid-vtc/history/plans/GPT-TASK-PLAN.md) · [状态](surveys/freq-vs-feature-pyramid-vtc/history/versions/STATUS.md) |
| **导师扩展并行探索 + 资料复用** | 并行方向 2 + 并行方向 3 → 并行方向 4 | 针对“超越 Haar 的高阶/几何/可学习小波家族全库覆盖为 0”，单开第 4 路并扩展至专业期刊、OpenReview 被拒稿、权威博客与专业论坛四级渠道，只读复用方向 2/3 的基础 DWT 与工业基准资产，一步深拆核心消融与附录。 | [并行方向 4 任务书](surveys/wavelet-geometric-vtc/history/plans/GPT-TASK-PLAN.md) · [状态](surveys/wavelet-geometric-vtc/history/versions/STATUS.md) |

## 维护约定（单点同步）

1. **新开课题**：创建课题目录及权威状态文件（`LOG.md` 或 `STATUS.md`）后，在总表追加 1 行；仅当任务书明确承接或复用已有课题时，在关系图与核验表加边，独立课题保留无连线节点。
2. **暂停 / 改判 / 终止 / 归档**：先在课题权威状态文件顶部追加带日期的决策记录（写清改判内容、作用层、决定性依据与恢复条件，不删改历史版本），再同步更新本页总表对应行的“更新日期 / 当前处置 / 执行进度 / 判断与条件”。
3. **跨版本演进（如 V1 → V2）**：同课题内原地升版不新增总表行，将“课题（权威入口）”链接切至最新 `STATUS-V2.md`，并在判断栏简要注明旧版如何处置。
4. **不回写历史快照**：[2026-vtc-landscape.md](../knowledge/landscapes/2026-vtc-landscape.md) 仅作立项参考快照，不再反向同步各课题的实时去留状态。
