# 课题日志：频域–空间混合视觉 Token 压缩（表征兼容、高频残差补全与自适应预算分配）

## 段 E 后续决定 · 2026-11-30

用户在「拓宽 Fourier 研究方向」讨论中认为，I1 最后只比较粗格构造与残差选点的交互，作为独立课题太窄。I1 留作以后可能用到的消融，原方案搁置。后续工作转向 [Fourier 主干全景](../../../projects/fourier-backbone-landscape/history/plans/GPT-TASK-PLAN.md)，探索按通道、按局部区域及结合空间方法的可能性。下方保留讨论前的段 E 交接判断。

## 段 E 交接快照

- **当前状态**　Tier 1｜段 E 阶段 5–7 完成（2026-11-30）。停在「段 E → 段 F 用户定向阅读与讨论检查点」。资源 `unchecked`、执行 `not-run`、最新结果 `n/a`。
- **已完成段**　A 定题，B 建图，C 核对基线及缺口，D 起草 I1–I4。E 红队、外部查新、三项裁决与双轴评分已写回 [IDEAS.md](../IDEAS.md)。I1 收窄为 L3 主线（V 3.50、T 3），I3 限于依赖混合表示的 L3 模块（V 3.00、T 2）；独立 I2、I4 均 L2 淘汰，分别留下接口诊断与同锚评测。查新新增七篇按独立阶段登记于 [LITERATURE.md](../literature/LITERATURE.md#segment-e-new-papers)。
- **本次授权边界**　仅段 E，已到停点。**下一决策人为用户**：定向读 I1 的 Bifocal / Braco / ApET、I3 的 CondenseVLM / PromPrune / Foveated 后，选择只留 I1、同时保留 I3 为可撤模块，或止损换题。每篇核心算法、结果边界与固定源码见 [阅读清单](../IDEAS.md#segment-e-reading)。
- **下一棒与必读切片**　用户拍板并另行授权后，段 F 才由新上下文 GPT-6.2 Sol 进入阶段 8。先读用户决定、本接力块、[当前候选及最快判别](../IDEAS.md)、[查新补录](../literature/LITERATURE.md#segment-e-new-papers)与技能 E→F 契约。段 G 独立审计仍待后续授权。
- **允许写入范围**　本段已原地收口到同目录 IDEAS、LITERATURE 和 LOG；MLLM 只读。下一段写入范围随用户的选题决定确认。
- **未解风险**
  1. 同物理入口下，校准 DCT 是否胜过池化＋插值残差，以及抑制背景纹理后是否胜过显著度单臂，均无本地证据；公开方法与公开提案已覆盖大部分组件。
  2. 在每图多问共用一档的约束下，最佳静态配额可能已经足够；单参考路由的热点近似、额外墙钟和真实问题收益均待验证。
  3. Bifocal 可直接核验的定量版本为 arXiv v2。11 月在审回复镜像另提等入口单阶段与动态配额；官方接口要求验证，修订稿页码、Qwen 发布实现及这些扩展结果仍待一手核对。

---

## 段 A 选题与检索契约

- **上位交叉与选题缘起**：将原方向 5（无干扰回填 + RoPE 保持 × OCR/计数）沿 `framework.md` 升维至上位交叉轴 **`Output Representation & Spatial Structure (Transform Coding / Hybrid Frequency–Spatial + Coordinate/RoPE)` × `Learnability & Adaptation` × `Global–Local / Channel–Spatial Adaptive Budget`**，并与 `MLLM` 中已深读的 `Fourier Compressor`（ECCV 2026 Spotlight）/ `Braco`（NeurIPS 2026 Spotlight）线索合流。
- **核心研究问题（大方向宽入口，先建图后收敛，面向简洁 `method`）**：在视觉 token 压缩从“保留原始 patch 子集”迈向“频域/变换编码及频域–空间混合表示”时，为什么换表示会在冻结或轻适配 MLLM（涵盖固定网格 LLaVA 与原生动态分辨率 M-RoPE 底座）以及 OCR/计数等细粒度任务上发生崩溃或退化？在拆清**子空间高频截断、跨 token 坐标/RoPE 接口失配、以及通道/空间静态配额**三类根因后，能否构建简洁、低门槛可证伪、并能自然长出独立 `method` 的频域–空间混合压缩与接口适配机制，在同实测延迟与透明适配成本下超越纯原 patch 剪枝与静态频域基线？
- **归类分组维度（仅用于段 B/C 分组建图，不预设淘汰）**：
  - **`F1` 表征与接口兼容（Representation × Coordinate/RoPE × Learnability）**：频域/变换/混合表示在冻结、校准、仅训接口与轻适配（含 1D-RoPE 与原生动态分辨率 M-RoPE）下的失配根因、同子空间坐标组织（系数 vs iDCT vs 混合）及位置编码保持。
  - **`F2` 低频主干 × 高频残差补全（Frequency Backbone × Local Detail / OCR / Counting）**：低通截断对文字/计数/小目标的物理损失，利用真数学重建残差 $R(X)=X-P(X)$ 或多尺度小波高频子带做无干扰局部补槽，以及消除合并/回填时的特征叠加干扰与位置冲突。
  - **`F3` 频域–空间自适应配额（Channel / Input / Query-Adaptive Frequency Budget）**：跨 ViT 通道的频带敏感性分化（承接 `MLLM` 通道频率预算未验假说）、打破固定 `c/s` 比例的动态全局–局部配额 $K = K_b(I, Q) + K_r(I, Q)$ 及跨问复用性。
- **双底座并行建图策略**：
  - **路 1（LLaVA-1.5 / 固定方形网格）**：直接对齐 `Fourier Compressor`、`Braco`、`VisionZip`、`RESTORE`、`VisionTrim` 现有公开资产与实验卡，便于单卡极快复现 baseline 与受控消融；
  - **路 2（Qwen2.5-VL / Qwen3-VL 原生动态分辨率 + `2×2` Merger + M-RoPE）**：验证现代旗舰非方形网格与多维 RoPE 下的真实失效、坐标兼容与部署价值。两路并行建图、分列对照，不跨底座硬比绝对分。
- **调研模式与库外新文献硬要求**：
  - 采用**聚焦延续模式（复用只读 `MLLM` Fourier/Braco/Q9/2026 四会切片）+ 关键空白双路补盲**（一路偏变换编码/小波/DCT/表征可学性机制词，一路偏原生分辨率 M-RoPE、OCR/计数失效、免训与轻适配反例词）；
  - **库外一手新文献 ≥ 50%**：段 B 须重点补查 2023–2025 经典变换/频域/压缩接口工作（如 TokenLearner、ToMe、Wavelet/DCT ViT 压缩、Matryoshka、LLaVolta、LLaVA-PruMerge、VisionZip 等）、ECCV 2026 / ICCV 2025 / EMNLP 2026 正式版（如 *Fourier Compressor*、*SWIFT*、*CLSE*、*CondenseVLM*）及 2026-08 至 2026-11 最新 arXiv 预印本（如 *WaveZip*、*SVD-Prune*、*ST-Pruner*、*SPARE*、*VPRune*、*Carry the Fine Print*、*Layer-Aware PE*、*Projector Is All You Train* 等），确保最终纳入 `../literature/LITERATURE.md` 的一手论文中库外新补占比 ≥ 50%（按真实相关量收口，严守 `SKILL.md` 上限，不凑数，也不只复述 MLLM 旧卡）；
  - **正交设计矩阵与证据口径**：核心方法论文均按 `framework.md` §8 填齐正交设计轴，明确标注发表状态、精确版本、PDF 页码/表号与代码核查等级（`docs-browsed` vs `core-path-verified`），不把 `screened` 摘要当作全文证据。
- **首篇论文偏好与算力分档登记**：
  - 面向 CV 顶会与首篇立项，下游段 D/E 优先保留“单卡跑现成 baseline 即可观察清晰失效 + 能自然长出简洁 `method`”的切口，不走纯诊断；
  - 段 B/C 不以训练成本提前剔除路线，但**逐篇显式登记真实训练开销（更新模块、数据量、GPU·h、是否逐预算单训）与推理端到端实测口径（含压缩器耗时与真机延迟）**，支持“单卡探针/免训验证 → 拿卡轻适配扩上限”分档。

---

## 进展日志

- **2026-11-29｜前置防扎堆快检与上位拓展**：对原方向 5（无干扰回填 + RoPE 保持 × OCR/计数）完成 2026-09–11 arXiv 防扎堆快检，检出 `VPRune`（`2609.24485`, `screened`）、`Layer-Aware PE`（`2609.23715`, `screened`）、`Carry the Fine Print`（`2611.25506`, `screened`）、`CondenseVLM`（EMNLP 2026, `screened`），并本地复核 `RESTORE` PDF p.13 Table 11（VisPruner@64 287→273 为 12 组中唯一轻微下降例外）；决定跳出过细配方，沿 `framework.md` 上位交叉拓展并与 `MLLM` 的 Fourier / Braco 线索合流，确立 `F1 / F2 / F3` 宽入口及 LLaVA + Qwen 原生分辨率双路并行路线。
- **2026-11-29｜段 A 完成**：创建 `topics/archive/freq-spatial-hybrid-vtc/history/decisions.md`，锁定聚焦延续 + 关键空白双路补盲模式、库外一手新文献 ≥ 50%、双底座并行与成本分档契约；等待移交 GPT-6.2 Sol 启动段 B，随后独立 Astra 执行段 C。
- **2026-11-29｜段 B 完成并暂停**　按两路独立补盲完成 [LITERATURE.md](../literature/LITERATURE.md) 的 27 个去重身份与十轴矩阵，库外 15 个（55.6%）。局部回填反例、版本和计时缺项已定位，段 C 的三个核对入口标为 `pending-check`。等待独立 Astra 上下文获段 C 指令。
- **2026-11-30｜段 C 完成并暂停**　双路各锁五项，补录 VisionZip，核实 Fourier 的五个权重修订、Braco 的坐标默认差异、RESTORE 的公开实现与 OCR 反向行，修正 CAR 的任务预算，并补齐 Carry 的去补偿行与 ET-Prune 的 PDF 页码。F1 位置映射、F2 同锚残差归因、F3 分配与缩图的竞争已列入[证据与缺口表](../literature/LITERATURE.md#阶段-4已确立证据与可检验缺口)，等待独立上下文 Gemini 4 执行段 D。
- **2026-11-30｜段 D 完成并暂停**　完成阶段 4 跨脉络补刀（核出 Fourier/Braco 源码中正交 iDCT 的 $\sqrt{L/K}$ 幅值膨胀与 Braco 实装未用真残差/无残差坐标，修正 F1 至冻结底座、收缩 F3 通道假说至图像端动态全局–局部配额、主线回锚频域–空间混合），起草 [IDEAS.md](../IDEAS.md) 4 条候选（`I1`–`I4`，均标 `draft-pending-redteam`）；等待新开干净独立 Astra 执行段 E 并在段 E→F 暂停汇报。
- **2026-11-30｜段 E 完成并暂停**　检索 2025–2026.11 arXiv、顶会、OpenReview 与作者实现，另录七篇新近邻。I1 仅留粗格×选址交互，I3 限于有静态余量的附属模块；I2 并入接口诊断，I4 淘汰并保留评测纪律。已交付六篇定向阅读定位，等待用户取舍。
