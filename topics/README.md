# 研究课题总览

正式项目、候选方向、专题调研和归档方向按科研用途组织。每个课题在自己的 STATUS.md 记录当前处置、执行里程碑和待决事项。历史摘要见[迁移前的课题总览](PORTFOLIO-HISTORY-2026-12-06.md)。

<!-- BEGIN GENERATED INDEX -->

## 正式项目（6）

| 课题 | 处置 | 立项 | 更新 | 实验里程碑 | 下一步 | 依据 |
| --- | --- | --- | --- | --- | --- | --- |
| [工业多任务质检的高效视觉压缩](projects/efficient-industrial-vtc/README.md) | 进行中 | 2026-12-19 | 2026-12-21 | small-scale-eval-done | 保留等时缩图与逐格 S0 对照。先核对 32 件实物的结构与关系真值，再估算正式评测需要的样本量。 | [STATUS](projects/efficient-industrial-vtc/STATUS.md) |
| [Fourier Anomaly Detection](projects/fourier-anomaly-detection/README.md) | 进行中 | 2026-12-25 | 2026-12-27 | bounded-repro-verified | E002 跨产品复核与 E003 开发已收束。保留各自对照，后续使用未参与选择的产品独立验证。 | [STATUS](projects/fourier-anomaly-detection/STATUS.md) |
| [Fourier 压缩主干全景](projects/fourier-backbone-landscape/README.md) | 进行中 | 2026-11-30 | 2026-12-23 | bounded-repro-verified | E010 六库主实验已完成，审阅频带定位与 AP 分歧。面积分组和 E008 长训暂缓。 | [STATUS](projects/fourier-backbone-landscape/STATUS.md) |
| [工业异常检测的视觉证据与计算分配](projects/industrial-ad-evidence/README.md) | 暂缓 | 2026-12-27 | 2026-12-27 | small-scale-eval-done | E001 初探已收口，暂停新实验。保留按字段补读、跨问复用和可复查的定位作为重开方向 | [STATUS](projects/industrial-ad-evidence/STATUS.md) |
| [工业视觉 Routing 的证据保留与代价](projects/industrial-visual-routing/README.md) | 进行中 | 2026-12-14 | 2026-12-20 | bounded-repro-verified | E006 效率补测保留两项缺测。E007、E008 已收尾归档。待研究者定：独立批次（未参与挑选的图）的质量复验，原始分辨率下的第二轮可选对照（固定 192 行预算、覆盖邻域放大、P61 低侧 16 窗），以及正常库检索优化。 | [STATUS](projects/industrial-visual-routing/STATUS.md) |
| [Lightweight Training · 工业视觉路由与轻量适配](projects/lightweight-training/README.md) | 进行中 | 2026-12-28 | 2026-12-28 | small-scale-eval-done | 本轮执行已暂停。保留等量与各自选步对照，复开时优先核验两类误报、数据扩充与路由专项的交互。 | [STATUS](projects/lightweight-training/STATUS.md) |

## 候选方向（5）

| 课题 | 处置 | 立项 | 更新 | 实验里程碑 | 下一步 | 依据 |
| --- | --- | --- | --- | --- | --- | --- |
| [后 Fourier 路 1 · 地址 vs 内容解耦早压](candidates/address-content-decoupled-vtc/README.md) | 待拍板 | 2026-12-01 | 2026-12-02 | not-run | 等待 Tier 3 授权，按先导协议检验自然双向反转。 | [STATUS](candidates/address-content-decoupled-vtc/STATUS.md) |
| [路线 1 · 可变预算与原生分辨率](candidates/fourier-any-budget-native-res/README.md) | 暂缓 | 2026-12-01 | 2026-12-01 | not-run | 保留多页先导及止损条件，主训练暂缓。 | [STATUS](candidates/fourier-any-budget-native-res/STATUS.md) |
| [路线 3 · 通道与空间非对称压缩](candidates/fourier-channel-space-asymmetric/README.md) | 待拍板 | 2026-12-01 | 2026-12-01 | not-run | 等待研究者决定是否开展 Tier-P。 | [STATUS](candidates/fourier-channel-space-asymmetric/STATUS.md) |
| [路线 4 · 统一理解与生成](candidates/fourier-unified-gen-understanding/README.md) | 暂缓 | 2026-12-01 | 2026-12-01 | not-run | 保留单卡保真探针，等待达到恢复主实验的条件。 | [STATUS](candidates/fourier-unified-gen-understanding/STATUS.md) |
| [后 Fourier 路 2 · 边际纠错双速长视频](candidates/marginal-error-routed-video-dit/README.md) | 暂缓 | 2026-12-01 | 2026-12-02 | not-run | 先验证真实草稿计时、锚收益与逐层 K，再复议主轮。 | [STATUS](candidates/marginal-error-routed-video-dit/STATUS.md) |

## 专题调研（5）

| 课题 | 处置 | 立项 | 更新 | 实验里程碑 | 下一步 | 依据 |
| --- | --- | --- | --- | --- | --- | --- |
| [并行方向 2 · 分块局部频空混合压缩](surveys/block-local-freq-spatial-vtc/README.md) | 已完成 | 2026-12-02 | 2026-12-09 | bounded-repro-verified | 首轮发布路径全量验收完成。Bifocal OCRBench 128 档与论文的 38 分差距待原评测记录对账。 | [STATUS](surveys/block-local-freq-spatial-vtc/STATUS.md) |
| [并行方向 1 · 弹性频空配比与异构接口](surveys/elastic-freq-spatial-interface/README.md) | 已完成 | 2026-12-02 | 2026-12-02 | not-run | 留存弹性配比与异构接口资料供后续设计复用。 | [STATUS](surveys/elastic-freq-spatial-interface/STATUS.md) |
| [并行方向 3 · DCT+残差 vs 特征金字塔](surveys/freq-vs-feature-pyramid-vtc/README.md) | 已完成 | 2026-12-02 | 2026-12-02 | not-run | 留存频域与金字塔机制对照及单卡探针设计。 | [STATUS](surveys/freq-vs-feature-pyramid-vtc/STATUS.md) |
| [工业异常检测中的 MLLM 视觉 Token 压缩](surveys/industrial-anomaly-and-visual-compression/README.md) | 已完成 | 2026-12-15 | 2026-12-17 | not-run | 根据 E006 配对结果复核工业选点与评分公式，另议高清重读与独立确认样本。 | [STATUS](surveys/industrial-anomaly-and-visual-compression/STATUS.md) |
| [并行方向 4 · 超越 Haar 的小波与几何变换压缩](surveys/wavelet-geometric-vtc/README.md) | 已完成 | 2026-12-02 | 2026-12-02 | not-run | 留存小波与几何变换的分册、证据卡和复用入口。 | [STATUS](surveys/wavelet-geometric-vtc/STATUS.md) |

## 历史归档（5）

| 课题 | 处置 | 立项 | 更新 | 实验里程碑 | 下一步 | 依据 |
| --- | --- | --- | --- | --- | --- | --- |
| [特征级粗压缩与按需局部展开](archive/coarse-to-fine-feature-expansion/README.md) | 已归档 | 2026-11-29 | 2026-11-29 | not-run | 当前课题已收口，新增机制差异时可复议。 | [STATUS](archive/coarse-to-fine-feature-expansion/STATUS.md) |
| [路线 2 · 频域记忆与混合线性骨干](archive/fourier-hybrid-linear-backbone/README.md) | 已终止 | 2026-12-01 | 2026-12-01 | not-run | 当前 V2 方法终止。长视觉上下文仍可复用缓存账本。 | [STATUS](archive/fourier-hybrid-linear-backbone/STATUS.md) |
| [频域–空间混合压缩](archive/freq-spatial-hybrid-vtc/README.md) | 已归档 | 2026-11-29 | 2026-11-30 | not-run | 原独立课题收口，I1 保留为未来可复用消融。 | [STATUS](archive/freq-spatial-hybrid-vtc/STATUS.md) |
| [后 Fourier 路 4 · 物理块稀疏反向塑形](archive/hardware-sparse-forcing-vtc/README.md) | 已终止 | 2026-12-01 | 2026-12-02 | not-run | 出现可区分预写副本的新写入规则时可复议。 | [STATUS](archive/hardware-sparse-forcing-vtc/STATUS.md) |
| [后 Fourier 路 3 · 分层持久化视觉 KV](archive/prefix-compatible-tiered-visual-kv/README.md) | 已终止 | 2026-12-01 | 2026-12-02 | not-run | 简单对照无法修正自然错绑复读时可复议。 | [STATUS](archive/prefix-compatible-tiered-visual-kv/STATUS.md) |

<!-- END GENERATED INDEX -->

## 课题关系与材料承接

图中仅绘制经任务书或决策记录证实的课题间关系：**实线 `-->`** 为立项分支，**虚线 `-.->`** 为转向拓宽或只读复用既有文献/接口资产；**无连线**表示独立课题（不把单纯时间先后或换题画成学术继承）。无 Mermaid 渲染时，直接读下方核验表即可掌握全部来源与承接。

```mermaid
flowchart TD
    ivr["工业视觉 Routing 的证据保留与代价"]
    eiv["工业多任务质检的高效视觉压缩"]
    ivr -.->|复用 E004 配对计时与 E006 成本分析| eiv
    fad["Fourier Anomaly Detection"]
    iad["工业异常检测的视觉证据与计算分配"]
    fad -.->|复用 Real-IAD 开发划分| iad
    ivr -.->|复用异常判分协议| iad
    lt["Lightweight Training · 工业视觉路由与轻量适配"]
    iad -.->|复用同图得失与证据干预| lt
    eiv -.->|复用工件划分与问答规则| lt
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
| **资料复用** | 工业异常检测的视觉证据、工业多任务质检 → Lightweight Training | 独立研究路由与压后适配的交互。复用同件问答、数据隔离和机制对照。 | [旧证据](projects/lightweight-training/literature/training-and-routing.md) · [E001 计划](projects/lightweight-training/experiments/E001-routing-adaptation/PLAN.md) |
| **资料复用** | Fourier Anomaly Detection、工业视觉 Routing → 工业异常检测的视觉证据与计算分配 | 复用工件划分与判分协议。独立比较视觉表示、读出和计算分配，频域与路由均可选。 | [工件划分](projects/fourier-anomaly-detection/experiments/E001-resolution-sensitivity/P0.md) · [判分协议](projects/industrial-visual-routing/experiments/E005-divprune-anomaly-routing/PLAN.md) · [项目范围](projects/industrial-ad-evidence/README.md) |
| **资料复用** | 工业视觉 Routing → 工业多任务质检的高效视觉压缩 | 沿用配对测量与路由开销分解，独立检验共享前缀和多条款需求。旧任务的正常库与评测成绩限原条件。 | [E006 效率实测](projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/REPORT.md) · [新项目决定](projects/efficient-industrial-vtc/STATUS.md) |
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

合并课题更新时先核对日期、证据与裁决范围，再运行索引生成工具。关系图和关系核验表只记录可追溯到任务书或决策的分支、转向及材料复用。
