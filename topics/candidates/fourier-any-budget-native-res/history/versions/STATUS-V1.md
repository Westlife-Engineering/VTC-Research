# 路线状态与证据审计

2026-12-01（台北）。当前处置为**推进到首日探针**，研究价值 3.15/5。Tier 1 + Tier 2，单图、固定权重切换预算、原生 Qwen 视觉接口。执行里程碑 `not-run`，最近运行 `n/a`。

## Phase 0　种子与近期密度

| 已读入口 | 复用事实及待核问题 |
| --- | --- |
| [主干导读](../../../../projects/fourier-backbone-landscape/literature/reading-guide.md) · [综合](../../../../projects/fourier-backbone-landscape/reports/research-synthesis.md) · [复现手册](../../../../projects/fourier-backbone-landscape/designs/reproduction-playbook.md) | Fourier 有 7 组公开权重，Qwen 已有动态长宽路径。Braco 专训与视频 Fre-Res、FMVR 分开核查。 |
| [频域/空间文献表](../../../../archive/freq-spatial-hybrid-vtc/literature/LITERATURE.md) | 正交变换的常量幅值、processor 网格更新、Qwen3 三路注入和 CAR 同索引原则。 |
| [MLLM 训练暴露审计](../../../../../../MLLM/maintenance/research/2026-11-24-compression-placement-adaptation.md) | M³ 同 epoch 的单尺度训练与多尺度监督次数不同，DocVQA 有专训领先的工作点。 |

**快检黄灯**（workspace-inference）。2026-06-01 至 12-01，外部 Web 索引覆盖 arXiv、NeurIPS/ECCV 及作者页。第一轮按任务书两组布尔式搜 any-budget / matryoshka / elastic / progressive × DCT / Fourier / Qwen，以及 frequency / DCT × M-RoPE / dynamic resolution / DeepStack；第二轮拆成 visual token coding / variable rate / adaptive budget / native resolution 搜同义词。Braco、RDTok、Foveated、ET-Prune、CAR 构成需区分的压力，视频编码另列。直接近邻按同为单图入口压缩、频域表征、一个权重切多个预算且维持原生几何四条件筛；初筛尚无经全文确认的四条件命中，未触发 >8 项直接近邻的红灯阈值。检索受索引、关键词、版本延迟影响；不同词命中同一论文仅计一项。[Braco](https://arxiv.org/abs/2609.35232) · [RDTok](https://arxiv.org/abs/2610.00204) · [CAR](https://arxiv.org/abs/2611.29489) · [Foveated](https://arxiv.org/abs/2610.07729) · [ET-Prune](https://arxiv.org/abs/2608.01979)

Phase 0 的处置为黄灯继续，优先核查最接近的已发表方法。

### Phase 1　改变方法边界的证据

按同一工作合并版本。宽口径的部署竞争还包括 VisionSelector（2025 首发、2026-08 v2，ACM MM）、DiFiT（11-11 v1）、Carry（11 月 v1）、Glance-ETD（11 月 v1）。FMVR 的 CVPR Findings 发表于 6 月，首稿在 3 月。将新发、修订和会议日期分列后，沿用黄灯。若只看宿主与预算，已有多篇直接对手；把变换接口也纳入后，查证范围内没有已实证的完整等价物。[VisionSelector](https://arxiv.org/abs/2510.16598v2) · [DiFiT](https://arxiv.org/html/2611.15069v1#S3.SS3) · [FMVR 正式记录，印 9726–9737](https://openaccess.thecvf.com/content/CVPR2026F/html/Pan_Frequency-Modulated_Visual_Restoration_for_Matryoshka_Large_Multimodal_Models_CVPRF_2026_paper.html)

| 原判断 | 核查定位 | 修订及状态 |
| --- | --- | --- |
| Fourier 每档都做完整 LLM 全参训练 | v3 p.9 Table 2；[7 组公开权重清单](../../../../projects/fourier-backbone-landscape/designs/reproduction-playbook.md) | 分档发布已核。LLaVA 二阶段为 LoRA，逐档初始化和总训练 GPU·h 未见明示；Qwen 才是三块均更新。verified |
| Fourier 无法处理非方图 | [作者 helpers.py::_new_side/compress_one_image](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/qwen_vl/helpers.py) | 现有实现对每轴分别乘同一比例再向下取整、最少 1。缺口限于跨比例质量、原坐标策略与 Qwen3 支路。verified |
| Braco 每档恒为约 55 GPU·h | [v2 pp.22–23 §J.5/Table 9](https://arxiv.org/pdf/2609.35232v2#page=23) | 576 输入、16 输出的代表运行 55.2 A100 GPU·h，2880 输入的代表运行 68。逐档训练由协议确认，单档时间不可普乘。verified |
| FMVR 或 Fre-Res 已完整覆盖本路 | [FMVR v1 pp.15–16](https://arxiv.org/pdf/2603.11220v1#page=15) · [Fre-Res v2 p.20 App.F.5](https://arxiv.org/pdf/2605.16366v2#page=20) | 前者 Qwen 为定方图单档，后者 DCT 沿视频时间轴、扫参表的数量只计时间支路。同宿主每档是否共享训练权重依各文报告。verified |
| 单权重多预算、冻结 Qwen 或嵌套本身能成为主贡献 | [VisionSelector v2 p.17](https://arxiv.org/pdf/2510.16598v2#page=17) · [DiFiT §III.C](https://arxiv.org/html/2611.15069v1#S3.SS3) | 两者已验证同宿主单套 scorer；DiFiT 的硬 top-k 亦严格嵌套。需有不同读出和可区分的质量–成本预测。verified |
| M³ 多尺度和单尺度各跑一轮即可排除曝光解释 | [ICLR 版 p.5 Eq.3.2、p.7 Table 2](https://proceedings.iclr.cc/paper_files/paper/2025/file/722fcbc1a6667f2075d75ea79a1b3552-Paper-Conference.pdf#page=5) | 样本数相同，每个答案参与监督的尺度数不同。分别配平唯一图、标签位置、更新步与实际计算。verified |

独立事实审核确认黄灯。Braco 的预算分配图在 v2 PDF p.9 标 Fig.5(a)，HTML 自动排为 Fig.4(a)，按版式定位；App.J.3 的模块 FLOPs 随细节槽改变。M³ 正式 PDF p.5 的多尺度目标是 Eq.3.2。DiFiT 只在主预算的全长软 mask 上做 CE/KL，另有 dense teacher；小预算辅助监督为 mask，论文还报告额外保留率的 DocVQA 曲线。三档主表不能概括全部评测。以上均已回读原文，状态 `verified`。[Braco PDF](https://arxiv.org/pdf/2609.35232v2#page=9) · [Braco HTML](https://arxiv.org/html/2609.35232v2#S4.SS4) · [DiFiT §III、IV.C](https://arxiv.org/html/2611.15069v1#S3.SS2)

### Phase 2–3　候选与检索范围

保留一项候选。内容密度在原视觉格上确定预算无关的局部扩张，再做渐进 DCT，以精确 K 个原坐标锚输出；常量/不规则整数档/极细笔画与非方图都进入验收。同权重仅指每个宿主内部。Phase 2 已完成结构设计，Phase 3a 已完成候选特定检索与传统原语回溯。[方法和检索矩阵](../../literature/02-METHODS-AND-VERDICT.md)

原判断“首次变形后 DCT、首次不规则正交读出”分别受 Better Compression with Deep Pre-Editing（IEEE TIP 2021）与 Foi 等（IEEE TIP 2007）直接限制。PLOS ONE 2016 已复用内容依赖变形核扫压缩率。LookZoom 已在原生 Qwen3 上实现逆 CDF 图像视图。主张已收窄并新增同变形同锚池化及压紧行标准 DCT 两个反事实。状态 `verified`（先例与裁决范围）；候选效果 `not-run`。

## Phase 4　首日可行性和交付

W3 判为唯一候选 Conditional L3。N/S/P/C=3/4/3/2，V=3.15，T=3，R=3 只作备注。W4 保留 T3。主进程选定 6 图、三任务、2 档、5 个压缩臂加 dense，共 66 次短答，换取完整的 2×2 和抗混叠强对照。单卡 24 GB 的热运行估计只涵盖接好候选 runner 之后的首筛。支持进入首筛，完整训练立项暂缓，未动用重构轮次。[首日实验卡](../../designs/03-FIRST-PROBES.md) · [决策导读](../../literature/READABLE-GUIDE.md)

| 状态轴 | 截点 |
| --- | --- |
| Literature | `partial`，以 [01](../../literature/01-LANDSCAPE-AND-PRIMITIVES.md) 和 [02](../../literature/02-METHODS-AND-VERDICT.md) 所列实际章节为准；个别范围外工作 `screened` |
| Code | 固定原生与 Fourier 接口 `core-path-verified`，仅指静态符号核查；新方法 runner `unchecked`，待实现 |
| Resources | `requirements-listed`，已固定公开快照、数据和 scorer，目标环境与 GPU 未验 |
| Execution / latest outcome | `not-run` / `n/a`；显存、时间均为 `estimate` |
| 模型分工 | W1 两路、A1、W3 增量和 W4 均按 `gpt-6.2-sol/high` 指定；架构、独立红队和 A4 按 `gpt-6.2-astra/high` 指定。主进程使用当前会话模型，运行接口未回报可独立核验的主模型标识/推理档。主进程统一写盘。 |

### 终审纠错

Fourier v3 p.11 Table 4 的 Avg. 栏写 71.1→72.6。初稿把它直接解释为六列平均增长 1.5 分。用 MME/28 归一化、六列等权的示例重算为 72.4613→72.6143，原表的聚合口径未获得解释。01 现按作者列转述，导读及 02 的动机只据每图平均槽数和 TextVQA 的原始值。纠错状态 `verified`（修订后独立复读）。[原表](https://arxiv.org/pdf/2508.06038v3#page=11)

面积池化初稿只写了不规则末列的行宽。首日协议现同时规定末行的列高，Lanczos 共享单元中心、两轴尺度与边界，避免转置图上的强对照使用不同足迹。纠错状态 `verified`（修订后独立复读）。

**终审定稿，Phase 0–4 完成。** A4 在导读写成后完成实质与结构审查，并对上述两处修订从磁盘复检通过。复核包括条件坐标的 Jacobian、不规则读出的加权正交/DC、非方图及去/回原坐标、Qwen2.5 非 packed 与 Qwen3 DeepStack 源码、评分公式和估时边界。5 份交付物齐备，本地 Markdown 链接可解析，66 次短答与 36 KiB/槽容量口径已复算。最终处置为**推进到首日探针**。研究设计与评估已闭环，候选 runner 待实现，实际试验属于后续 Tier 3 授权。
