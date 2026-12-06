# 路线 3 执行记录

2026-12-01 · 本轮授权为 Phase 0–4 连续运行，Tier 1 文献与方法设计、Tier 2 静态核查。Execution `not-run`，latest run `n/a`。初始仅有任务书。

**最终恢复点：Phase 0–4 全部结束，A4 对修订稿复核通过。** 唯一候选的路线结论为「推进到单卡先导验证」。本次连续授权已用至计划终点；后续 GPU 验证属于 Tier 3。先读 [2–3 分钟导读](../../literature/READABLE-GUIDE.md)，再看 [候选与裁决](../../literature/02-METHODS-AND-VERDICT.md) 或 [首日探针](../../designs/03-FIRST-PROBES.md)。

## 起点与窗口

| 种子 | 本轮复用 |
|---|---|
| [Fourier 导读](../../../../projects/fourier-backbone-landscape/literature/reading-guide.md) 与 [来源台账](../../../../projects/fourier-backbone-landscape/literature/landscape.md) | Fourier、Braco 为改造对象。RDTok、TACT-KV、Frequency-Aware Token Reduction、FMVR、Fre-Res 分别核对码率、体数据缓存、ViT 内剪枝、池化和视频残差。 |
| [混合表征 F3 与宿主接口](../../../../archive/freq-spatial-hybrid-vtc/literature/LITERATURE.md) | 物理槽、坐标并集、分支宽度和路由成本分账。Qwen3 三路 DeepStack 均需同步，Qwen2.5 需处理原生非方网格。 |
| [MLLM 通道频率预算假说](../../../../../../MLLM/wiki/efficiency/Compression-Information-and-Utilization.md) | Fourier 的跨通道平均谱仅支持总体低频集中。通道分化及其任务价值仍待验证。 |

2026-06-01 至 2026-12-01（含当日），检索 arXiv 公开索引、ECCV 和 NeurIPS 2026 题录。四组检索均配 visual token / VLM / MLLM，分别加 channel-wise frequency / octave / channel splitting、sub-band / 3D DCT、spatial-channel compression / asymmetric bandwidth / channel subspace、rate-distortion / frequency / channel pruning；另用命中标题核身份。[ECCV 题录](https://eccv.ecva.net/Conferences/2026/AcceptedPapers) · [NeurIPS 题录](https://neurips.cc/Downloads/2026)

初判黄灯，操作口径是同一单图读字或压缩问题的结构近邻，或使用通道精度、频率但预算单位不同的近邻。优先深核 Braco、RDTok、Foveated Compression、TACT-KV 和 11 月 26 日预印本 Memryoshka。完整撞车另按单图、分子空间空间带宽、LLM 入口短序列三项同时满足核实。索引覆盖和命名影响召回。检索篇数只用于安排核查顺序。
### 快检计数口径

初筛五项加上经题录与引用链补到的 PADL+（同一篇 PADL）、Bifocal 及独立回查补入的 Carry，共 **8 项需优先辨析的邻近工作**，对应黄灯的 3–8 篇“邻近但角度不同”。其中 Braco、Foveated、PADL+、Bifocal、Carry 已有单图短入口；RDTok、TACT-KV、Memryoshka 的主要约束分别是原位置码率、体数据 KV 与流式视频存储/读出。按三项同时满足的完整同构口径，这八项中已确认 0 项。分级只指这份回查清单，不能据此估计全领域工作总数。PARCEL 的 v1 首发为 2026-05-28；列入完整竞争方法，未放入近窗计数。[PARCEL 版本页](https://arxiv.org/abs/2605.30126v1)

## 审核纠错记录

| 原判断与影响 | 一手定位与修订 | 状态 |
|---|---|---|
| 字典编码只压表示大小，可能漏掉同类短接口 | PADL v2 p.22 §E.3 明示 direct adapter 输出较短前缀；8× 表示量与表 8 视频 FLOPs 单记，图像实际 K 未给。[PDF](https://arxiv.org/pdf/2606.22352v2#page=22) | verified |
| 只靠高低频两条路径足以支撑新颖性 | PARCEL v1 pp.4–6 Fig.3 已含低频锚与高频查询足迹；Wave-ViT §3.2 已有先降秩再子带打包。完整候选必须在等 K 和近似等成本下给出可以推翻的独有预测。[PARCEL](https://arxiv.org/pdf/2605.30126v1#page=5) · [Wave-ViT](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136850324.pdf#page=6) | verified |
| 三轴 DCT 可直接支持把 ViT 通道当第三个有序轴 | TACT-KV v1 §§2–3 中的第三空间轴对应体切片，变换在各通道内做。沿通道的基需另行拟合或证明排序有义。[PDF](https://arxiv.org/pdf/2611.07593v1#page=4) | verified |
| 容易把低秩细节回填与异构频带接口视为同一贡献 | Carry v2 pp.3–4 Fig.2、Eqs.7–10 已有 128 维 donor 和本地相对位置矩、零新增槽；PARCEL 的 16/64 两档恰好仅有空间锚。W1 版图已补入并按协议区分学术目标、接口形状与位置。[Carry v2](https://arxiv.org/pdf/2611.25506v2#page=4) · [PARCEL §3.3](https://arxiv.org/pdf/2605.30126v1#page=6) | verified |
| Phase 1 独立事实审核 | 复核 Fourier Tables 2–4、Braco Tables 1/9、PADL+ App.E 的单位以及 PARCEL 的频谱统计粒度。近半年边界按 arXiv 首次公开日期，会议正式身份按官方题录。2026-12-01 放行方法设计。 | verified |

## 方法选择与审核进度

Phase 2 保留一个可检验的完整接口。每个局部空间块发送一行，按当前块不同频带的投影能量分配定宽字段。固定换基可被线性 projector 吸收，因此去掉内容分配、用旋转后的空间基重新校准、给普通非线性打包器相同算力，均是必要对照。3×3 核心规格的 64 个物理行、地址与投影开销已验算。Phase 3 据此完成增量查新。

Phase 3 增量查新与独立裁决通过。Tretter–Bouman 1995 已给出频率专属 KL，DocPedia 已有真实频域打包读字，Carry 已有低秩同槽回填；可主张的差异已收窄到完整的内容条件接口。N/S/P/C=3/4/3/3，V=3.30，T=3，R 单列。三门通过，选单一候选进入 Phase 4 静态可行性核查；重构轮数 0。[完整判据与原始出处](../../literature/02-METHODS-AND-VERDICT.md)


Phase 4a 复核确认有可区分的便宜端点。可用相同词框、相同非线性读出的冻结特征探针区别候选与旋转基；静态判断支持进入先导。256 张留出图只够筛较大配对差；需要语言适配才能判断完整 VLM。Phase 4b 在导读成稿后完成独立终审，修订及复核记录如下。

**模型分工记录。** 文献广搜、跨域、事实审查、增量查重与资产核查使用具名 explore（gpt-6.2-sol / high）。架构、独立裁决和导读后的终审使用具名 deep-review（gpt-6.2-astra / high）。各阶段均由主进程统一写盘。主进程为本次 Codex 会话，接口未提供可独立核实的主进程具体型号与推理档位，未把指定配置记成已测事实。

### 终审修订

| 终审核查的问题 | 定稿处置 | 状态 |
|---|---|---|
| 64 槽升级至 36 槽时有 30 个候选包，16 个 one-hot 地址不够 | 02 给出跨预算固定 16 维的唯一编号（含 5 位包号与零号），各档重新校准，64 槽也重跑同编码。3×3 首日 one-hot 单独保留。 | verified |
| 不同宿主的位置与不同配置的断言混用 | Qwen 逻辑位置与物理 cache 分账；LLaVA 的 64 槽各臂共享正常连续位置，dense 原位为 576；补入加载器 basename 条件与固定源码。 | verified |
| 开发集最强普通臂和随机旋转臂可能导向相反拨卡判断 | 两个对照都由 dev 锁定且均须通过；重复臂只比一次，dense 单列阳性；阳性无效不作正负裁决。区间跨阈留为不确定。 | verified |
| 文字类型、前端投影与适配机会边界不够精确 | 首日限定短近水平英数串。1.01 亿 MAC 为候选投影毛额；净时延待测。普通空间 MLP 只在 fit 联训，PCA 臂冻结基。GQA/RefCOCO 的非劣界及区间分母已明确。 | verified |

2026-12-01 最终验收：已回读五份交付，独立终审复核关闭上述四类问题。目录内本次新增五份 Markdown，原计划保留；本地相对链接和 Markdown 表格列数已检查。最终状态：文献定向核读 `partial`，宿主及主基线核心路径见 01/03，候选 Code=`unchecked`、Resources=`requirements-listed`、Execution=`not-run`、latest run=`n/a`。
