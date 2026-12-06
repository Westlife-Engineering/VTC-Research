# 路线 2 · V2 增量记录

2026-12-01，Tier 1 + Tier 2。Phase 0–4 已按结局 B 完成，独立 A4 终审通过。宿主代码与配置为静态证据；目标设备、训练、时延和任务结果均未运行。全项目 Execution `not-run`，Latest run `n/a`。通过 [V2 任务书](../plans/GPT-TASK-PLAN-V2-SCALE.md) 连续执行。

**继承范围。** [V1 的结论与全部纠错链](STATUS-V1.md)、[旧方法与反证](../../literature/02-METHODS-AND-VERDICT.md)、[V1 横评卡](../../literature/READABLE-GUIDE.md) 直接引用。已核 v5.3.0 `aad13b87ed59f2afcfaebc985f403301887a35fc` 核心实现、2B/4B、CAR、δ-Vision、V-CoLA、InfiniteVL、DTP、HEED、TimeViper、Reroute、IA-DeltaNet、HLA-WM、Stiefel Tucker、SDG、AlphaEdit、WriteSAE 均未重新做文献扫描。V1 只给过一项有条件的 L3，实验证据未建立“短图下不饱和”。V1 的 10.5 MiB 是 2B 从 1,024 到 128 槽节省的 Full KV。本轮排除短图冻结边界恢复、只用局部 DC 的新颖性主张。额外继承 [Fourier 目录的增量入口](../../../../projects/fourier-backbone-landscape/literature/reading-guide.md)。

**命名。** 采用本轮用户指定的 `*-V2.md` 后缀。计划表中前置 V2 的 01/02/03 分别映射到 `../../literature/01-DELTA-LANDSCAPE-V2.md`、`../../literature/02-SCALE-METHODS-AND-VERDICT-V2.md` 和 `03-SCALE-EXPERIMENTS-V2.md`（按存活条件交付）；导读和状态文件沿用任务书原名。

**近六月增量快检：黄灯。** 2026-06-01 至 12-01 搜 arXiv、ACL/CVF、NeurIPS 作者及会议入口，组合 `Gated DeltaNet / hybrid linear attention / MLA × long video / multi-page × training / retrieval / frequency / orthogonal` 与 `KV compression / multimodal routing`。Spool 已为混合 GDN 的视频滑窗做可组合转移，TACT-KV 已压缩体积视觉 KV，FreshMem 是时空记忆强对手。在窗口和宿主外仍有 MuKV、ReKV 等需比的方法。六月窗口以首发与会议录用分列；没有把所有出现 hybrid 的命中当成“频带路由至不同层”。这是定向查新的拥挤度判断，不能推出领域穷尽。[Spool v1](https://arxiv.org/html/2611.23228v1) · [TACT-KV v1](https://arxiv.org/pdf/2611.07593v1) · [FreshMem v2](https://arxiv.org/pdf/2602.01683v2)

**版本与审查。** 主进程单写；W1 双路与 A1、W3 查新、W4（如适用）按 explore / gpt-6.2-sol high，W2、独立 W3 裁决及导读之后的独立 A4 按 deep-review / gpt-6.2-astra high。主会话精确型号和档位无法独立核验。研究只使用官方小型配置、论文与源码文本。

**版本纠错。** StreamTTT v2 Fig.3 给出的 VideoMME-Long 增益及 64K EgoSchema 数字在 v4 已变。01 采用 v4：相对 SWA 的约 10–14 分，以及 64K 下 60.8 vs 66.8；不混用旧稿。其 Table 3 匹配推理存储，未匹配全部方法的训练，V2 的空间对照须重训。

**主机核查。** 七个官方仓库的固定 revision、分片数、原生长度与模型尺寸见 [01](../../literature/01-DELTA-LANDSCAPE-V2.md)。9B/27B/35B-A3B 每位置 32/64/20 KiB，固定态（含卷积）49.5/147.75/61.875 MiB。还读了 InfiniteVL 配置与自定义实现，以及 DeepSeek 的默认配置类、eager/FlashAttention2 缓存分支。DeepSeek-VL2 两个候选的 4096 原生长度排除其作为 16K–128K 原生宿主。

**审查门。** A1 独立复算 Qwen 三宿主全部 15 行（KV、GDN、两类层 FLOPs），确认 6,608 槽上限；提出 32K 时 6.9× 编码仍可能保全全部位置，已补入 02。StreamTTT v4 和 FreshMem 的证据只支持特定任务与相应编解码路径。Phase 2 仅从上述边界设计增量方法。

**Phase 3a 更新快检。** 宽命题「原生 GDN 状态指导视频 Full KV 保留」改判红灯：DeltaS 已在同一宿主执行，且实测移植 HOLA 创新评分。窄命题「基于有地址的频带写后预测，在首个 Full 之前选位并存储带符号残差」进入独立裁决。AdaCodec 和 MuKV 进一步限制了残差编码、频域打分各自可声称的增量。出处与相同协议表内数字见 [02](../../literature/02-SCALE-METHODS-AND-VERDICT-V2.md)。

**Phase 2–4 处置。** W2 单一候选采用四带写入、纯内容读回和同位残差。W3 复核后将其从待判的 L3 假设降至 L2：写后结果等于当前直接系数加一个旧状态投影，直接预测器也能在首个 Full 层前完成选位并省掉这段稠密 prefill，非空历史可改变排名和所选位置；FlashCache 已使用低频预测误差挑选视觉 KV。可证伪性通过，主文体量未过。正式 Stage B 未启动，横评描述分 V=2.60，T=2，R 中。终止当前 V2 方法，未触发重构或 W4，无 03 交付条件。[两页导读](../../literature/READABLE-GUIDE-V2.md)与其余三份 V2 文档均已由 A4 独立复核放行。

**结构核验。** 对照启动时 SHA-256，六份 V1 文件及 V2 任务书逐一相同。本轮仅交付本目录四份以 `-V2.md` 结尾的记录，其中文内相对路径全部可解析。

**A4 定稿记录（verified）。** 独立复算三宿主 15 行、原生持久态和显式表字节，回读 DeltaS、FlashCache、SPECTRA、FLA 与 FA 固定入口。依终审修订三项：直接频带预测器共享早选位的时机与计算收益，实际选位可能不同；频带取自投影视觉特征，显式表的精度与未知问题检索须分别说明；写后恒等式的旧状态项在给定本组地址键时不显式含当前写值，仍通过内容键依赖本页。A4 已回读修后正文、导读与状态，确认五档账本、存储口径、并行边界、对手归因和终止决定一致。最终恢复点为[决策导读](../../literature/READABLE-GUIDE-V2.md)与[方法裁决](../../literature/02-SCALE-METHODS-AND-VERDICT-V2.md)；资源 `requirements-listed`，执行 `not-run`，最近运行 `n/a`。
