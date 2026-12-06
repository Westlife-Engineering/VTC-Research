# 路 1 · V2 执行与证据记录

2026-12-01（台北），Tier 1 + Tier 2。任务范围、顺序与止损授权见 [V2 任务书](../plans/GPT-TASK-PLAN-V2-SCALE.md)。所有本轮新文件以 `-V2.md` 结尾。项目未初始化 Git，开工时已对本目录既有七份文件计算 SHA-256，交付时复核。

## Phase 0　从哪里接起

已读 [V1 状态与 6 条核验](STATUS-V1.md)、[V1 方法与裁决](../../literature/02-METHODS-AND-VERDICT.md)、[V1 导读](../../literature/READABLE-GUIDE.md)。直接继承 [17 篇基线及 12 篇原语](../../literature/01-LANDSCAPE-AND-PRIMITIVES.md)、[固定 Qwen2.5、Qwen3 DeepStack 符号与 SHA](../../designs/03-FIRST-PROBES.md)。V1 给形变后 DCT 的结论是 Conditional L3、V=3.15、C=2，已设计同形变 Lanczos 对照，实际执行为 not-run。V2 任务书把基线威胁简称为“逼平”，本文按尚待实测处理。

| V1 核验项 | 带入 V2 的条件 |
| --- | --- |
| Fourier 的训练和原生几何（两项） | Qwen 600k 单图×2 轮、三模块均更新；LLaVA 有不同配方。原生 Qwen 已处理矩形。 |
| Braco | 55.2 A100 GPU·h 对应 576→16，2880 输入代表配置为 68；其他预算另记。 |
| FMVR / Fre-Res | 单图固定配方与沿视频时间轴的变换按各自证据解释。 |
| VisionSelector / DiFiT | 冻结宿主上的共享预算选择和嵌套本身已有先例。 |
| M³ | Eq.3.2 每样本受多个尺度监督；同 epoch 的监督和算力需要逐项对齐。 |

**禁入范围**：冻结宿主后在 merger 端用小格 iDCT 加质数 QR，或为整数 K 拼空间格。V2 允许 4–8 张 80 GB 卡的实验设计、7B–32B 和多页，研究对象限于正交系数流与增量取证。本路排除 GDN 骨干、ViT 通道劈分/秩打包和视觉生成。子代理负责调研和独立审查，主进程统一写盘；研究与实验执行分开授权。

## 增量防扎堆快检

2026-06-01 至 12-01；以日期限定检索 `progressive visual evidence / multi-page progressive visual KV / frequency DCT visual tokens / compression-aware GRPO / progressive distillation` 等组合，另按标题检索 Sparsity Forcing、FlexTok、EPIC 等时间窗前基础对手。结果按首次发布、更新和会议身份区分。**黄色，局部红色**（workspace-inference）：压缩后训练、分档蒸馏、多页先扫后读分别已有完整系统；查到 SCOPD 和 LensVLM，将其优先交全文审查。快检尚不足以裁定有无“频谱直读＋同一推理轨迹追加”的完整等价物。[SCOPD](https://arxiv.org/abs/2609.34044) · [LensVLM](https://arxiv.org/abs/2605.07019) · [EPIC 正式记录](https://proceedings.nips.cc/paper_files/paper/2025/hash/6518f9339196e172fa0ceef48a85543a-Abstract-Conference.html)

## Phase 1　增量发现和纠错

两路增量调研已并表。训练型方法与多页系统见[增量版图](../../literature/01-V2-DELTA-LANDSCAPE-V2.md)。A1 以干净上下文核查关键一手文献。以下纠错同时约束方法设计与后续裁决。

| 原判断 → 一手定位 | 修订、影响与状态 |
| --- | --- |
| V1 已被同形变 Lanczos 实测逼平 → [V1 执行状态](STATUS-V1.md) | Lanczos 是最强待测反例，既有实验 `not-run`。verified |
| 稀疏训练自然省物理 KV → [Sparsity Forcing pp.5、13](https://proceedings.iclr.cc/paper_files/paper/2026/file/fc034d186280f55370b6aca7a3285a65-Paper-Conference.pdf#page=5) | 正文 full cache + decode 动态取值，附录 Alg.1 对 token 子集做 prefill 并存子集；不能从活跃条目推出实存字节。883/164 为两种 7B 的训练 GPU·h。verified |
| EPIC 要旧 checkpoint、约 96 小时可通用 → [§§3.3–3.4、Table 6](https://papers.nips.cc/paper_files/paper/2025/file/6518f9339196e172fa0ceef48a85543a-Paper-Conference.pdf#page=19) | 同步共享权重，教师压缩更弱，未必全量；表列 12.2×8≈97.6 A100 GPU·h，限于作者 LLaVA 配方。verified |
| 直接把系数交给 LLM 即新颖 → [FLM §III](https://arxiv.org/pdf/2608.28687v1#page=4)；可截前缀 → [FlexTok §3](https://arxiv.org/html/2502.13967v2#S3) | 分别已有离散系数语言建模与可变长生成码，完整近邻需比较多页理解任务和真实追加协议。verified |
| 多页压缩系统无缓存，或 cached 即逐层 KV 证明 → [LensVLM App.B](https://arxiv.org/html/2605.07019v4#A2) | 作者采用跨轮前缀缓存，cached 行额外指预渲染页图；0.13 秒是展开后额外前向。原图 QA 与文本渲染服务分别引用。verified |
| 按需多图就是逐轮取回 → [mmVB §2](https://arxiv.org/html/2610.18858v1#S2) | mmVB 在视觉编码前一次定各图分辨率。与 Doc-V* 读取已缓存的视觉特征、QV-PIC 组装预编译语言 KV 分开列。verified |

## Phase 2　保留的候选

W2 将 S1 与 S3 合并为一个可检验的方法；S2 为可拆训练因素，S4 为跨宿主交互实验。每页使用固定实 Fourier 前缀，问题生成局部模板，已付费的每个频率原子可同时更新不同候选位置的分数。未读余项界用于决定是否需要追加证据。主协议以所有原生页的初始段起步；缩略图按需打开原生页另列冷启动成本。固定页内顺序、半个正余弦对、页边零扩展、能量上界、访问后缀的权限及所有物理槽已在[方法稿](../../literature/02-V2-SCALE-METHODS-AND-VERDICT-V2.md)定义。证明对象为线性代理的排序，答案与部署优势留待独立裁决和测量。

## Phase 3　近邻与独立红队

査新把可主张的差值缩至“同一付费观测同时供定位与回答”。经典 TPAMI 2011 双界已经支持正交投影、渐进认证和 Walsh/矩形对照；CVPR 2020 RCCF 已让文字生成滑动视觉核。一般基都能用一个已读系数更新全部锚。Fourier 的专有限定是共轭对内用二维旋转取得平移模板系数，能否转化为更少总工时须实测。已补同列粗空间观察无法鉴别的构造，及小支撑空间紧界胜出的反向案例。[完整矩阵、推导与四门](../../literature/02-V2-SCALE-METHODS-AND-VERDICT-V2.md)

独立裁决 **暂缓主训练，Conditional L3；N/S/P/C=3/4/3/2，V=3.15，T=3，R=3**。W4 仅设计两级静态协议，未触发重构。W3 复核并纠正 Doc-V* 的论文动作名为按文本检索与按索引取页，缓存高分 merger 输出（[正式 PDF p.13 App.B Alg.1](https://aclanthology.org/2026.acl-long.2129.pdf#page=13)）；已改台账。

## Phase 4　静态资产、算力与复议

[两级协议](../../designs/03-V2-SCALE-EXPERIMENTS-V2.md)已写入 50k 训练源、数据泄漏防控、模型与训练框架 SHA、强空间/随机/学习前缀、三态 KV、双专训、跨规模与端到端账本。P 两张卡 23 小时规划、24 小时硬停；五臂估计 17–24 GPU·h 学生训练，两卡预留 46 GPU·h。S-core 为 24 个完整训练；S-wide 为 58 次任务、约 54 个完整臂的曝光量。W4 发现如果整层激活重算，4NT 的冻结基座公式过低；按 f=0.5 将 S 公式修订为 (4+2f)NT 加视觉/注意力占位量。复算得到 core 354–631 A100 GPU·h，wide 886–1,562 A100 GPU·h 或 443–781 H100 GPU·h。引用本表需保留设备吞吐假设与额外比较的费用边界。

**定向复议维持暂缓。** 完整发表级矩阵可能超过数百 GPU·h。优先保住 7B 同训练原生降像素、局部空间/Walsh、随机基、至少一个匹配的外部方法，再决定是否扩规模及做 RL。首选同宿主移植 EPIC；声称超过多个外部方法须逐项完成。若公平性、目标显存或慢臂吞吐不满足，停止增配。该决策只授权静态设计。

| 状态轴 | 当前证据 |
| --- | --- |
| Literature | `partial`，来源阅读范围与定位见 01/02，独立 A1 与 W3 已核关键主张。 |
| Code | 继承的 Qwen 提取/位置/DeepStack 核心路径与新增核读的参考 trainer 有具体 SHA/符号；新频谱、模板路由与物理 KV runner `unchecked`，协议命令 `unverified`。 |
| Resources | `requirements-listed`。资产元数据可见，SlideVQA gated，MP-DocVQA 需从原门户领取，50k 实体清单与评测机待核。 |
| Execution / latest | `not-run` / `n/a`。零次训练/推理，所有本项目工时和显存为 `estimate`。 |
| 模型分工 | 按任务书分工，W1 双路/A1/W3 查新/W4 用配置的 sol/high，方法、红队和终审用 astra/high 独立角色；主进程统一写盘，运行接口没有提供可再核的主进程型号/档位。 |

[两页导读](../../literature/READABLE-GUIDE-V2.md)已在成稿后接受独立 A4 实质与结构终审。

### A4 终审核验与恢复点

| 初稿问题 | 修订与复检结果 |
| --- | --- |
| 优化 Walsh、随机基和空间精读只有名称 | 补入非幂矩形的 FWHT 零扩与 sequency 顺序、窗口/整页分账、稳定二叉 Haar 和格点读取、学习查询截断与相同曝光。A4 从磁盘复核，`verified`。 |
| 读出分差容易被误解成对任意位置或答案的保证 | 导读只在领先者对**全部合法竞争位置**严格分开时认证完整模板排序。空间同列见证的交换页通常含高频，明确未证明 Fourier 同预算也能认证交换页。独立复核，`verified`。 |
| 两个任选成功终点的显著性、外部蒸馏配方过宽 | 封存的两个成功路径分别用 Bonferroni 单侧 97.5% 界；EPIC 移植指定 TCD＋DART、§3.3 Eqs.4–8 与 λ=.7，LCD 和原作者结果另列。A4 回读原文与定稿，`verified`。 |
| 筹备成本可能漏算激活重算、重复种子或专训 | A4 独立回算 core 353.840–630.144、wide 885.847–1561.355 A100 GPU·h，H100 替代假设为 442.923–780.677 GPU·h；对外用近似整点数。完整外部移植与 RL 另计。估算口径 `verified`，真实性能 `not-run`。 |

**Phase 0–4 已完成，A4 终审及修后复检通过。最终处置为暂缓主训练。** 两页导读经 Pandoc→MuPDF 用 A4 规格实排为两页，25 处本地链接可解析；V1 六份文件和 V2 输入计划的 SHA-256 与开工时逐一一致。输出为本目录五份增量 Markdown。下一恢复点是获单独执行授权后，先构建可去重数据清单与候选 runner、测 P0 全读模板和最强空间对照；当前没有 GPU 作业或后续实验在运行。
