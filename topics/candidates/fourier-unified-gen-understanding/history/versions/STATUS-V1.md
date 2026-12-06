# 路线 4 执行记录

**当前恢复点：路线判定终止。** M1 淘汰后用完一次重构，M2 的 P=2，跳过 W4；独立终审已复核通过，全部交付已定稿。 [决策导读](../../literature/READABLE-GUIDE.md) · [方法与裁决](../../literature/02-METHODS-AND-VERDICT.md)

2026-12-01 · Tier 1 文献与方法、Tier 2 静态核查。任务书授权 Phase 0–4 连续执行。实验里程碑 `not-run`，最近运行 `n/a`。

## Phase 0 · 快检与种子

只读种子 [Fourier 导读](../../../../projects/fourier-backbone-landscape/literature/reading-guide.md) 的第一、二节提供单图理解侧参照。全图 DCT 的低频基函数具有全局支撑，截断后的表示只保留所选子空间。Fourier 和 Braco 的阅读与定位任务表现提示细节风险，不能直接外推到生成画质。种子中 WaveZip 的 LH/HL/HH 门控用于视频，TACT-KV 的逆变换用于缓存。两者均作跨场景线索（`secondary-relay`）。

检索窗口从 2026-06-01 至 2026-12-01，arXiv 与顶会入口，先按题名与摘要初筛，再按完整模型、操作对象与任务去重。记录的是检出的工作，未覆盖量未知。窄口径直接近邻要求同时命中宿主/任务和目标瓶颈，工程缓存与跨域原语另计。首发、正式发表与修订另行区分。

| 子赛道 | 快检词族 | 初判（workspace-inference） | 分流依据 |
| --- | --- | --- | --- |
| 4A | unified multimodal / understanding and generation / BAGEL / Janus / Show-o × token compression / visual token / Fourier / wavelet / progressive；另查 editing history KV | 黄 | UniCache 直接压 BAGEL 跨任务上下文。G²TR、UniCompress 也需核查，勿按不同版本重复计数。优先检查编辑历史与两路编码器。 |
| 4B | diffusion transformer / FLUX / visual generation × token reduction / pruning / compression × frequency / Fourier / DCT / wavelet；另查 resolution / merging / cache | 黄，高度重叠 | HiLo-Token、DaTMe、MrFlow 分别触及编辑频带、空间合并、渐进尺度。SpecKCast 是频域预测缓存对手。核对其完整机制比统计关键词数更能决定去留。 |

Phase 0 出口进入 Phase 1。两线都已检出强邻居，初筛尚不足以触发双线各超过八篇的自动红灯。
## Phase 1 · 证据核查与分流

以 arXiv **首次提交**计窗口的最小可复查命中集：4A 的跨任务缓存直接项为 [UniCache](https://arxiv.org/abs/2609.32831)；5 月首发的 [G²TR](https://arxiv.org/abs/2605.12309) 虽在窗口内修订并获 NeurIPS 收录，单列已有对手；[Edit-R2](https://arxiv.org/abs/2606.05950) 属历史条件训练，[ScanAR](https://arxiv.org/abs/2611.33761) 属生成解码并行，均不增加历史压缩计数。4B 有 [HiLo-Token](https://arxiv.org/abs/2606.13898)、[MrFlow](https://arxiv.org/abs/2607.01642)、[DaTMe](https://arxiv.org/abs/2610.22370) 三个不同家族直接项，另有 [SpecKCast](https://arxiv.org/abs/2610.26837) 的整步缓存与 [TileCache](https://arxiv.org/abs/2611.20246) 的跨轮激活缓存；[SPEED](https://arxiv.org/abs/2605.18736) 于 5 月首发，同样按一个已有工作计。两线均为黄灯；4B 的通用分辨率调度已被完整方法覆盖。这些计数仅对应列名和定义，不作为该领域发表总数。

独立 A1 回读确立了三条方向约束。频域外推、空间更新叠加缓存已有完整工作；30% 掩码分桶以外的 HiLo 总均值与倍数口径留在原文，采分桶；BAGEL 官方 NF4 演示只是 24 GB 值得静查的入口。对高保真优先考虑有源图/历史可回读的窄对象，允许架构阶段择定宿主，禁止据场景之新直接判 L3。
4B 在阶段一补入窗口内直接项 [AViTS](https://arxiv.org/abs/2608.17995)（8 月首发）：可逐名复核的四项为 HiLo-Token、MrFlow、DaTMe、AViTS。AViTS 表 4 已将空间调度与特征缓存同时用于图像，不能仅凭组件组合宣称首创。
### 已回查的纠错链

| 初始读法 | 一手定位 | 修订与状态 |
| --- | --- | --- |
| UniLongGen 的 K=4 等于只留四幅 | v1 §5.3 式 3，图 12 | 首轮锚点与 Top-K 取并集。最大倍数只覆盖无 CFG 的 flow 各步；原文回查，verified。 |
| HiLo 的总平均时间直接推出其总倍数 | v4 §3.3、表 1 | 总平均与标称整体倍数的聚合方式未交代清楚，保留原文分桶结果，verified；整体汇总方法未定。 |
| MrFlow 同一 FLUX 档只有一个 DPG 值 | v1 pp.8–9 表 1、2 | 两表分别为 81.65、81.08，原文冲突保留。数值 verified，冲突成因 open-disagreement。 |
| FreqEdit 缓存源图的高频像素 | 正式版 PDF p.4 §3.2、p.6 §4.1、p.8 表 1 | 注入对象为当前轮参考速度场的小波高频。协议按前 30% 去噪步记，verified。 |
| 单纯叠加频率和缓存尚待验证 | DDiT 表 1–2、AViTS 表 4、SpecKCast §5、FreqCa 表 3 | 既有明确图像组合行，也有频域预测的完整对手，现分别记录，verified。 |
| 有低显存演示即可沿用跨轮缓存 | BAGEL 固定提交的 inferencer.py | 每次普通交错入口会建新上下文，需保留自身会话，并保留原有 CFG 语义。官方 NF4 适用区间只作入口。静态代码 verified，运行 not-run。[源文件](https://github.com/ByteDance-Seed/Bagel/blob/a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f/inferencer.py) |

Phase 2 聚焦 4A。仅保留 BAGEL 所选历史图中的逐块粗读与精确回读候选，以固定历史的 log 配分和输出两项约束跨位置／去噪步复用。完整近邻的增量查重、独立裁决随后进行。
## Phase 3–4 · 入选护栏与终审

原候选的粗细回读可被均值与原件完全复现，有限漂移证书是通用缓存差异；Scope Fail。重构 1/1 改为完整 K 配分、方向选择性读取 V，分别复查 TACT-KV、ReadKV、SANTA、BLASST、BSFA、SparQ。确定性方向读取通过 Stage A（L3），Stage B 因 P=2 未达到 3，V=2.75，T=3，R=3 作备注。结局 B，W4 / 03 按计划跳过。24 GB 对该候选的墙钟、峰值显存和质量均未验证。

**角色执行**：两路 W1、独立 A1、两次增量查重使用配置为 gpt-6.2-sol / high 的 explore；W2、独立 W3 裁决及 A4 采用配置为 gpt-6.2-astra / high 的 deep-review。同一时刻最多两名子代理，所有文件由主进程写入。主进程由当前 Codex 会话承载，运行界面未向其公开可核验的精确模型名与推理档，无法独立确认主进程是否匹配任务书指定的 Astra/high。只读访问两处参考库，专题原任务书保留。
**A4 实质修订**。原判把“至多一次方向二分”的对手当作最强空间基线，导致将 u=2 时的 8→7 向量误作普适收益。终审核得四个等宽空间均值便可重写全部子带：DC=2μ、cⱼ=2(mⱼ−μ)，任意子集均与 Haar 同读量。已用有理数对 16 个四元组、每组 8 个细带子集做恒等式交叉检查（128 项，静态代数检验）。独立 W3 复议确认 L3 只授予动态方向读取规则，其空间等价实现共享该贡献；P=2，原路线终止。已删除把 u=2 当作重开条件的说法。ReadKV 表 12 已修正为同一 fixture 的 warm/cache-evicted 两种状态，§5.1 表 4 的 Graph replay 延迟另列；BAGEL 原生 TaylorSeer 纳入工程对手。方法与导读返修后由 A4 回读落盘文件复核，状态 verified。最终验收核对导读与正文评分、1.60× 局部上限、空间等价、代码路径、原文数值口径、四份交付与本地链接，符合结局 B。原文 MrFlow 两表的差异继续保留，不影响路线裁决。
