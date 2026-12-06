# 路线 4 · V2 增量记录

2026-12-01｜已授权 Phase 0–4 连续执行。范围为 Tier 1 文献与方法、Tier 2 资产与协议。执行里程碑 `not-run`，最近运行 `n/a`。按本次目标统一使用 **-V2.md 后缀**；任务书表内编号放在文件开头，避免生成两套同义档案。读取 [V1 记录](STATUS-V1.md)、[裁决](../../literature/02-METHODS-AND-VERDICT.md)、[导读](../../literature/READABLE-GUIDE.md)，继承 [V1 来源台账](../../literature/01-LANDSCAPE-AND-PRIMITIVES.md)。

## Phase 0 · 留下什么、开放什么

V1 最终 M2 的 V=2.75，P=2。小块 Haar 的三个有符号对比可用全块与三个位置对均值重写，128 项静态代数检查均相等。主干稠密、只读历史 V 时，理想带宽节省上限为局部 37.5%；完整时间下界 1−0.375fa+b 依赖真实热点份额。该结论涉及资源投入价值，未实测全系统必然变慢。BAGEL 固定提交 `a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f` 的旧 KV 整拷贝与原生 TaylorSeer 也从 V1 直接继承。

**三项永久排除**：冻结单图 1K 的换基/早缩晚扩加缓存；UniLongGen 与 TaylorSeer 之后只省 V 访存；可由极小块位置均值逐项重写的伪频域新意。V1 已核的缓存/压缩方法与数字按来源继承，V2 仅深挖任务书指定的新增训练维度。V2 允许 4–8 张 80 GB 卡、数十至数百 GPU·h 的适配设计，开放共享接口、2K–4K、长视频及 10–50 轮历史写入。此处算力均为预算条件，不代表设备就绪。

| 快检线 | 首发窗口 2026-06-01 至 12-01，arXiv/会议入口定向词族 | 初判与影响（workspace-inference） |
| --- | --- | --- |
| 训练型统一表示 | unified image tokenizer / frequency / shared semantic reconstruction | 黄偏密。新首发 [UniAR](https://arxiv.org/abs/2606.18249)、[SPAR](https://arxiv.org/abs/2606.23041)、[UniSpace](https://arxiv.org/abs/2608.08676) 均触及统一表征或双端接口。已有共享编码器须作正面对照。 |
| 超高分训练流 | 4K / high resolution diffusion transformer / wavelet flow matching / training | 黄偏密。[WaiT](https://arxiv.org/abs/2607.28760) 直接触及低高频训练，[Qwen-Image-HD](https://arxiv.org/abs/2611.32736) 直接触及 4K 训练与分块加速。低高频分工和 4K 本身都需另找方法差异。 |
| 长视频频域主干 | video diffusion / 3D wavelet / frequency sparse latent tokens / temporal flow | 黄。[SpecLoR](https://arxiv.org/abs/2606.11969) 属频谱修正，[HyperVAttention](https://arxiv.org/abs/2607.03012) 属稀疏注意力；两者初筛均不计作训练型紧凑谱序列的完整命中。补查 tokenizer、潜帧率、因子化运动流等异名。 |

上述是带名称的初筛，不以摘要作实证，不把检出下限当作完整领域计数。Phase 1 的全文复核更新见下。

## Phase 1 · 增量事实审核

[增量版图](../../literature/01-DELTA-LANDSCAPE-V2.md) 完成。近期视频通用稀疏注意力经 VSA2 的 720p 实测改为高拥挤度；“运动条件决定主干采样自由度”另做候选专查。S1 有 UniFlow、SIT/SpectralAR；S2 有 Scale-DiT、ResDiT、Qwen-HD；S4 已有回滚训练与按需历史检索。均保留既有机制与实验证据的边界。

| 原判断 / 来源 | 核查后的限定与对架构的影响 | 状态 |
| --- | --- | --- |
| DFM 主要是拉普拉斯分解 | 附录 F 已比较块 DCT、频域直输与阶段 LoRA，回到空间域、提高 rank 才改善。剔除“换 DCT 再加轻 LoRA”为单独贡献。 | 已回读、verified |
| Qwen-HD 139 s 与 VSA2 4.62× | 分别拆开串行/wavefront 训练；将视频 720p 实验 7 与 480p RL 实验分开。 | 已回读、verified |
| UniTok 的双端数字；SwD 时间 | 区分随机与 CLIP 初始化；SwD 附录 G 的 batch 8 摊销时间独列。 | 已回读、verified |
| WF-VAE、DC-AE、DFM 和 Scale-DiT 的速度 | 对应 codec、单 step、训练收敛、latent-only，均独立于完整采样。 | 已回读、verified |
| 个别任务书名称 | 初查未定位 VideoDiffCR 正文，后经作者目录与 ICML F2S 官方海报索引对上五页论文；表 1 单列因果流式速度。 | verified |

## Phase 2–3 · 方法设计与专项查新

首轮选定 S3 的运动对齐外观，候选、完整近邻及反例见[方法档案](../../literature/02-SCALE-METHODS-AND-VERDICT-V2.md)。实际默认五秒为 27,280 个视觉槽；十秒 53,680 槽属压力测试。公开对手 GRACE 在同模型设置报告整段成片时间，成为判断前沿上限的首要工程参照。方法的两倍情景是符号算账，硬件资源状态 requirements-listed，宿主模型卡 docs-browsed，执行 not-run、latest n/a。仅复核有限和恒等式，未对任何 checkpoint 或视频做推理。

文件名映射：任务书表中的 01-V2-DELTA-LANDSCAPE 对应 [01-DELTA-LANDSCAPE-V2.md](../../literature/01-DELTA-LANDSCAPE-V2.md)，02-V2-SCALE-METHODS-AND-VERDICT 对应 [02-SCALE-METHODS-AND-VERDICT-V2.md](../../literature/02-SCALE-METHODS-AND-VERDICT-V2.md)。依全局约束统一以 -V2.md 结尾。


## Phase 4 · 两级静态核查与复议

[两级规模实验设计](../../designs/03-SCALE-EXPERIMENTS-V2.md) 和[两页决策导读](../../literature/READABLE-GUIDE-V2.md) 已形成。最终路线 **暂缓**，N/S/P/C=3/4/3/3，V=3.30，T=2。初判允许 W4 后，W4 核出 5B 入口为冻结稠密推理，原预算仅覆盖两臂，正式送回同一裁决者。其复议保留条件 L3、将 T 从 3 下调至 2。该版本已固定单独的 1.3B 预演工作点，仍待测量每请求的真实预演时间、域偏移和适配训练显存。无需消耗跨切口重构机会。

| 初稿判断 | 事实与处置 | 状态 |
| --- | --- | --- |
| 长序列目标在宿主五秒默认即可达 40k | 五秒 N=27,280，十秒 N=53,680 属外推；与真实生成配置分开。 | verified |
| 学到运动即可宣称频率独有 | 同轨迹、选集及核的空间实现逐项等价；把贡献缩至主干承担哪些难生成的外观分量，设等预算空间交叉对照。 | verified |
| 64–194 GPU·h 可支撑主实验 | 两臂含基础开支；四个主臂仅更新就需 89–267 GPU·h；稠密适配、教师代理与足量生成评测另外计费。 | verified |
| 预演需同提示高清采样作真值 | 未配对采样不能算逐像素误差；用同源降质训练，真实采样预演共用走盲评。 | verified |
| 资源状态 | 宿主公开推理与 VBench 入口 core-path-verified；研究训练链 blocked（待实现），资产 requirements-listed，实验 not-run，最新运行 n/a。 | 已复议 |

## 交付验收

导读采用两个明确分页的章节，以 A4 纸、10.5 pt 正文、约 16 mm 左右边距在内存排版，得到两页（每章一页）。五份增量 Markdown 的相对链接和表格列数已核对。开始与收尾比较了五份 V1 文件及 V2 输入计划的 SHA-256，六项一致。代理按计划通过相应角色配置派发；主进程实际运行模型 ID/推理档位在本会话未有可独立核验的回执。全程为 Tier 1–2。


**A4 独立终审完成，准予按“暂缓”发布。** 返修与复验覆盖四项实质问题：将运动限制为每帧固定不重叠块内的循环置换并验证全格双射；推理能量排序仅用预演估计，空间主对照固定为同尺度正交子空间；两支流的速度符号与 Wan 的 σ 调度一致；GRACE 一提示一视频与 VBench 标准五 seed 的口径分开。另补全了 36 项有限和的输入与归一化。独立重算误差约 2.0×10⁻¹⁵，与同量级的浮点舍入一致，复核时延情景为 2.178×/1.682×，两个序列长度正确。终审抽查 GRACE、Qwen-HD、VideoDiffCR 原表和固定 Wan/VBench 源码。以上均 verified；候选画质、峰值显存与端到端速度仍为 not-run。恢复点是静态协议中的受限先导条件，无待交付阶段。
