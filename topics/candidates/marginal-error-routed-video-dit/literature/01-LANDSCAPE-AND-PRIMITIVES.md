# 有限的高清计算该给哪一块视频？

## 先读这四条

1. **原生视频生成已经会选区。** MPEG-Diffusion 用生成中的低清特征选择高清主体，HetA 按当前去噪难度选择全局注意力查询。把现有方法统称为「依光流或能量分配」会漏掉本题最重要的对手。[MPEG-Diffusion §4.3](https://arxiv.org/html/2611.12069v1) · [HetA §3.2](https://arxiv.org/html/2609.31050v2)
2. **短序列与保留原坐标已有可行的实例。** SkipSR 在视频超分时只让困难块通过昂贵 DiT，简单区直接取上采样结果。它给出了一个可以正面比较的选择标准，即廉价分支的绝对恢复误差。把同一机制迁移到从文本生成视频，还要支付生成低清输入、跨 VAE 转换和结构偏航的成本。[SkipSR §§3–5](https://arxiv.org/html/2510.08799v1)
3. **两臂误差之差有直接先例。** 分类级联已推导最优转交规则，超分已在块级学习增量收益，视频流系统已考虑一个锚点对其他位置的影响。研究机会集中在实际生成的草稿上，和一个局部头配合时，哪些跨时空错误可由有限的全局槽修复。[级联 §3.2、§4.2](https://proceedings.neurips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf) · [Palantír §§5–6](https://www.cs.cmu.edu/~jingaox/assets/pdf/papers/mmsys25_palantir.pdf)
4. **局部头的失败图只回答第一层问题。** 一个已经消失的字，局部和全局也许都猜不回来。比较全局计算的用途，要在同一草稿、同一噪声、相同槽数下移动锚点，读取整段输出损失的变化。另一种真正的竞争解释是主体显著性已足以挑中这些位置。此为本课题的 `workspace-inference`。

检索截止 2026-12-01。下表 `primary-paper` 只适用于相应正文的机制和数字，新增正文核查跨至台北时间 2026-12-02，查新日期窗口截至前一日。阅读状态均为 `partial`，限定在所列章节。继承项另标出处。文中时间是对应论文的工作点。课题实测记录为空。HTML 用固定版本与章节定位。

## 视频生成、超分与适配

| 工作与固定定位 | 选择对象、部署信号与付费路径 | 直接证据与比较边界 |
| --- | --- | --- |
| MPEG-Diffusion: Mixed-Resolution Video Generation，2026 预印本 v1，§§4.2–5.3、表 1、附 G | 低清先去噪，按主语标签学习高清区域，双分辨率 K/V 和轻量混合器处理边界。附 G 的替代头回归低清预测上采样与真实高清的 LPIPS，推理时逐帧选预测误差最高的 25%。 | Wan2.1-14B、720p、81 帧、单 B200，37% **跨步** token 预算的去噪 3.3×。DiT 适配 64 B200、1,250 步，另训区域头与解码模块。这里没有训练经过时长。图 10 的文字示例来自单图 FLUX；不能转作视频 OCR 得分。[正文与表 1](https://arxiv.org/html/2611.12069v1) |
| Where Compute Matters: Heterogeneous Attention for Efficient Video Diffusion（HetA），2026 预印本 **v2**，§§3.2、5.4–5.5、附 F.1 表 19 | 不确定性路由器令部分查询访问全局 K/V，其他查询走局部注意力；FFN 保留全部位置。以蒸馏残差训打分器，并用固定权重、噪声和文本的全局/局部双跑检查排序。 | 持出队列上排序相关 .359；18.25% 位置覆盖 23.60% 的平方输出差。输出差是模型行为差异，若要量化任务质量改进仍需逐样本打分。5B 去噪 9.52→8.15 s，与另列约 31 s 的平铺 VAE 释放的整机影响相距很大。[v2 正文](https://arxiv.org/html/2609.31050v2) |
| SkipSR: Faster Super Resolution with Token Skipping，arXiv 2510.08799v1，§§3–5、表 2、图 5 | 从已有低清视频训练四层 3D 卷积预测简单块。跳过块用便宜上采样，其余块贯穿超分 DiT，保留原始 RoPE/窗口位置，再合并解码。GT 对下采样再上采样的块 MSE 作训练标签。 | AIGC30 上跳过 39.6%，同表 6.41→3.85 s/步；VideoLQ 跳过 27.7%，6.41→4.47 s/步。接受生成视频作为输入仍只计超分边界。40×A100-80GB 是训练配置，乘卡数所需经过时间待核。[正文](https://arxiv.org/html/2510.08799v1) |
| Draft Forcing: Target-guided Speculative Drafting and Learned Verifier for Autoregressive Video Generation，2026 预印本 v1，PDF pp.4–6，§§3–4、附 E.3 | 自回归视频按 chunk 选择草稿或目标再生成。沿策略自己的历史采集双模型输出，以逐帧相对 RMSE 校准核验器，累计漂移触发目标刷新。 | 在 14B Self-Forcing 上，默认档 1.63× DiT、1.57× 整机。后者含文本、草稿、核验、回退、KV、同步 VAE 和 RGB 回 CPU。训练 22.5k 草稿更新和 700 次核验器更新。该工作处理整段时序决策，提供真实预演计费的参照。[正文](https://arxiv.org/pdf/2611.30328v1#page=4) |

## 边际路由与局部重建原语

| 一手来源 | 已实现的机制 | 移入本题需要解决什么 |
| --- | --- | --- |
| When Does Confidence-Based Cascade Deferral Suffice?，NeurIPS 2023，§3.2 式 3、§4.1 引理 4.1、§4.2 表 1 | 对两个分类器，比较条件期望损失差与增量成本，学习两模型的正确性差。若排序一致，便宜模型的置信度已足够。 | 本题最强简单替代是能随局部头更新的绝对误差打分器。两张图换了排名，本身不能证明双臂差值带来额外价值。[会议正文](https://proceedings.neurips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf) |
| Adaptive Patch Exiting for Scalable Single Image Super-Resolution，ECCV 2022，PDF p.6 | 以相邻出口 PSNR 增量监督单图 patch 的早退。 | 已占据「按图块的额外质量收益分配计算」。缺少视频生成时对整段关系与不可恢复错误的建模。[作者正文](https://lu-m13.github.io/data/eccv2022_ape_paper.pdf#page=6) |
| Palantír: Towards Efficient Super Resolution for Ultra-high-definition Live Streaming，ACM MMSys 2025，§§5–6.2、表 3 | 从已编码低清视频建块依赖 DAG，估计不同锚点集合的误差传播，贪心选择有益锚块。 | 「锚点成组定价、跨帧传播」也有先例。生成预演的语义偏差与潜空间去噪所致的双向交互，超出编解码运动依赖提供的信息。[会议版](https://www.cs.cmu.edu/~jingaox/assets/pdf/papers/mmsys25_palantir.pdf) |
| SkipVSR，ACM MM 2024，作者投稿版 PDF pp.5–8 §4.3 表 5、式 14–17 | 视频 patch 在恢复网内选择执行或跳层，以两支中间特征差监督，比较中间/最终 PSNR 或特征差。 | 是直接的视频块级两路径先例。贡献若只剩「换误差标签、画反转图」，难以支撑独立方法。[投稿正文](https://openreview.net/pdf/618c975ebea80f7bdaac9a591066a7ddf80f5cf7.pdf#page=7) · [正式发表记录](https://doi.org/10.1145/3664647.3681637) |
| RelayVSR: Large–Small Model Collaboration for Efficient Real-World Video Super-Resolution，2026 预印本 v1，§§3.1–3.3、4.1–4.3，附 B 表 5–7 | Wan2.2-5B 定期生成关键帧 latent，31.9M 的双记忆 Transformer 用低清视频和参考补全。固定轻头、用最终成片奖励训练大模型。10 层、宽 512，视频窗口 2×24×24 token。 | 本题最强架构近邻。§4 的轻头用 16 GPU、60k 更新及 16 帧高清裁片；不能凭参数量推出 2–12 卡时训练到同质量。固定间隔整帧参考仍留下可测试的空间块分配问题。[固定版](https://arxiv.org/html/2609.37850v1) |
| RVRT: Recurrent Video Restoration Transformer，NeurIPS 2022，PDF pp.4–8 §3.2、§4.1、表 6 | 短时窗配流引导可变形注意力。10.8M 的超分模型用两帧 clip、8×8 空间窗，局部对齐有九个候选点。 | 给两头对照提供具体操作。两臂对齐参数、训练曝光和感受野，强头另计流估计、采样与缓存。[正式版](https://proceedings.neurips.cc/paper_files/paper/2022/file/02687e7b22abc64e651be8da74ec610e-Paper-Conference.pdf#page=6) |
| Faster Cascades via Speculative Decoding，ICLR 2025，PDF pp.6–7 §4.3 式 7–10 | 小模型起草、大模型并行评分，把条件损失差与回滚的期望成本相比较。 | 迁移的是决策原则。连续视频并没有论文所用的离散验收分布，回退时应直接计入重做代价。[会议版](https://proceedings.iclr.cc/paper_files/paper/2025/file/6f43166f50f26e8d8f3edc5545b0749f-Paper-Conference.pdf#page=6) |
| LiteVSR，ICML 2026，arXiv:2606.09250v1，表 5–6、附 D 图 7 | 冻结 DiT，双支时序调制对齐，两种投影配方训练参数 634M / 363M。论文报告约 12 A100·h，附录展示重建出视觉合理的错误文字。 | 冻结主干在相邻任务有低卡时工作点。两支都需经 DiT，任务有退化配对视频。文字错例支持设置专项评测，不能外推到所有 T2V 对手。[正文](https://arxiv.org/pdf/2606.09250v1#page=13) · [会议记录](https://proceedings.mlr.press/v306/cao26n.html) |
| TRaM-VSR，2026 预印本 v1，PDF pp.5–8，§§4.1–4.4 | 用输出扰动选压缩层段，运行时用文本相似度与时间曲率挑 token，离开层段时恢复。 | 提供复合显著性基准，改进必须超过单光流和复合信号两类廉价基线。[原文](https://arxiv.org/pdf/2607.22231v1#page=5) |

## 从路 4 V2 继承的系统对照

以下复用[既有长视频台账](../../fourier-unified-gen-understanding/literature/01-DELTA-LANDSCAPE-V2.md)及[方法裁决](../../fourier-unified-gen-understanding/literature/02-SCALE-METHODS-AND-VERDICT-V2.md)，仅补查影响本题的计时、训练和指标。未给时长的配置保留卡数与步数；全文没有专项量化证据处，不能据此判对手在该类视频失败。

| 对手 | 训练与实现 | 计时与质量适用范围 |
| --- | --- | --- |
| GRACE，2026 预印本 v1，§5.3 表 2、附 C 与 G.1 | 改 AE 并适配 Wan2.1-14B。AE 6.9、解码器 1.6、DiT 30 H200 GPU-days，每任务 38.5 H200 卡日，折合 924 H200·h（单位换算）。 | 单 A100、480×832×81，50 步、100 次前向。T2V 851.5→75.8 s、VBench 83.93→85.81；I2V 863.2→77.7 s。附 C.2 计条件编码、去噪、VAE 解码，排除加载、文本编码和写 MP4。两列分别对应 T2V 和 I2V。附 J 承认招牌文字及远脸有损。D.1 的多物体 79.50→85.67，空间关系 78.94→91.16，具体交互事件与遮挡后身份需另测。[表 2、附录](https://arxiv.org/html/2610.10524v1) |
| VSA2，2026 预印本 v1，§§2–3 表 2 | 以稠密模型继续训练稀疏路由，ThunderKittens/CuTe 专用核；720p 行与另列的 480p RL 行区分。训练总卡时未知。 | 实验 7，720p、10 秒、约 220k 槽。95% 指含路由的注意力计算稀疏度。H800 上注意力核 8.9×（不含 QKV 投影）、作者报告流水线 4.62×，未逐项交代文本、VAE 和后处理。人工维度并非全胜。[原文](https://arxiv.org/html/2609.32882v1) |
| Veda，ICML 2026，v1，§§4.3、5、附 C | 先冻结主干训练路由器 1,000 步，再全参适配；定制稀疏核及蒸馏。阶段二和总 GPU·h 未核得。 | 表 1 中 Wan2.1-1.3B、480p×81 为 58.5→37.6 s，美学 .629→.543；720p 图 8 是单层计时。[正文](https://arxiv.org/html/2605.30325v1) · [会议](https://proceedings.mlr.press/v306/han26y.html) |
| SANA-Video，ICLR 2026 正式版，PDF p.1 图 1、p.7 表 2、p.8 §4.1、pp.17–18 附 C | 深压缩 VAE 与高效主干；原文 64 H100、约 12 天对应约 18,432 H100·h（estimate）。 | 720×1280×81，H100，36 s / VBench 84.05。对照的 116 s / 83.28 为跨架构行。文本、VAE 和落盘是否进入各行计时未拆。训练新系统和轻适配属不同成本范围。[正式版](https://proceedings.iclr.cc/paper_files/paper/2026/file/41b93c59da0d0f835907fd661d419db2-Paper-Conference.pdf#page=7) |
| Scale-DiT，arXiv:2510.16325v1，§4.1 表 3 | FLUX 图像，rank-16 LoRA、低分全局引导、局部窗、定制 kernel，2×A6000 Ada 训练 20k 步，总卡时待核。 | 65,536 槽 871→395 s，仅 4K 图像 latent 生成。此行提供实现近邻，不能当视频实绩。[正文](https://arxiv.org/html/2510.16325v1) |
| VideoDiffCR，ICML 2026 F2S 工作坊，PDF pp.2–4 §§3–4 表 1–2 | Self Forcing / Wan2.1-1.3B，DMD 20k 更新，训练卡时未知；逐块剪枝、每层还原再写 KV。 | 480×832、16 fps、单 H100，4 步/每 chunk 3 latent 帧；1.29→0.67 s 为流式延迟。30% 行总分 82.31→81.32，不能外推整段 720p 请求。[工作坊版](https://icml2026-f2s-workshop.github.io/F2S_papers/poster/31_VideoDiffCR_Content_Aware_A.pdf#page=3) |
| Pyramid Flow，ICLR 2025，2410.05954v2，§§3–4 表 1 | 多空间尺度与因果时间金字塔；训练 20.7k A100·h。 | 较早帧压到更低空间分辨率。作为分级生成对手，应对齐时长、常规质量、同一录像中的小字与遮挡指标。[固定版](https://arxiv.org/html/2410.05954v2) |

HEART（HASTE 的 v2），§§4.3–5 表 2，以逐头改变单一阈值带来的速度场偏差选校准参数。A800、720p、81 帧、50 步的 740→401 s 是去噪时间。此证据直接反驳「误差从未用于视频计算分配」。WF-VAE、LC-VAE、DFM、FreqFormer、WaiT 和 TeaCache/TaylorSeer 的已有事实与版本沿用路 4；本题只将缓存作为系统叠加对照。[HEART 原文](https://arxiv.org/pdf/2605.14513v2#page=6) · [继承台账](../../fourier-unified-gen-understanding/literature/01-DELTA-LANDSCAPE-V2.md)

## 路线裁决时追加的近邻

- **ForcingBooster: Adaptive Patch-wise Denoising for Fast Autoregressive Video Diffusion**，2026 预印本 v1，§§3.3–4.4，表 1、3。用冻结生成器自己的完整轨迹估计提前结束的 patch 偏差，逐块决定是否继续去噪，已退出块仍供 K/V。表 3 保持每帧退出步数分布、只打乱位置，随机 79.03 / 8.60 s，学习分配 81.54 / 8.53 s。相同预算下改变位置有效已有实证；本题需要证明何种最终错误能被换位的全局锚修正。[固定版](https://arxiv.org/html/2610.12625v1)
- **ACV-Gate**，2026 预印本 v1，§§III–IV、VI。生成式图像通信系统在相同剩余包预算和接收端下给动作作终局反事实估价，训练读取已选集合的学生排序器，并可选择性付费精评。监督目标、集合依赖和代理部署在这里均有先例。对象为已知源图的传输与重建，不能把单篇直接判成覆盖文生视频全流程。[固定版](https://arxiv.org/html/2609.30756v1)
- **Self-Correcting Text-to-Video Generation with Misalignment Detection and Localized Refinement（VideoRepair）**，ACL Findings 2026 正式版，PDF pp.2–5 图 2、§§2.1–2.3，p.16 表 10。生成初片后以提示事实检测失配，保留正确实体、跟踪掩码、重采样其余区。81 帧 Wan2.1 原生 143.1 s，单候选修复 336.1 s。真实草稿上的语义纠正已有直接演示，固定短序列能否付得起则需本题单独核验。[正式版](https://aclanthology.org/2026.findings-acl.1817.pdf#page=16)

ACV-Gate 的预算为序列化比特上限，替换首动作后续集合可变；VI.A 的同接收器试验中，0.20 bpp 下即时与终局规则选出同一动作的图像仅 23%。这为「看最终输出」提供直接的跨领域先例。SkipSR 的归档锚为预印本固定版；SkipVSR 的方法页码来自署名会议记录对应的匿名投稿版，版本差异未作逐式核对。对手代码与权重未统称可复现，除实验协议明确固定的宿主路径外均为 `unchecked`。[ACV-Gate §VI.A](https://arxiv.org/html/2609.30756v1)
