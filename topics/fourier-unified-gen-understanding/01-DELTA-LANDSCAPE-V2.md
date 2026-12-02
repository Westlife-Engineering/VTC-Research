# Scaling 增量版图

## 结论先读

- **共享视觉接口**已有模型将同一个表征用于理解和重建，还有方法保留预训练语义 ViT、只改像素入口。想证明共享桥优于双编码器，应把理解、生成、图像编辑、细字和真实调用次数放到同一个工作点上。
- **4K 生成**已有端到端可比的正面对手。Qwen-Image-HD 会用粗画布和高清边界条件逐块生成。在同四卡配置，把整图 SFT 的 180 秒降到 139 秒；仅以“全局粗、局部细”为新意过不了查新。
- **长视频**必须区分 codec 编解码、DiT 全部层的 token 数以及整段视频延迟。WaiT 已训练时空子带分阶段进入生成，其视频实验规模远低于 720p 长片段。新方案要说明缺失频率的取样来源，以及何时恢复全序列。
- **长编辑**要处理被后续操作覆盖、又被用户明确点名的中间状态。AnchorEdit 保留首图与近邻帧，是“长链保持初始身份”的强对照；测试还要有换字、反复遮挡和恢复中间版本。

以下各文按固定版本或正式版正文局部精读（Literature `partial`，非摘要数字）。公开论文的数据标 `primary-paper`，跨文献判断为 `workspace-inference`。V1 的低成本免训方法只在协议中作已核对照。未另注时 Code/Resources `unchecked`，Execution `not-run`，最新运行 `n/a`。核查日期 2026-12-01。

主台账的 25 个研究对象是 WaiT、Qwen-Image-HD、LWD、UniSpace、UniAR、AnchorEdit、长链统一生成、VSA2、Veda、SANA-Video、FreqFlow、UniFlow、UniTok、SemHiTok、Ming-UniVision、受控 tokenizer 研究、FreqFormer、DFM、Pyramid Flow、WF-VAE、DC-AE、Diffusion-4K、SpectralAR、SIT、Show-o2。其余具名工作列为补充索引或特定争点的审核对。原语表含 10 项（含 REPA 与 FMVR）。HTML 定位按固定版节、表、图，会议 PDF 按 PDF 页。

## 训练型主干与接口

| 论文与定位 | 改动、实证与边界（primary-paper） |
| --- | --- |
| WaiT，arXiv:2607.28760v1，§3.3、表 1/5 | 训练时对图像或视频分带，早段只处理粗信号，晚段 IDWT 后联合去噪。K600 128²、5 帧条件预测 16 帧，WaiT-XL 与 JiT 的 FVD 0.84/0.89、计算量 111,000/158,000 GFLOPs。该表没有目标长视频的实测时延。[全文](https://arxiv.org/html/2607.28760v1) |
| Qwen-Image-HD，arXiv:2611.32736v1，§§3.2、3.5、4.1–4.5，表 1/4 | 训练全 Transformer，冻结文本与 VAE；粗画布、高清边界、wavefront 调度。报告 20k 步/966 GPU·h 对整图 6k/4426 GPU·h，曝光与更新步数不同。4096² 同四卡 139 对 180 s，约 1.29×；串行训练的模型换 wavefront 推理，Q-Judger 58.52 对整图 58.27；专门 wavefront 训练的配置同为 139 s、58.26。串行推理质量 59.44 另计。含准备、采样、通信、历史更新及解码。[全文](https://arxiv.org/html/2611.32736v1) |
| LWD，arXiv:2506.00433v4，§§3.1–3.3 | 高频能量图和时间掩码用于流匹配损失，另适配 VAE 的跨尺度一致性。2K–4K 推理的原 Transformer 序列长度未因训练掩码缩短。频带损失是训练对照，不能独自支持部署加速。[全文](https://arxiv.org/html/2506.00433v4) |
| UniSpace，arXiv:2608.08676v1，§3、图 1 | 同一冻结 ViT 配语义／重建两种 patch 入口。相同重建探针下，替换 patch embedding 的随机投影对照使末层 PSNR 提高 3.70 dB。证明细节损失可能早在输入处产生；双端质量、两种模式实际前向次数要分别核算。[全文](https://arxiv.org/html/2608.08676v1) |
| UniAR，arXiv:2606.18249v1，§3、表 1 | 以共享离散视觉 tokenizer 形成统一上下文与生成词表，论文对 GenEval 主表标出提示改写和转引行。仅有共用 token 语法已是既有做法。[全文](https://arxiv.org/html/2606.18249v1) |
| AnchorEdit，arXiv:2606.11751v2，PDF pp.6–9 §3.3 式 9，图 4/6、表 4 | Wan2.1-T2V-14B 上因果编辑，初始图永久 sink、近期滑窗和固定间隔 RoPE，自滚动训练，另有四步一致性与 DMD。表 4 区分超过八轮子集；十轮图例就连续保真提供示例。旧的中间版本不一定还在窗口。约百万视频派生轨迹及 20 万内部编辑的曝光量限制同算力复现。[全文](https://arxiv.org/pdf/2606.11751v2#page=6) |
| Scaling Unified Multimodal Models to Long-Horizon Interleaved Generation，arXiv:2610.17080v1，评测附录 | 长链评估对“记得早先生成而文字未指明的细节”和“重复最近帧”分别计分。Long+Ext 的远程场景回访至少间隔 8 次生成。适合作历史归因的指标模板；其图像序列任务和定点回滚编辑分开结算。[全文](https://arxiv.org/html/2610.17080v1) |

### 更强的长视频工程线

| 对手 | 同表可复核的边界 |
| --- | --- |
| VSA2，arXiv:2609.32882v1，§§3–4 表 2 | 微调稀疏路由并使用专用 kernel。720p、95% 稀疏，作者报告注意力 8.9×、完整流水线 4.62×；人工五维比较有正有负。表 2 的 4.62× 属于 720p 实验 7，另列的 480p 实验 5/6 才标记 RL。紧凑谱序列要在相近画质下直接与这一实现比较。[正文](https://arxiv.org/html/2609.32882v1) |
| Veda，ICML 2026，arXiv:2605.30325v1 §5 表 1、图 8 | 先冻结训练路由 1,000 步，再作全参稀疏适配。480p/81 帧，Waver-1B 69.3→31.9 s，Wan2.1-1.3B 58.5→37.6 s，后者美学 .629→.543。720p 的部分倍数只测一层，不能写成整段视频。[会议](https://proceedings.mlr.press/v306/han26y.html) · [全文](https://arxiv.org/html/2605.30325v1) |
| SANA-Video，ICLR 2026，arXiv:2509.24695v1 §4 表 2 | DCAE-V 与线性递归注意力。H100、720×1280×81，36 s / VBench 84.05。本文引用的跨架构 Wan2.2-5B 行为 116 s / 83.28；两行训练和模型不同。64 H100 约 12 天，折算约 18,432 H100·h（estimate），只做系统竞争线。[正文](https://arxiv.org/html/2509.24695v1) |
| FreqFlow，arXiv:2604.15521v1，表 1、图 4 | 训练频率分支的高低频速度、以其引导空间分支。低/高频误差从 SiT 的 .08/.69 降到 .06/.48；没有从这个指标推出 4K 的端到端收益。同名时间序列预测论文排除。[正文](https://arxiv.org/html/2604.15521v1) |

## 后训练、蒸馏与跨方向原语

| 证据 | 可迁移的做法与竞争口径 |
| --- | --- |
| HiLo-Token v4 §3.1；Edit-R2 v2 附录 A 表 3 | V1 计时直接继承。补核训练：前者用 407,630 内部图像-掩码对，在 4 节点×8 A100 上 SFT，再做 8 步 DMD+GAN；后者在 BAGEL 双专家注意力/MLP 上用 LoRA r64、α128，24 H200 含奖赏模型，训练 K=3 轮，训练/评测去噪 15/50 步。它们是训练型系统强对手，只有重新配平后才作同算力归因。[HiLo](https://arxiv.org/html/2606.13898v4) · [Edit-R2](https://arxiv.org/html/2606.05950v2) |
| TailSteer，arXiv:2611.06741v1，§§3–4 | 对多种编辑宿主以 11,947 候选源图、batch 16、2,000 更新、8 H100 后训练，推理沿用原采样。第 10 轮定量与图 6 的 20 轮定性另列；适合作等预算的抗漂移对照。[全文](https://arxiv.org/html/2611.06741v1) |
| SAP-DMD，arXiv:2609.29116v1，§§3.2、4.1、附录表 5 | FFT 保相位、调整蒸馏梯度幅度。4 A100，4K 次无 GAN + 2K 次 GAN；论文另报特定设置 DMD2/SAP-DMD 10.53/10.56 A100·h，不外推到 4K 或视频。可以配平教师/学生与步数以分离频带损失利益。[全文](https://arxiv.org/html/2609.29116v1) |
| Scale-wise Distillation，arXiv:2503.16397v2，§5.2 表 4–5 | 四步在固定分辨率与分尺度间比较，SD3.5-M .29→.17 s、FLUX 1.41→.72 s、Wan2.1 5.51→1.84 s，含文本与 VAE；训练约 3k 迭代、8 A100。少步跨尺度生成已有实证；视频尺度须沿用原表。[全文](https://arxiv.org/html/2503.16397v2) |
| Fre-Res v2、FreshMem v2、Braco v2 | Fre-Res 用原位空间锚点加时间残差 DCT、可学习 absorber；PDF pp.11–12 表 3–4，在 NExT-QA，学习分支 70.08、iDCT 67.85、未压 71.24。FreshMem §3.2、附录 A 表 6，以固定频率状态加高范数原特征保视频记忆，不能精确重建全部历史。Braco p.7 表 1 与 p.23 §J.5：K=16 的 prefill 67.25→40.59 ms，但 TextVQA 51.9 对 TokenPacker 53.4。借鉴保锚点与等训练反例，迁移到生成时必须重验小字和纹理。[Fre-Res](https://arxiv.org/pdf/2605.16366v2#page=11) · [FreshMem](https://arxiv.org/pdf/2602.01683v2) · [Braco](https://arxiv.org/pdf/2609.35232v2#page=23) |

### 统一表示中最能改变判断的对照

- **UniFlow**（ICLR 2026，arXiv v1，§3 表 1–2）已在单 ViT 上做逐层语义自蒸馏，并用 patch pixel flow 解码细节。ImageNet256 的 InternViT 重建 rFID .26，与 448 输入的 UniFlow-XL/Qwen2.5-7B 的 DocVQA 83.50、TextVQA 81.59 属不同设置。[正式版](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8882d370cdafec9885b918a8cfac642e-Abstract-Conference.html) · [正文](https://arxiv.org/html/2510.10575v1)
- **UniTok**（arXiv:2502.20321v1，§4 表 1–2）多码本增强统一离散表示，CLIP 初始化的 tokenizer 报 .38 rFID、78.6 零样本分类；表 2 默认随机初始化 tokenizer 下游 7B 的 TextVQA 51.6。表 7 换为 CLIP 初始化为 49.3；上列两个 tokenizer 工作点须分开。其海量训练数据不能计为学术轻适配。[原文](https://arxiv.org/html/2502.20321v1)
- **SemHiTok**（ICLR 2026，[v5](https://arxiv.org/html/2503.06764v5) §§2–3，表 1/3，256 与 384 重建 rFID 1.16/.66）由语义码选择像素子码本，理解与生成可用不同深度的码。语义与像素编码器并行，单个词表不保证只执行一个编码器。[正式版](https://openreview.net/pdf?id=LKoDSviFpL)
- **Ming-UniVision**（arXiv:2510.06590v1 §2.1）使用低通道连续表征与语义解码器，另用像素解码器还原图像；空间槽数未自动缩短。[原文](https://arxiv.org/html/2510.06590v1)
- **Studying Image Tokenizers as Visual Languages**（arXiv:2609.09143v1，§6.1 表 3）在相同 K=256 下，UniTok 的语义损失使 rFID 1.86→2.23，而 VQAv2 57.21→61.28，GenAI-Bench .670→.690。可重建、可理解与可生成三个目标应独立量化。[原文](https://arxiv.org/html/2609.09143v1)
- **FreqFormer**（arXiv:2604.22808v1 §§3.3–3.6、6–7）已提出视频层内对 Q/K/V 谱分组，低频短全局、中频块稀疏、高频局部，并逆变换。§7.5 将视频质量验证列为后续工作。计为已公开的结构对手；其模拟不给出视频画质和整段 GPU 加速。[全文](https://arxiv.org/html/2604.22808v1)

**蒸馏计时修订**：SwD 附录 G 用单 A100、FP16、编译及 TinyVAE，batch 8 的批耗时除以 8，100 次平均。上述时间是摊到每项的吞吐耗时。Wan2.1-1.3B 的最高一级为 81×480×832；不能当成单请求 720p 时延。[ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ed56a654ddb681841fdb2184463c253e-Abstract-Conference.html) · [附录](https://arxiv.org/html/2503.16397v2)

**FMVR**（CVPR Findings 2026，v1 PDF p.4 §3.3 式 3–7、pp.5–6 表 1–3）利用平均池化/最大池化的差构造自适应细节，36 槽时综合 62.9 对原版 63.0，TextVQA 58.2→55.3。它是参数量和数据曝光需配平的空间对照。[正文](https://arxiv.org/pdf/2603.11220v1#page=4)
**REPA**（ICLR 2025，arXiv v4 §§3.3、4.1–4.3、表 3、附录 D）在早期 block 上将噪声潜变量特征对齐干净图像的 DINOv2 patch 表示。256²、无 CFG，SiT-XL/2 的 400k 步 FID 7.9 对原版 7M 步 8.3，8×H100-80GB、batch 256。它证实表征对齐可以加快训练收敛；要证明推理能减少 N，还须改变推理数据流。[正式版](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d9e42b4d7163931f3689d6d6fbaa11d0-Abstract-Conference.html) · [全文](https://arxiv.org/html/2410.06940v4)

### 规模与速度量纲的锚点

| 工作 | 训练机制、数值和可比条件 |
| --- | --- |
| DFM，arXiv:2506.19839v1 §§3–4 表 2–3 | 多级可分解流，默认拉普拉斯残差，未激活分量在训练时屏蔽。同训练计算的 Kinetics700 512px：DFM 对 Pyramid Flow 的 FVD 257.4 对 266.3。1K FLUX 自共同适配点续训 32k 步，DFM 对普通 FT 的 FID 8.83 对 12.56。到同 FDD 所需训练计算的约 2× 不能充当成图墙钟。[全文](https://arxiv.org/html/2506.19839v1) |
| Pyramid Flow，ICLR 2025，arXiv:2410.05954v2 §§3–4、表 1 | 空间三级、越早历史帧用越低分辨率，因果块注意力。10 s/241 帧的项目训练 20.7k A100·h；正文报告 384p/5 s 约 56 s，该处硬件信息不足。它把压缩放进视频主干，是必须对等的空间金字塔。[全文](https://arxiv.org/html/2410.05954v2) |
| WF-VAE，CVPR 2025，arXiv:2411.17459v1 §§3–4 表 1–2、图 4 | 将多级小波低频注入视频编解码器。相同 4×8×8、16 通道，WebVid/Panda 的重建 FVD 54.36/39.40，对 CogVideoX VAE 59.83/43.23。图 4 速度仅含 codec。8 H100 的大规模 codec 训练不能加入本轮预算重新实施。[全文](https://arxiv.org/html/2411.17459v1) |
| DC-AE，ICLR 2025，arXiv:2410.10733v1 §§3–4 表 4–5 | 深压缩自编码器将主要计算移到更短的 latent。2048² 同 DiT-S，对 f8 + patch 4 参照，f64 的 FID 69.50→59.55；3090、FP16、batch 2 的 14.3→2.6 ms 计一个 sampling step。[全文](https://arxiv.org/html/2410.10733v1) |
| Diffusion-4K，CVPR 2025，arXiv:2503.18352v1 §§3.2、4 表 3/5 | 分区 VAE 配合潜空间小波损失微调。单 A100 BF16 的 4K SD3 为 31.3 GB / 1.16 min；FLUX 为 50.4 GB / 2.42 min。f8 完整参照 OOM，不能拿 OOM 作速度比的分母。[全文](https://arxiv.org/html/2503.18352v1) |

**长编辑的同场基线**。原图和两个最近帧组成的 AnchorEdit，在 >8 轮子集的成功率 40.3，对只留两个最近帧的 33.5；原图加四个最近帧 42.7。ReSpec/OCCUR 已检索历史图像恢复被遮挡的证据（2–5 轮），TailSteer 已改善累积漂移。独立变量应为旧状态的版本选择、物理写入和可见的 K+V 长度，不能只延长原评测链。[AnchorEdit 表 4](https://arxiv.org/pdf/2606.11751v2#page=9) · [ReSpec](https://arxiv.org/html/2607.07051)

### 频谱前缀与空间反例

- SpectralAR（ICCV 2025，pp.15842–15852，§§3.2–3.3、4.3–4.5，表 2–4）用全图 DCT 低通、逆变换所得的分级图像监督可学习前缀；前缀内容是学习到的 token。ImageNet256 的 64-token、310M 工作点 gFID 3.02，截去末 5、10、15 个 token 后依次 3.34、6.65、27.69。[会议原文](https://openaccess.thecvf.com/content/ICCV2025/html/Huang_SpectralAR_Spectral_Autoregressive_Visual_Generation_ICCV_2025_paper.html)
- SIT（ICCV 2025，pp.17181–17190，§§4–5，表 1/2）对不同 DWT 带分别编码，用尺度因果掩码解码前缀。256 分辨率 COCO 上，Parti350M 与 AR-SIT 的 FID/吞吐分别 12.26/2.51、13.70/2.47；32 分辨率的 AR-SIT 为 6.99/54.52。吞吐按论文 TPU 批处理。该论文为条件生成；阅读细字的能力仍需单测。[正式 PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Esteves_Spectral_Image_Tokenizer_ICCV_2025_paper.pdf#page=6)
- Show-o2（NeurIPS 2025，PDF pp.4–5、9，表 10）从同一 3D causal VAE latent 构造低层与语义特征并融合。小模型同训实验 MME-P 1164.7→1187.8、GQA 56.2→57.6、ImageNet FID 21.8→20.5。[会议全文](https://papers.nips.cc/paper_files/paper/2025/file/43e8fd8b9581faa71a6a61602bc28435-Paper-Conference.pdf#page=9)
- DFM（NeurIPS 2025，v1 附录 E/F）已经尝试块长 4/8 的二维和三维 DCT、分频阶段与逐阶段 LoRA。直接输入频域时性能下降，回到空间域后可工作，作者选择拉普拉斯分解；改善所需的高 rank 已接近专用参数量。低秩谱适配成本是待验证条件。FLUX 比较由共同 24k 步尺度适配起点再训练 32k，不能把已有起点的成本漏掉。[附录](https://arxiv.org/html/2506.19839v1#A6)

### 指定名称与补充竞争线（按争点查阅）

| 争点 | 一手定位与用途 |
| --- | --- |
| 双编码器与轻桥 | TokenFlow v2 §§3–4 表 2–4，双编码器/码本共享映射，正文与表中 DPG 为 72.9/73.38；“8 A100 <24h”仅指一组理解端适配。ILLUME+ v1 §§3–4 的 DualViTok 属双编码器组件，tokenizer、decoder 在 256 Ascend 各训三天。OpenUni v1 §§3–4 以 256 queries、54M/225M connector 配冻结 InternVL3；MetaQuery v1 §4 表 1–2，64 queries、25M 图×4 epochs，全冻 MLLM/DiT 得 GenEval .56，放开 DiT 为 .61。BLIP3-o v1 §§3–4 以查询和轻 DiT 预测 CLIP 特征，另用扩散模型解图。[TokenFlow](https://arxiv.org/html/2412.03069v2) · [ILLUME+](https://arxiv.org/html/2504.01934v1) · [OpenUni](https://arxiv.org/html/2505.23661v1) · [MetaQuery](https://arxiv.org/html/2504.06256v1) · [BLIP3-o](https://arxiv.org/html/2505.09568v1) |
| 空间稀疏已逼近 4K 两倍 | Scale-DiT v1 §§3–4 表 3，用低分全局引导、局部窗口、rank16 LoRA 与专用 kernel。65,536 槽时 871→395 s 仅计 latent generation；两张 A6000 Ada、20k 步是训练配置。ResDiT（CVPR 2026，PDF p.5 §3.4）已对块作 FFT 融合不同频率的全局与局部分支，仍保留全分全局注意力。SANA（ICLR 2025，v3，附表 14）压短潜序列并使用线性 DiT，0.6B 在 A100 FP16 上 4096² 为 9.6 s。该绝对值跨架构，不宜用于拟议方法提速倍数。[Scale-DiT](https://arxiv.org/html/2510.16325v1) · [ResDiT](https://openaccess.thecvf.com/content/CVPR2026/papers/Ma_ResDiT_Evoking_the_Intrinsic_Resolution_Scalability_in_Diffusion_Transformers_CVPR_2026_paper.pdf#page=5) · [SANA](https://arxiv.org/html/2410.10629v3) |
| 视频 DWT 与因果剪枝 | HVDM（ECCV 2024，2402.13729v2 §4 表 1–2）双支路 3D DWT + triplane 自编码器，随后视频扩散，128 帧 Sky FVD 124.9 对 PVDM 134.7，UCF 则 549.7 对 505.0。VideoDiffCR 已在 ICML 2026 F2S workshop 海报目录定位到正式发布的 5 页稿。PDF pp.2–4 §§3–4、表 1/2：对 Self Forcing 蒸馏的 Wan2.1-1.3B 做逐层/步空间 token 剪枝与时序混合路由，30% 行 VBench 总分 82.31→81.32，作者延迟 1.29→0.67 s、吞吐 9.23→17.69 fps。单 H100、16 fps、每 chunk 三个 latent 帧、四步去噪，每个 block 后先恢复全 token 再写 KV。该时延属于因果流式设置，不与整段离线高清视频的秒数混用。[会议工作坊原稿](https://icml2026-f2s-workshop.github.io/F2S_papers/poster/31_VideoDiffCR_Content_Aware_A.pdf#page=4) ViDiT-Q 是量化工作，单独保留身份。[HVDM](https://arxiv.org/html/2402.13729v2) · [ViDiT-Q](https://arxiv.org/abs/2406.02540) |

历史编辑的任务边界还可由 Non-Markov Multi-Round Conversational Image Generation（2601.20911v1 §§III-B、IV-B、V-B，图 8）确定。作者用 54,261 条 rollback 训练样本和全历史视觉 token 完成对中间版本的回指；Memory-V2V（2601.16296v3 §3）对历史视频条件进行任务感知 Top-k 和分辨率可变的检索。长视频粗细分层则有 MilliVid（2606.09056v1 §§3.1–3.2）的稀疏时间上下文，以及 LC-VAE（2604.16479v1）的多级 3D 小波 codec。[Rollback](https://arxiv.org/html/2601.20911v1) · [Memory-V2V](https://arxiv.org/html/2601.16296v3) · [MilliVid](https://arxiv.org/html/2606.09056v1) · [LC-VAE](https://arxiv.org/html/2604.16479v1)


LC-VAE（v1 §4.2 式 5、图 4；附 D.1 表 6、E.2 表 11）把扩散直接放在压缩系数域，固定保留四个子带、其余置零并用解码器补细节。20k 步后按能量 Top-50% 的选择与固定方案重合 98%，重建反而较差；Wan2.1 变体 2.1B、160k 步、8 H200 约三天，FVD16 487.15→434.41。该实验缺少完整采样墙钟。WaiT 的另一组视频实验达到 256²，表 6 FVD 1.20/1.32、31,900/37,100 GFLOPs；Qwen-HD 式 5 的 10,240 对 65,536 仅为峰值图像 token（16 块各 40 步），与 1.29× 整机成绩配对解释。[LC-VAE](https://arxiv.org/html/2604.16479v1) · [WaiT](https://arxiv.org/html/2607.28760v1) · [Qwen-HD](https://arxiv.org/html/2611.32736v1)
