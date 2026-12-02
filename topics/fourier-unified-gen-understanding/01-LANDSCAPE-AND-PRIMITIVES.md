# 统一模型与生成加速的频域版图

## 先读这一页

若要改统一模型，先问压的是**哪段历史、谁会再读它**。BAGEL 编辑会同时用到源图语义和纹理。UniCache 已按任务和缓存类型分配预算，UniLongGen 已按当前指令选取历史图像。空间槽、每槽位数、常驻内存与再读次数是四笔不同的账。

若要改高分辨率生成，先问**新增高频从何而来**。SPEED 在小网格跑早步，扩网格时加入符合调度的噪声；MrFlow 用超分模型生成更细的起点，再让宿主细化；FreqEdit 借当前轮参考速度场的高频引导编辑。三者对凭空生成纹理、复制原图微小文字和改变纹理给出不同的预期。单独更换正交基已经有直接消融。

下表数字均为 `primary-paper`，解释与迁移判断为 `workspace-inference`。同一行的箭头按原表协议读。不同表的分数、速度和硬件分别保留。

## 系统和方法（按计算对象查阅）

| 工作与版本 | 操作对象、训练条件 | 实证与适用边界 |
| --- | --- | --- |
| **UniCache**，2026 预印本 v1 | 冻结 BAGEL 等统一模型，离线校准，再对不同历史段分别逐出或量化，扩散步间改变预算。 | BAGEL 表 1–2，GenEval .781→.780，GEdit 6.947→6.965；SenseNova-U1 的 GEdit 6.691→6.130。编辑主比较约 80% 指**逻辑 KV** 节省，附录 E 实现物理压实或打包，并以 log-sum-exp 合并共享 softmax；表 3 的 PIE 消融另用 60% 目标。图 8 把理解的 tokens/s、生成和编辑的 steps/s、受管缓存字节分别计量。[正文 §3–4](https://arxiv.org/html/2609.32831v1) |
| **UniLongGen**，2026 预印本 v1 | 冻结 BAGEL，一次文本与 VAE 探测，在不同深度选历史图，逐出未选图。 | §6.2 表 2，K=4、另保留首轮锚点（按集合去重）、探测第 15 层时 DINOv2 .4272，dense .3164。§6.4 图 12，1024²、约 350k 历史 token，363→31.6 s，约 11×，无 CFG、只计 flow-matching 各步。表 1 的 D2、D5–D7 还比较了将淘汰历史池化后重新插入，K=4 时直接逐出更好。场景是长交错生成，任务与定点编辑不同。[正文 §5–6](https://arxiv.org/html/2603.07540v1) |
| **HiLo-Token**，2026 预印本 v4 | 在有掩码的编辑系统保留编辑区，区外依 Sobel 选择细节，加入低分辨率全图。 | 按小／中／大掩码，DiT 3.13／2.59／1.67×，端到端 1.77／1.66／1.33×。Adobe 系统的人评与掩码分桶专属本协议，高纹理背景提高保留量。[正文 §2、§3.3 表 1 与图 9–11](https://arxiv.org/html/2606.13898v4) |
| **DaTMe**，NeurIPS 2026 收录，v1 | 免训。估计干净图相邻步变化，并从金字塔提取局部高频，联合决定合并角色。 | FLUX.1-dev，合并率 .3，14.601→13.772 s，FID 30.614→30.926。不能把合并率当加速比。[正文 §3.2、§4](https://arxiv.org/html/2610.22370v1) |
| **TileCache**，2026 预印本 v1 | 多轮掩码编辑中，为下一轮保留各步与各块的中间激活。沿步压缩，块间存残差，支持按块取回；另有服务调度器。 | PDF pp.2–3 §2.1、图 1，1024² FLUX.2 原始缓存 107.4 GB；H100 单编辑 21.5 s、复用主存 10.5 s、复用 SSD 17.8 s。多请求调度吞吐另算。对象为各步残差流，与 BAGEL 历史 KV 不同。[论文](https://arxiv.org/pdf/2611.20246v1#page=2) |
| **SPEED**，arXiv v3 | 预训练 flow/扩散宿主可免训，亦有额外微调变体。按谱估计安排分辨率切换，保留共享频带，新增频带从噪声开始。 | §4–5 与附录 F 表 8。单 H100，七步 FLUX.1-dev 参照 2.08 s，δ=.01、三尺度 DCT/DWT/FFT 为 1.71/1.72/1.72 s。相同分辨率与已有少步配置给出更现实的增量空间。附录 G 另测纹理编辑。[正文](https://arxiv.org/html/2605.18736v3) |
| **MrFlow**，2026 预印本 v1 | 免训分两段，VAE 解码、小图超分、重新编码和加噪后细化。 | PDF pp.7–9 §4.1–2，单 A100 计入文本、噪声、VAE、超分和去噪。Qwen-Image 1024²，50×2 原版 GenEval .88 / DPG 88.67，(12,1)×2 为 10.3× / .86 / 87.10。FLUX (12,1) 的 DPG 在表 1 为 81.65、表 2 为 81.08；保留原表差异。[论文](https://arxiv.org/pdf/2607.01642v1#page=8) |
| **SeaCache**，CVPR 2026 正式版 | 免训，以频谱变化判断要不要复用旧去噪输出。 | PDF p.6（印刷 p.14288），表 1，FLUX.1-dev 1024²，Blackwell Pro 6000，200 个 DrawBench 提示。50 步参照 20.9 s，SeaCache 9.4 s / LPIPS .106，TaylorSeer 9.8 s / .163，TeaCache 11.4 s / .211。LPIPS 比较同种子完整步数输出；提示遵从另需计分。后两种方法的数字只作 SeaCache 同表对照。[正式版](https://openaccess.thecvf.com/content/CVPR2026/papers/Chung_SeaCache_Spectral-Evolution-Aware_Cache_for_Accelerating_Diffusion_Models_CVPR_2026_paper.pdf#page=6) |
| **FreqEdit**，CVPR 2026 正式版 | 在多轮编辑中取当前轮参考速度场的小波高频，注入指定去噪步；保留细节和服从修改指令有竞争。 | PDF p.4 §3.2 给出参考速度，p.6 §4.1 实际设置为 db4、28 步、前 30% 步注入。PDF p.8 表 1 第 10 轮 FLUX Kontext，LPIPS .542→.418，一致性 .762→.798，指令遵从 .803→.790。[正式版](https://openaccess.thecvf.com/content/CVPR2026/papers/Liao_FreqEdit_Preserving_High-Frequency_Features_for_Robust_Multi-Turn_Image_Editing_CVPR_2026_paper.pdf) |

## 可借的原语与严格边界

| 原语 | 可用部分 | 需要补的论据 |
| --- | --- | --- |
| 正交分解与截断 | 对归一化正交变换，丢弃分量的平方和等于单张量的平方重建误差；保存全部子带可重建同一输入（实数算术）。 | 被跳过的非线性更新和最终图像误差需另行控制；量化、舍入、边界填充、位置编码均进入误差账。 |
| 谱扩张或图像超分 | SPEED 与 MrFlow 均让早步使用短小的**空间**序列，之后回到稠密网格，现有注意力接口易沿用。 | 新增的高频是采样或生成；小字是否忠于源图要用同参考逐项计分。 |
| 参考速度场高频回注 | FreqEdit 的同协议数据给出可测的保真与遵从交换；HiLo-Token 给出掩码大小影响端到端收益的例子。 | 需标清可修改区，纳入要求改字、改纹理或移动物体的反例。 |
| 频域门控缓存 | SeaCache 的门控决定何时调用完整网络，变换可以只作用于控制信号。 | 比较独立与叠加时应固定宿主、步数、缓存政策和输出质量，逐项计入探测、搬运、变换和同步。 |

### 统一模型的两种额外强对照

| 工作 | 机制、质量与预算（primary-paper） |
| --- | --- |
| **G²TR**，NeurIPS 2026，v4 | 利用生成端表示选择理解侧 token，50% 保留率下 BAGEL 的 GEdit QO 6.52→6.42、IntelligentBench 44.9→44.0。表 3：KV 42.02→22.06 MB、prefill 4.1325→2.1341 T FLOPs、解码 49.60→47.88 ms/token；编辑总时间要另测。[正文 §5 表 2–6](https://arxiv.org/html/2605.12309v4) |
| **UniCompress**，CVPR 2026 正式版 | 局部池化、全局槽和自回归解压器；先训练 tokenizer 组件，再适配 LM。BAGEL FID / CLIP 12.73 / 32.0→17.22 / 28.8。涉及双端重构与训练，编辑不在此主表。[正式版 PDF pp.4–5 §3.5、表 1–2](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_UniCompress_Token_Compression_for_Unified_Vision-Language_Understanding_and_Generation_CVPR_2026_paper.pdf#page=5) |
| **SpectralCache**，2026 预印本 | 基于 TeaCache 分步调节，并对通道分组的变化分别作阈值判断，限制连续复用次数。FLUX.1-schnell 512²、20 步、10 对图，2.46× 对 TeaCache 2.12×，LPIPS .217 对 .215；频带代理来自通道划分。与空间二维正交变换区分。[正文 §4–5 表 1–2](https://arxiv.org/html/2603.05315v1) |

HiLo-Token 的训练口径也影响能否复现。§3.1 报告用 407,630 对图像与掩码在 4×8 A100 上做专项 SFT，随后做 8 步蒸馏。其部署行可用来估计竞争压力，公开冻结底座需要独立对照。`primary-paper`。[HiLo-Token §3.1](https://arxiv.org/html/2606.13898v4)

SPEED 已列入 NeurIPS 2026。以上具体成绩采用 arXiv v3，而会议身份从会议索引核对。谱演化的反例来自同届 *Feature Information Dynamics*，v1 §5.2.2、PDF pp.8–9 图 4，不同表示的类别、掩码和边缘信号出现次序有变化。跨宿主时应重新测量可跳过的更新窗口。`primary-paper`。[会议索引](https://neurips.cc/Downloads/2026) · [论文](https://arxiv.org/pdf/2610.08626v1#page=8)
### 渐进生成与内核实现的来源

- **VAR**，NeurIPS 2024 正式版，PDF pp.4–5 §§3.1–3.2 图 4。训练多尺度残差 VQ，每一尺度内并行预测，后续尺度以此前尺度为条件。可借用“付费加一层细节”的预算方式，现成 DiT 要另行解决如何取得该条件分布。[原文](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a24e284b187f662681440ba15c416fb-Paper-Conference.pdf#page=5)
- **SpectralAR**，ICCV 2025 正式版，PDF pp.3–4、6–7 §§3.1、4.3–4.4 表 2–3。DCT 掩码和逆变换构造渐进监督，再训练因果 tokenizer。ImageNet 256²、64 token 时 gFID 3.02，删 5／10／15 个后为 3.34／6.65／27.69，给出细节预算的实际代价。[原文](https://openaccess.thecvf.com/content/ICCV2025/papers/Huang_SpectralAR_Spectral_Autoregressive_Visual_Generation_ICCV_2025_paper.pdf)
- **Spectral Image Tokenizer**，ICCV 2025 正式版，§§4.1–4.2、5.2 表 2。小波粗分量与细节分量分别量化，联合训练 tokenizer 与生成栈。COCO、TPU v6e、各自最大批量，64² 吞吐 24.5 对 Parti 7.6 图/s，256² 为 6.5 对 7.8，分辨率会改变快慢关系。[原文](https://openaccess.thecvf.com/content/ICCV2025/papers/Esteves_Spectral_Image_Tokenizer_ICCV_2025_paper.pdf)
- **HiWave**，SIGGRAPH Asia 2025，PDF pp.4–6 §4 图 3、p.9 图 8。SDXL 走像素升采样、分块 DDIM 反演和小波引导，实现超原生分辨率生成。该文用于解释高频的来源，本文未采录其端到端时间。[作者 PDF](https://studios.disneyresearch.com/app/uploads/2025/12/HiWave-Training-Free-High-Resolution-Image-Generation-via-Wavelet-Based-Diffusion-Sampling-Paper.pdf)
- **FlashAttention**，NeurIPS 2022，v2 PDF pp.4–6 §§3.1–3.2 算法 1、定理 2。分块读写与在线 softmax 减少 HBM 往返，稠密注意力运算量仍随图像序列平方增长。连续短网格可以沿用原接口。若按区块动态选频，还要测 gather、padding、位置编码以及实际选用的内核。`primary-paper` 支持分块原理；此接入判断为 `workspace-inference`。[原文](https://arxiv.org/pdf/2205.14135v2#page=6)
- **实现线索**。NVIDIA `dct8x8` 样例提供分块 DCT 实现；它与 DiT 的 QKV 投影、注意力的融合收益待测。短序列送入原生 FlashAttention 与将变换融入注意力 kernel 是两个单独的工程里程碑。[官方样例目录](https://github.com/NVIDIA/cuda-samples/tree/master/cpp/2_Concepts_and_Techniques/dct8x8)

除另注外，上列原语为 `primary-paper`，只精读所列章节（Literature `partial`），代码默认 `unchecked`，样例文档 `docs-browsed`，资源 `unchecked`，执行 `not-run`，最近运行 `n/a`。访问日期 2026-12-01。
## 频谱与缓存的组合对手

| 工作 | 已覆盖的组合与证据（primary-paper） |
| --- | --- |
| **SpecKCast**，2026 预印本 v1 | 对采样速度场做空间二维 DCT，不同频带各自预测，部分步跳过整次网络前向。§§4–5 表 1、3 已和 TaylorSeer 及谱版 Taylor 对照。在 FLUX 的 14 NFE 设置中表 3 列有 4.59 与 3.46 s 的不同实现；NFE 相同也会有不同墙钟时间。[正文](https://arxiv.org/html/2610.26837v1) |
| **FreqCa**，2025 年首发，NeurIPS 2026 收录 | 以下数值取早期稿；[最新会稿由作者另列](https://github.com/Tammytcl/FreqCa)。按频带处理累计残差特征的缓存，已测 FLUX.1 Kontext 与 Qwen-Image-Edit。表 3：完整行 50.20 s / GEdit QO 6.213，FreqCa 8.74 s / 6.190，TaylorSeer 12.05 s / 6.074。时间和编辑指标共属这张表。[正文 §3.2、§4.3](https://arxiv.org/html/2510.08669v1) |
| **DDiT**，CVPR 2026 正式版 | 动态更新部分空间 patch，并实测与 TeaCache 组合。视频宿主实测说明同时调空间与时间预算已有先例；另见 PDF p.6 表 1 的 FLUX 图像行，原版 12.0 s / FID 33.07，DDiT 5.5 s / 33.42，叠加 TeaCache 后 3.4 s / 33.60。[PDF p.7 表 2](https://openaccess.thecvf.com/content/CVPR2026/papers/Kim_DDiT_Dynamic_Patch_Scheduling_for_Efficient_Diffusion_Transformers_CVPR_2026_paper.pdf#page=7) |

**AViTS**（ECCV 2026，arXiv v1）进一步做了图像宿主的组合实验。§§3.2–3.3 按文本注意力与跨步变化选择要升采样的位置；表 4，FLUX 原版 50 NFE、25.78 s，AViTS 加特征缓存为 18 NFE、3.02 s，CLIP 33.402→32.47。该行同时改变前向次数、空间预算和缓存，无法单归因于空间算子。`primary-paper`。[论文](https://arxiv.org/html/2608.17995v1)

24 GB 静态入口方面，BAGEL 官方 README 将 12–32 GB 的交互演示指向 NF4，默认路径为 32 GB 以上。能否容纳真实多轮历史、解量化临时张量或自定义 KV 路径须另核；量化权重、量化 KV 和减少物理槽是独立处理。[BAGEL Quick Start](https://github.com/bytedance-seed/BAGEL#-quick-start)
**Edit-R2**，2026 预印本，论文 §3 与附录的增量 KV 更新给出 BAGEL 多轮编辑宿主与历史内容引用任务，支持接入点与失败场景定位。它通过强化学习改善跨轮意图理解，实验目的与免训练的历史压缩不同。[v2 全文](https://arxiv.org/html/2606.05950v2)

**TACT-KV**，NeurIPS 2026，v1 §§2–3.6、附录 H。在体数据和视频 KV 上做几何变换、分配量化位宽并在注意力内融合逆变换，已覆盖“变换域存 KV”这一级设计。多轮图像编辑能否获益应比较等物理字节和解码开销。[论文](https://arxiv.org/html/2611.07593v1)
### 静态宿主核查

BAGEL 开源代码的固定提交为 `a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f`。在 `InterleaveInferencer.update_context_image` 可以分别写入 VAE 与 ViT 历史，在 `gen_image` 可定位三路 CFG 上下文及 packed 索引。常规 `interleave_inference` 会新建会话，要用相同的持久上下文做多轮比较。该路径 Code `core-path-verified`，模型、量化库、真实缓存与评测样本在目标卡上的可用性 `requirements-listed`。若选用 4B，少步与缓存至少要各作为一个单独对手。任何 24 GB 结论仍须按选定方案静查。`workspace-inference`（代码定位）及官方文档。[固定推理源码](https://github.com/ByteDance-Seed/Bagel/blob/a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f/inferencer.py) · [模型卡](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT)

**原语补充**。Falck 等，arXiv:2505.11278v1，§3.2、§4，PDF p.7 表 1–2。EqualSNR 通过改变训练时的噪声过程，使多个频带同时形成。它说明“结构先、细节后”依赖模型与噪声过程，不能作为所有宿主共享的调度参数。该对照从头训练，其成本也不属于免训推理预算。`primary-paper`。[正文](https://arxiv.org/html/2505.11278v1#S4)
