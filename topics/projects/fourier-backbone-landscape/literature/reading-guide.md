# Fourier 视觉 Token 压缩：精读导读、可借灵感与导师讨论提纲

> **这份文档怎么用**：底层调研产物（`01`–`04`）留作查页码、查代码 commit 和查原始分数的“字典”；日常精读论文、想 Fourier 改进点、以及找导师讨论，直接看这一份就够。

---

## 一、2 分钟向导师讲清：我为什么切入 Fourier 方向？

1. **赛道现状（不拥挤、刚起势）**：
   - 2024–2025 年六大顶会（NeurIPS/ICLR/ICML/CVPR/ICCV/ECCV）的视觉 Token 压缩几乎都在卷**空间剪枝（FastV / VisionZip / DivPrune）、合并（PruMerge）和重采样（MQT / TokenPacker）**。
   - 把 **2D-DCT / Fourier** 真正当作 VLM 视觉压缩骨架的工作直到 **2025 下半年–2026 年**才刚起步。扫完 2024–2026 六大顶会全部 15 届题录，**单图视觉入口的频域压缩主干目前只有 2 篇正式顶会**：*Fourier Compressor*（ECCV 2026）和 *Braco*（NeurIPS 2026），加上视频记忆 1 篇（*FreshMem*，NeurIPS 2026）。
2. **为什么这条线有潜力**：
   - 离散剪枝一压到极低预算（4–36 个 token），剩下的零散 patch 拼不出整图布局；而 **DCT 低频系数天然每个都带全图支撑（Global Support）**，极低预算保全局语义极强，且**不依赖当前问题（Query-independent）**，天然适合多轮问答缓存复用。
3. **当前最痛的 4 个真问题（就是我们能发力的地方）**：
   - **读字/细粒度掉分严重，且被均分掩盖**：Fourier 压到 144 槽时 8 项均分看似没掉（64.6），但 TextVQA 已经从 58.2 掉到 54.7；压到 36 槽时 TextVQA 跌到 87.6%，全靠 ScienceQA 涨到 103.3% 把均分拉平；且两篇核心都没测 DocVQA / OCRBench / RefCOCO 定位 / 计数。
   - **适配成本高且每个预算单训权重**：不像剪枝方法大多能免训即插即用，Fourier 在 LLaVA 上要两阶段训 Projector + LoRA、在 Qwen2.5-VL 上要全开 ViT+Merger+LLM 训 600k 数据；Braco 更要逐个预算两阶段全参重训 LLM（约 55 A100 GPU·h/档）。
   - **纯低通设计太死板**：目前只做全图、全通道、左上角固定矩形截断，既不区分通道敏感度，也不看图像/问题动态选频。
   - **现代动态分辨率底座（Qwen2.5/3-VL）几乎空窗**：Braco 没做原生 Qwen-VL（只借了 Qwen2.5 语言骨干）；两篇核心都还没碰 Qwen3-VL（M-RoPE + DeepStack 多层视觉注入）。

---

## 二、精读清单（按优先级排好，读之前先看“重点盯什么”）

### 第一批：必精读 4 篇（找导师前先读完这 4 篇，骨架和最强对手全齐）

| 优先级 | 论文（会议/年份） | 一句话干了什么 | 读论文时重点盯什么 | 链接 |
| :---: | --- | --- | --- | --- |
| **1** | **Fourier Compressor**<br>ECCV 2026 | **纯粹 Fourier 基准（V0）**：全图全通道 2D-DCT → 截左上角低频矩形 → 小网格 iDCT 输出粗图。 | ① 看 Table 3（LLaVA）里均分和 TextVQA 的背离；② 看 Table 2 里 **LLaVA（冻 ViT+LoRA）和 Qwen2.5-VL（全开 ViT+Merger+LLM）截然不同的微调配方**；③ 源码里小格 iDCT 没做 `√(L/K)` 幅值补偿，直接喂冻结模型易分布偏移。 | [PDF v3](https://arxiv.org/pdf/2508.06038v3) · [代码](https://github.com/whyisverysmart/Fourier-Compressor) |
| **2** | **Braco**<br>NeurIPS 2026 | **目前唯一的单图 V0 升级版**：DCT 极低频主干（4/9/16 槽直接吐频率系数 + 极坐标位置编码，25 槽切回 iDCT）+ 可学稀疏空间池化补细节。 | ① 核心洞察：**同子空间不同参数化（系数 vs iDCT）会影响优化难易度**；② 盯紧一个源码真相：论文附录虽写了残差公式 `X - P(X)`，但**实际代码直接对原图特征 `X` 做 TokenLearner + sparsemax 池化，并非真低通残差**；③ 空间槽的真实来源是 *TokenLearner + sparsemax*，并非引用 *VisionZip / VisionTrim*。 | [PDF v2](https://arxiv.org/pdf/2609.35232v2) · [代码](https://github.com/zrrraa/Braco) |
| **3** | **TokenPacker**<br>IJCV 2025 | 用粗网格当 query，对多层局部高分特征做点对区域交叉注意力压缩。 | **Fourier/Braco 的读字硬对手**：在 Braco 严格同训练协议的主表里，TokenPacker 在 **25 / 16 / 9 槽的 TextVQA 全部反杀 Braco**。读它看清“局部细粒度细节怎么保”。 | [代码](https://github.com/CircleRadon/TokenPacker) |
| **4** | **QueCC**<br>ICLR 2025 | 用当前问题（query）引导卷积交叉注意力做视觉压缩。 | **Braco 的极低预算平手对手**：在 Braco 同训主表的 24 个共同格里打成 **12:12 平手**，4 槽总保留率 91.4 甚至略赢 Braco 的 91.2（代价是单图 prefill 慢 56%：64.2 ms vs 41.0 ms）。 | [代码](https://github.com/locuslab/llava-token-compression) |

### 第二批：按需速读 6 篇频域变换核心/预警（不用逐字精读，每篇只“偷一招”）

| 论文（身份） | 核心做法 | 最值得 Fourier Compressor 偷的一招 | 链接 |
| --- | --- | --- | --- |
| **FreshMem**<br>NeurIPS 2026（视频核心） | 滑窗溢出帧沿时间轴做复数频率递推 + 高 L2 范数稀疏残差 + 借鉴 *PruMerge* 做事件质心合并。 | 把频域推广到**长视频/流式记忆**时的多支路配合（频率全局记忆 + 范数局部细节 + 事件合并）。 | [PDF v2](https://arxiv.org/pdf/2602.01683v2) |
| **TACT-KV**<br>NeurIPS 2026（KV 缓存） | 对视觉 KV 做 3D-DCT，按各频率 bin 方差做**水位比特分配**（0 bit 自动置零）+ tile 融合反变换。 | 打破“固定左上角低频截断”——**按频率能量方差动态选频与配额**，且免训。 | [PDF v1](https://arxiv.org/pdf/2611.07593v1) |
| **AttentionPack**<br>CVPR 2026（KV 缓存） | 跨头视觉 KV 截断 SVD 存低秩因子，解码时按累计注意力动态决定每个 token 的解压秩。 | **先粗存、解码时按需动态升精度（可变秩）**，在 Qwen3-VL-8B 上免训验证过。 | [PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Ilhan_Attention-aware_Inference_Optimizations_for_Large_Vision-Language_Models_with_Memory-efficient_Decoding_CVPR_2026_paper.pdf) |
| **WaveZip**<br>2026-07 预印本（视频） | 时间 1D + 空间 2D 小波变换，**保留全 LL 低频并用显著度门控增强 LH/HL/HH 高频**，再逆变换插值（免训）。 | 不用“一刀切砍光高频”，而是**在变换域里门控保留关键高频子带**。 | [PDF v2](https://arxiv.org/pdf/2607.23265v2) |
| **Fre-Res**<br>2026-05 预印本（视频） | 视频 I/P 帧间残差做 1D 时间 DCT，用局部 masked cross-attention 吸收频谱，**不做密集 iDCT**；冻结 Qwen2/3-VL 主干只训轻量模块。 | **如何在冻结 Qwen2/3-VL 上低成本接入频域表示**（不重训大主干，用轻量 adapter + branch gates 平衡量级）。 | [PDF v2](https://arxiv.org/pdf/2605.16366v2) |
| **RDTok**<br>2026-09 预印本（码率） | 沿**特征通道维**做正交 PCA 投影，整数 DP 逐 token 变码率量化，在 Qwen3-VL 上实测同图跨问复用。 | 两招直接可借：① **通道维正交压缩**（目前单图 Fourier 没人动通道维）；② **同图多问复用评测方式**。 | [PDF v1](https://arxiv.org/pdf/2610.00204v1) |

---

## 三、给 Fourier Compressor 找灵感：近邻与跨界论文“借招工具箱”

> 你刚才问 **ViT 频域剪枝能不能参考**——**完全可以，而且正好和 Fourier Compressor 互补！** 下面把 17 篇谱近邻 + 被排除在主表外的跨界频域论文，全部按 **“能补 Fourier Compressor 的哪个短板”** 归类，看哪条短板就去翻对应论文：

### 1. 补短板 A：Fourier 丢高频细节，且 ViT 自己没省计算
- **Frequency-Aware Token Reduction**（NeurIPS 2025，纯 ViT 频域剪枝，[PDF](https://papers.neurips.cc/paper_files/paper/2025/file/30e15e5941ae0cdab7ef58cc8d59a4ca-Paper-Conference.pdf) · [代码](https://github.com/jhtwosun/frequency-aware-token-pruning)）
  - **怎么做的**：在 ViT 第 4/7/10 层内部，把注意力响应减去 DC（零频/均值）分量，保留**高频贡献高的原 patch**，其余合并成**局部 DC（局部均值）槽**。
  - **为什么特别值得参考**：它干的事正好和 *Fourier Compressor*（ViT 跑完后只留全图低频）相反且互补——启发两点：① **能不能把频域压缩前移进 ViT 中后层**，把视觉编码器算力也一起省了？② **“局部 DC 合并 + 高频 patch 保留”**天然比全图低通更保边缘和文字。
- **FMVR**（CVPR 2026 Findings，[页面](https://openaccess.thecvf.com/content/CVPR2026F/html/Pan_Frequency-Modulated_Visual_Restoration_for_Matryoshka_Large_Multimodal_Models_CVPRF_2026_paper.html)）：虽然没用真 DCT，而是用 `AvgPool / MaxPool` 与原特征做差来模拟低频/高频分量，再嵌入 **Matryoshka 多预算训练**——可以借鉴它“一个权重通吃多档预算 + 高频残差门控恢复”的思路。
- **CLSE**（ECCV 2026，[PDF](https://arxiv.org/pdf/2606.24165v1) · [代码](https://github.com/zjubinchen/CLSE)）：在 LLM 层内用 2D-FFT 高通滤波看相邻层特征演化打分（免训），启发“高层语义里哪些高频位置真正在起作用”。
- **S²Prune**（WACV 2027 预印本，[PDF](https://arxiv.org/pdf/2609.01224v1)）：用像素级离散 Laplacian 高通方差按空间网格分配区域预算——可借鉴到**分块/局部自适应频域预算**。

### 2. 补短板 B：死板截左上角低频矩形，不会按内容或问题选频
- **LFM**（CVPR 2026 主会，[PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Ouyang_Language-guided_Frequency_Modulation_for_Large_Vision-Language_Models_CVPR_2026_paper.pdf)）：它没减 token 数，但做了**语言引导的 2D Fourier 频谱调制**——如果想做“看问题动态挑保留哪些频带（比如读字题放大水平/垂直笔画频带）”，可以直接看它的频谱门控公式。
- **TACT-KV**（上表）与 **WaveZip**（上表）：分别是**方差水位动态选频**与**小波高频子带门控**的直接范例。

### 3. 补短板 C：如果做“Fourier + 空间补槽”，怎么避免和 Braco 撞车且更强？
> 血统溯源里挖出 **4 个在核心频域论文里还是 `0/2` 空白、但非 Fourier 领域已经证明很强的原型**：
- **防补槽扎堆（组内排斥/NMS）**：Braco 的多个 sparsemax 空间槽彼此独立，容易重复抓同一个显著物体；参考 **PruneSID**（ICLR 2026，[PDF](https://arxiv.org/pdf/2603.09480v2)）的“SVD 主成分分组 + 组内 cosine NMS 排斥”给空间补槽加多样性约束。
- **条件多样性（DPP）**：参考 **CDPruner**（NeurIPS 2025，问句条件 DPP）和 **PromPrune**（[PDF](https://arxiv.org/pdf/2603.14892v1)，用视觉矩阵谱熵动态切分“全局/局部”预算比例 + 视觉 DPP）。
- **区域自适应分额**：参考 **SpecFlow**（ICML 2026，[PDF](https://arxiv.org/pdf/2607.10640v2) · [代码](https://github.com/Lzy-dot/SpecFlow)）的 kNN 图热扩散 + 四叉树分区配额。
- **解耦频域与位置编码（尤其面向 Qwen M-RoPE）**：参考 **PPE**（ICLR 2026，把被合并 token 的多个原空间位置塞进不同 RoPE 维段）——如果能解决“全图 DCT 基怎么和原生 M-RoPE / 多位置锚点兼容”，直接打通现代 Qwen 底座。

### 4. 补短板 D：不想每个预算都重训，想做动态总预算或解码期按需补细节
- **按图复杂度动态定总 $K$**：参考 **E-AdaPrune**（[PDF](https://arxiv.org/pdf/2603.05950v2)，用 rSVD 累积能量阈值决定每张图该留多少 token）和 **AgilePruner**（ICLR 2026，[PDF](https://openreview.net/pdf?id=2NLkhPex1M)，用有效秩 `erank` 衡量图像复杂度）。
- **单权重弹性多预算**：参考 **MQT-LLaVA**（NeurIPS 2024，一个权重推理时任选 1–256 槽）。
- **解码时按需取回丢掉的高频细节**：参考 **DSTP**（ECCV 2026，生成中途动态回取视觉证据）与 **FlashCache**（CVPR 2026，[PDF](https://arxiv.org/pdf/2511.16786v2)，用 1D-DCT 低通重建误差抓异常 KV）。

---

## 四、找导师聊 Baseline 时，最显专业度的 3 个判断

1. **“常见剪枝基线（FastV / PruMerge / VisionZip）输给 Fourier/Braco，要分 3 种情况看，不能一概而论”**：
   - **极低预算（4–36 槽）是真打不过**：离散剪枝丢了全局布局，Braco 在同训练协议下 32:0 完胜 PruMerge 和 DivPrune。
   - **中高预算（64–144 槽）往往是协议占便宜或读字反被杀**：Fourier 论文 Table 3 是把**微调过的 Fourier**去和**原论文转引的基线**比；即便如此，名义 144 槽的 TextVQA 上 *PruMerge+* 反而赢了 Fourier（57.1 vs 54.7）。
   - **FastV 出现 7 次但全在谱近邻里**：它前 2 层看了全图 576 槽，和投影前直接压到 $K$ 槽不是同一套计算量账本。
2. **“真正要盯死的硬对手不是 FastV，而是 TokenPacker、QueCC 和 VisionZip”**：
   - 同训练极低预算下，**TokenPacker 读字赢 Braco**，**QueCC 综合打平 Braco**；免训场景下，**VisionZip / DivPrune** 在 64–192 槽极快且难缠。
3. **“现有单图 Fourier 论文对 Qwen 的支持还很粗糙”**：
   - *Fourier Compressor* 在 Qwen2.5-VL-3B 上得全参微调（连 ViT 一起训），而且它的作者汇总分 `71.1→72.6` 与展示的 6 列原始分数对不上（单看 TextVQA 是从 77.6 降到 76.1）；*Braco* 甚至没做原生 Qwen-VL。如果后续方法能在 **LLaVA 上打赢主线、再顺滑迁移到原生 Qwen2.5/3-VL**，故事会非常硬。

---

## 五、拿到卡后直接照抄的起步实验（和导师要算力时直接亮这张表）

> **好消息**：*Fourier Compressor* 官方 HF 已经发布了 **7 组现成权重**（LLaVA-1.5-7B 的 `256/144/64/36` 槽、13B 的 `144` 槽，以及 **Qwen2-VL-2B / Qwen2.5-VL-3B**），**不用训练、拿到单卡第一天就能跑出真实错误样例！**

| 硬件条件 | 第一步做什么 | 目的（拿什么去跟导师谈下一步） |
| --- | --- | --- |
| **单卡 24 GB**（最快启动） | 独立进程跑 **LLaVA-1.5-7B**：`Dense (576)` vs `官方 Fourier-144` vs `VisionZip (144)`，同图同问跑 POPE popular + TextVQA + GQA。 | 零训练直接抓出 **“Dense 答对、Fourier-144 答错、VisionZip 答对”的真实案例**，用直观例子向导师证明痛点。 |
| **单卡 40–80 GB** | 扩到 `64/36` 槽并补上核心论文漏测的 **DocVQA / RefCOCO**；做同初始化、仅训 Projector 或 LoRA 的轻量对照（把 DCT vs AvgPool vs 改进算子放在同一起跑线）。 | 拆清“到底是 DCT 算子赢的，还是微调赢的”，跑出我们新想法的第一个受控涨点信号。 |
| **多卡** | 跑 *Braco* 官方两阶段重训栈（缺公开权重），正面与同训的 *QueCC / TokenPacker* 对打。 | 冲刺投稿级完整主表对比。 |

---

## 六、底层查证字典（写论文/查代码坑时再打开）

- **12 维全量卡片与横向总表**：[01-FOURIER-LANDSCAPE.md](landscape.md)
- **逐篇 Extra Idea 血统与 87 篇邻居命中榜**：[02-EXTRA-IDEA-GENEALOGY.md](method-genealogy.md)
- **任务热图、基线胜负格与 4 类死因**：[03-TASKS-AND-BASELINES.md](tasks-and-baselines.md) · [任务保留率热图](../reports/figures/task-retention.png)
- **开源仓库 commit SHA、7 组 Fourier 权重与实操避坑**：[04-REPRO-PLAYBOOK.md](../designs/reproduction-playbook.md)
- **原始可复算数据**：[2,085 条任务记录](../evidence/task-budget-ledger.tsv) · [1,674 条基线对比](../evidence/baseline-comparisons.csv)
