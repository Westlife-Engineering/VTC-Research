# V2 增量版图 · 渐进频谱理解面对哪些已发表方法

**最拥挤的三个部分是可变长表示、压缩感知后训练，以及多页先扫后读。** 对低分辨率概览追加文本或高清图、按问题给页面分配像素、对相同前缀复用缓存，都有实际系统。V2 只保留一个问题：在多页问答里，读入同等数量的增量信息时，显式有符号的正交系数相对训练充分的渐进空间表示，能否以更少的端到端成本恢复答案证据？文献给出了完整反例设计，目前没有本地结果。

| 要检验的说法 | 已有证据 | 对 V2 的约束 |
| --- | --- | --- |
| 适配语言模型后直接读 DCT | V1 的 Braco 有直读工作点。FLM 已对离散 DCT 符号进行因果概率建模。 | 不能把直读本身计为首创。FLM 的率是编解码比特，理解任务需另测。 |
| 后训练能减轻压缩损失 | EPIC 的共享教师，Sparsity Forcing 的多预算 rollout，SCOPD 的稀疏轨迹与全上下文教师。 | 同初始化、同教师与答案曝光、同实测成本配对。 |
| 跳过大部分页面的高开销 | LensVLM、Doc-REFRAG、Doc-V*、QV-PIC 均覆盖一部分或大部分用户体验。 | 预计算、冷启动、命中页展开、后续 decode 与缓存存量都要计费。 |
| 跨档复用先前缓存 | 严格因果、追加相同序列本就支持；还有跨轮和非前缀复用的专门研究。 | 同一协议也要交给空间残差、随机正交基和强学习前缀。 |
| 大模型天然更善于理解频率 | 既有视觉长度与模型规模研究显示任务间差异，分辨率和 OCR 尤其敏感。 | 同模型家族的三档交互与原生空间对照共同决定是否存在规模效应。 |

表中方法事实按所链接一手版本标 `primary-paper`。研究解释、拥挤度与对照选择为 `workspace-inference`。阅读深度为 `partial`，各行列出实际技术定位；筛查记录单列。检索截点 2026-12-01。复用的冻结单图基线、形变与经典变换见 [V1 表](01-LANDSCAPE-AND-PRIMITIVES.md)。

## 训练、可变长表示与多页系统

| 工作、版本与定位 | 算子、接口、训练成本与能复现的能力 |
| --- | --- |
| Efficient Multi-modal Large Language Models via Progressive Consistency Distillation，NeurIPS 2025 正式 PDF pp.4–8 §§3–5、p.19 Tables 6–7 | 同权重教师与学生在不同压缩率／层位前向；按课程改变两者难度。LLaVA 665k 指令 SFT，Table 6 约 12.2 h × 8 A100，即约 97.6 A100 GPU·h。Table 2 第二层起压、POPE 的 CUDA 时间，KV 数为工具估计。随机选择也从蒸馏受益。[EPIC](https://papers.nips.cc/paper_files/paper/2025/file/6518f9339196e172fa0ceef48a85543a-Paper-Conference.pdf#page=19) |
| SCOPD: Sparse-Context On-Policy Self-Distillation for Efficient Vision-Language Models，预印本 v1，§§3.2–4.3、App.G Table 9 | 7B 上从稀疏视觉上下文采样，较全上下文的教师为相同输出提供监督，SCOPD+ 选择视觉敏感位置。同文比较 EPIC、SFT、GRPO；报告 4×L40 约 14 h（约 56 L40 GPU·h）。全测成本与表内每样本 TFLOPs 分列。测试时保留底层剪枝器。[原文](https://arxiv.org/html/2609.34044v1#A7) |
| Doc-REFRAG: Rethinking Multimodal Document Retrieval-Augmented Generation，作者预印本 v1 §§4–5，App.E/J/K、Table 13 | 先压缩空间块，通过问题条件的选择器将命中块展开为原细粒度特征，随后读混合序列。三阶段各两轮，8×RTX 3090；7B LoRA 的多图训练逾 1.1M 对，GRPO 组大小 8，冻结 7B 评奖励。总时长未报告。给出 top-20 检索集合下的计时和任务分数。[原文](https://arxiv.org/html/2608.30163v1#A11) |
| Visual Tokens on Demand: Visual Budgeting for Scalable and Efficient Multi-Image Reasoning in Multimodal LLMs，预印本 v1 §§2.1–2.3、3，App.A | 问题与图像集合先决定各图空间分辨率，随后送入宿主；可在视觉塔前节约算力。离线产生多档标签要计额外 VLM 调用。作为一次分配预算的强基线进入 MuirBench。[原文](https://arxiv.org/html/2610.18858v1#S2) |
| FLM: Frequency-Aware Language Models for Generative Image Compression，预印本 v1 pp.3–6 §III | 按宏块把量化的 DCT 系数序列化，加系数词表，微调 LLM 对其做因果熵建模，用算术编码和重建评估。多码率模型已经消费频率符号；理解任务读出的连续语义特征、答案质量与物理缓存是另外的检验。[原文](https://arxiv.org/pdf/2608.28687v1#page=4) |
| Sparsity Forcing: Reinforcing Token Sparsity of MLLMs，ICLR 2026 正式 PDF pp.4–6 §§3.2、4、p.13 Alg.1/2 | 不同预算 rollout，用答案和条件稀疏奖励更新；推理固定 p=.975，按层选 token。7B Qwen2.5 与 LLaVA-Video 两套配方分别是 883、164 A100 GPU·h。§3.2 实现保留全量 KV，解码动态取子集；附录 Alg.1 描述 token 级稀疏 prefill 和压缩存储。所列显存、活跃 KV 与物理存储按测量边界解释。[正式版](https://proceedings.iclr.cc/paper_files/paper/2026/file/fc034d186280f55370b6aca7a3285a65-Paper-Conference.pdf#page=5) |
| LensVLM: Selective Context Expansion for Compressed Visual Representation of Text，NeurIPS 2026，作者 v4 pp.3–7、App.B Tables 7–8、App.D | 从压缩页面调用 Expand 取得原文；原生文档另比 OCR 与高分图。在 MMLongBench-Doc，原图 57.5，15× 时总览 31.1、Zoom 41.9。LLM SFT 后 DAPO；8 B200，15k、每 prompt 16 个 rollout；总工时未报。跨轮 prefix caching，cached 行另含离线渲染。长文本 15× 的额外 prefill 为 0.13 s，冷渲染总 2.83 s、预渲染 2.52 s，全文本 3.62 s；短文本 5× 的总延迟方向相反。文本渲染计时与原生文档质量为不同实验。[作者 PDF](https://arxiv.org/pdf/2605.07019v4#page=7) · [效率表](https://arxiv.org/html/2605.07019v4#A2) |
| Doc-V*: Coarse-to-Fine Interactive Visual Reasoning for Multi-Page Document VQA，ACL 2026，正式 PDF pp.3–4 §§3.2–3.3、p.16 App.D | 总览＋按文本检索页或按索引取页（§3.3、App.B Alg.1），按需追加预计算的高分 merger 特征，描述缓存 ViT→merger 输出，是否逐层原样保留语言 KV 待单独检验。SFT 9,019 条轨迹、三轮；GRPO 2,048 样本、每组 8、三轮，另有难度筛分；8 A100 80 GB，时长未报。作为原生文档外部强系统。[正式版](https://aclanthology.org/2026.acl-long.2129.pdf#page=3) |
| GRIP-VLM: Group-Relative Importance Pruning for Efficient Vision-Language Models，预印本 v1 pp.5–7 | 冻结宿主训 scorer，dense teacher、稀疏课程与任务／压缩联合 GRPO；G=16、10 epochs，无可核总 GPU·h。压缩感知后训练本身已有更接近的组合对手。[原文](https://arxiv.org/pdf/2605.13375v1#page=5) |
| FreshMem: Brain-Inspired Frequency-Space Hybrid Memory for Streaming Video Understanding，作者标 NeurIPS 2026，v2 §§3–4、App.Table 6 | 视频记忆使用增量 DFT，残差控制重建或保留内容。AVA 子集有额外显存、处理时间成本；视频时间序列与多页的增量语言 KV 分列。[原文](https://arxiv.org/html/2602.01683v2#S3) |
| MARC: Memory-Augmented RL Token Compression for Efficient Video Understanding，ICLR 2026，v3 pp.5–8、14–15 §§3.2、4、App.B | C-GRPO 用 64 帧教师对 1 帧量学生，5k 视频、G=8。所查 RL 配方无总时长；4 H100 对应另列的 SFT。视频时间合并和单次推理取证分开。[正文](https://arxiv.org/pdf/2510.07915v3#page=6) |
| AdaptVision: Efficient Vision-Language Models via Adaptive Visual Acquisition，CVPR 2026，正式 PDF pp.4–8 | 7B 先看 25% 槽的缩图，一次可选局部 crop，DTPO 每题 16 candidates，按工具与回答分配奖励。缩图天然节约首轮视觉编码；原方法总 GPU·h 未核。[正文](https://openaccess.thecvf.com/content/CVPR2026/papers/Lin_AdaptVision_Efficient_Vision-Language_Models_via_Adaptive_Visual_Acquisition_CVPR_2026_paper.pdf#page=6) |
| Language-Guided Token Compression with Reinforcement Learning in Large Vision-Language Models（TPRL），预印本 v1 pp.4–10 | 50k 示范轨迹、PPO 最多三步，部署一次输出按题裁减的概率。理论 FLOPs、实际墙钟和训练成本各记。未核 GPU·h。[全文](https://arxiv.org/pdf/2603.13394v1#page=9) |
| FlexTok: Resampling Images into 1D Token Sequences of Flexible Length，ICML 2025；作者 v2 §§3.1–3.3、App.A.2/C | 因果 register、FSQ、nested dropout，1–256 个生成用离散 token；主配方按幂次取长度，能截前缀。App.C.2 的 tokenizer 训练口径为 200B VAE patch tokens。VAE、tokenizer、下游生成模型分别训练；生成 AR 的曝光不能当作 VQA 适配成本。[正式入口](https://proceedings.mlr.press/v267/bachmann25a.html) · [作者全文](https://arxiv.org/html/2502.13967v2#S3) |
| An Image is Worth 32 Tokens for Reconstruction and Generation（TiTok），NeurIPS 2024 正式 PDF pp.4–7 | 学习固定数量的一维潜变量、两阶段训练；32 个 token 用于重建与生成。App.A p.15 将 L-32 的 tokenizer（64×74 h）和生成器（32×12 h）分别计账，均为 A100-40GB。固定数量的模型与 FlexTok 单模型可截前缀分别登记。[正文](https://proceedings.neurips.cc/paper_files/paper/2024/file/e91bf7dfba0477554994c6d64833e9d8-Paper-Conference.pdf#page=5) |
| HieraTok: Multi-Scale Visual Tokenizer Improves Image Reconstruction and Generation，预印本 v1 pp.4–7 §§3–4 | 多尺度 VAE latent、scale-causal/independent attention、多尺度 RGB 监督，重建指标间存在取舍。见 100 epochs 消融，未核总 GPU·h。可借鉴分层因果监督。[全文](https://arxiv.org/pdf/2509.23736v1#page=5) |
| Catch Missing Details: Image Reconstruction With Frequency Augmented Variational Autoencoder（FA-VAE），CVPR 2023，v2 pp.3–6 | 在编码器与解码特征之间做 DFT，用频谱损失训练重建；视觉瓶颈仍是 VQ 码。属于频域监督先例。[正文](https://arxiv.org/pdf/2305.02541v2#page=4) |
| ViQ: Text-Aligned Visual Quantized Representations at Any Resolution，作者标 ECCV 2026，v2 pp.4–5、9、16–17 | SigLIP2 教师对齐，原生长宽、渐增像素、量化，可离线提码；语言 SFT 加速与 tokenizer 的首次训练/编码工时分账。[正文](https://arxiv.org/pdf/2606.27313v2#page=9) |
| Stateful Visual Encoders for Vision-Language Models，预印本 v1 pp.3–7、23 | 视觉塔用既有图像状态条件化当前图，引入 stop-gradient，8 H100/FSDP SFT。抽取顺序会影响表示；训练时长未取得。[正文](https://arxiv.org/pdf/2606.04433v1#page=3) |
| Can Visual Input Be Compressed? A Visual Token Compression Benchmark for Large Multimodal Models（UniPruneBench），作者 v2 pp.3–8 | 比较三架构族和多种方法，区分算子、prefill、总时间；OCR 的退化和随机保留的竞争力要求以任务和随机对照分开验收。[正文](https://arxiv.org/pdf/2511.02650v2#page=8) |
| MixTok，预印本 v1 pp.3–8、21–22；VisCo，ACM MM 2026，v2 pp.4–5、8 | 前者的 1D 全局表示加稀疏 2D 细节用于重建；后者让视觉内容先经过语言层，再以 memory token 的逐层 KV 供 decoder 读取。分别压缩“先概览再补”和“视觉作为 KV 前缀”的新颖性。[MixTok](https://arxiv.org/pdf/2610.13181v1#page=7) · [VisCo](https://arxiv.org/pdf/2607.12756v2#page=4) |
| AVIR，预印本 v1 pp.3–6；A Table Is Worth 64 Tokens，作者 v2 pp.3–8 | 前者在多页文档上按题自定检索页数。后者对多表先极低分辨率粗看再原分辨率读，发现过强输入压缩会拉长 CoT。二者为页检索、降像素强对照。[AVIR](https://arxiv.org/pdf/2601.11976v1#page=4) · [多表方法](https://arxiv.org/pdf/2608.26949v2#page=6) |
| DocSEAM: Bidirectional Cross-Page Encoding for Multi-Page Document Understanding，预印本 v1 §§3–4、App.G | 跨相邻页双向编码再保留中心页槽；新增页可能改写邻页语义。等数据与同 FLOPs 伪邻页对照提示，多页 SFT 的收益须逐任务检查。[全文](https://arxiv.org/html/2611.34420v1#S3) |

训练与多页表按合并行中的不同论文仍各计一项，共收录 25 项。Doc-REFRAG 已有 [EMNLP 2026 主会正式记录](https://aclanthology.org/2026.emnlp-main.377/)，表中以所核作者版定位成本。总 GPU·h 未报告与未核到相应附录的情况分开记；外部系统的论文自报成本均非本地测量。

## 架构、规模与缓存的 12 项增量原语

| 工作与版本 | 阅读定位、可迁移的机制及界限 |
| --- | --- |
| LLaVA-UHD v3: Progressive Visual Compression for Efficient Native-Resolution Encoding in MLLMs，预印本 v1 | §§3.1–3.2 Fig.4，§4.1 Table 1。在 ViT 多个深度按 2×2 窗聚合，起点为均值，可同时减少视觉塔与 LLM 计算。论文主配置约 32 A100×300 h，约 9,600 GPU·h 为算术换算；超出本路。逐层覆盖网格与推理中取得新证据有别。[全文](https://arxiv.org/html/2511.21150v1#S3) |
| HIVE: Hierarchical Pre-Training of Vision Encoders with Large Language Models，CVPR 2026 MMFM5 Workshop，作者 v2 | §§3.2–3.7、4.5–4.6。语言中间层经 cross-attention 读多层视觉信息，报告预训练收益；下游恢复常规拼接。消歧：另一同名 HIVE v3 §3.2 按递归步注入 ViT 层，属于循环视觉提示。[正式记录](https://openaccess.thecvf.com/content/CVPR2026W/MMFM5/html/Lee_Hierarchical_Pre-Training_of_Vision_Encoders_with_Large_Language_Model_CVPRW_2026_paper.html) · [Lee 等 v2](https://arxiv.org/html/2604.00086v2#S3) · [同名 v3](https://arxiv.org/html/2602.05359v3#S3) |
| HiDrop: Hierarchical Vision Token Reduction in MLLMs via Late Injection, Concave Pyramid Pruning, and Early Exit，预印本 v1 | §§3–4、Tables 1–2、App.G.4。晚注入、中段剪、末段退出，保留原有位置。在 7B 的 576→64 表行，64 是层均值。覆盖 2.7B、7B、13B；没有由此获得 32B 频率规律。[全文](https://arxiv.org/html/2602.23699v1#S4) |
| FastVLM: Efficient Vision Encoding for Vision Language Models，CVPR 2025、作者 v2 | §3.2 Figs.4–6、Tables 4–5。FastViTHD 分层编码器；在 0.5B、1.5B、7B 与多分辨率的对照中，1.5B 高分配置的视觉塔可主导 TTFT。前端缩图的耗时应单独计入。[正式入口](https://openaccess.thecvf.com/content/CVPR2025/html/Vasu_FastVLM_Efficient_Vision_Encoding_for_Vision_Language_Models_CVPR_2025_paper.html) · [全文](https://arxiv.org/html/2412.13303v2#S3) |
| Frequency-Aware Token Reduction for Efficient Vision Transformer，NeurIPS 2025 | 正式 PDF pp.3–6 §§3.2–4 Eqs.5–9。将注意力拆成均匀与残差项，根据列统计保留对高频有贡献的空间 token，剩余汇聚成 DC；分类骨干上的频域解释和显式系数流分别记。[正文](https://proceedings.neurips.cc/paper_files/paper/2025/file/30e15e5941ae0cdab7ef58cc8d59a4ca-Paper-Conference.pdf#page=3) |
| Inference Optimal VLMs Need Fewer Visual Tokens and More Parameters，ICLR 2025 SCOPE Workshop，作者 v2 | §§2–3 Eq.2、Figs.1–4。拟合 0.5/1.8/4/7B，14B 留出检验；多项推理任务倾向更大 LLM，OCR 受益于更多槽。分析侧重短回答且略去视觉塔，频域及长 CoT 须另测。[全文](https://arxiv.org/html/2411.03312v2#S3) |
| PaliGemma 2: A Family of Versatile VLMs for Transfer，作者 v1 | §3 Table 1、§4.1 Figs.3–4。共同视觉塔、3/10/28B，像素和槽随分辨率同增。不同预训练阶段的数据也变化；文档、图表与知识推理须分别分析。[全文](https://arxiv.org/html/2412.03555v1#S4) |
| s1: Simple test-time scaling，EMNLP 2025 | 正式 PDF pp.4–5（印 20278–20279）§§3.1–3.2。强制停止或延长文本思考，为比较外部固定预算和模型自选预算提供干预手段。视觉长度、生成长度应各自登记。[正文](https://aclanthology.org/2025.emnlp-main.1025.pdf#page=4) |
| AVIS: Adaptive Test-Time Scaling for Vision–Language Models，作者页标 NeurIPS 2026，v2 | §§3.2–5、Tables 1–4。先按 key 多样性选空间 token，再分配 CoT rollout，复用固定视觉 prefill。Table 3 单卡测的是共享 prefill 后的解码，端到端另计。[全文](https://arxiv.org/html/2606.11576v2#S4) · [作者页](https://avis-vlm.github.io/) |
| SGLang: Efficient Execution of Structured Language Model Programs，NeurIPS 2024 | 正式 PDF pp.4–5 §3、p.15 App.A。RadixAttention 复用最长相同前缀。新 token 仍读旧 KV，只有不变的历史满足精确复用条件；该原语适用于任何视觉表示。[正文](https://proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf#page=4) |
| Adaptive Visual KV Cache Reuse for Efficient Multi-Turn Iterative Multimodal Reasoning，预印本 v2 | §§3–5 Table 3。v1 曾题 Position Rebinding Cache Reuse。v2 对重复访问区域重绑 K 的位置并用当前推理信息调整 V，未覆盖之处重新编码；跨轮重新插入区域需要处理旧状态的上下文差异。[全文](https://arxiv.org/html/2606.26631v2#S3) |
| QV-PIC: Query-Aware Visual Position-Independent Caching for Efficient RAG Serving，预印本 v1 | Methodology Eqs.3–9、Fig.6。渲染文本块分别离线编译 72/120 DPI 的视觉 KV，在线全块低清、按查询升档最多四块。使用原文本检索；在线免去视觉编码仍有 KV 搬运、组装与查询处理。是真正带缓存的空间对手。[全文](https://arxiv.org/html/2608.12121v1) |

本表按主条目计，HIVE 两个同名来源用于身份消歧。上述研究既给出静态、低成本的反事实，也存在数千 GPU·h 的训练系统，V2 的主张须在各自可比的成本边界内检验。

