# 压缩到同一预算，哪些任务先掉分？

**Fourier-LLaVA 的八项均分在 144 槽时仍与 dense 同为 64.6，但 TextVQA 已由 58.2 降至 54.7。** 降到 36 槽，TextVQA 只保留该表 dense 分数的 87.6%，同一行的 POPE 保留 97.8%，SQA 为 103.3%。Braco 自己的训练与评测协议下也有类似分化：4 槽的 TextVQA 为 50.2/58.0，SQA 为 69.9/69.7。分母是原论文该任务的 dense 分数；要研究细节损失，应把读字、计数和定位逐项看。[Fourier v3 p.10 Table 3](https://arxiv.org/pdf/2508.06038v3#page=10) · [Braco v2 p.7 Table 1](https://arxiv.org/pdf/2609.35232v2#page=7)

![两篇单图主干论文共 64 个逐任务、逐预算分数与各自 576 槽 dense 分数之比](../reports/figures/task-retention.png)

图中每一格由原表的压缩分数除以**同篇、同底座、同列**的 dense 分数计算。两面板使用各自原表的任务顺序、提示和训练协议。数字为论文观测的派生比值（`primary-paper` 原分，`workspace-inference` 复算），不代表逐题保持正确的样本比例。MME、MM-Vet 等列均在各自量纲内相除。

**Qwen2.5-VL 的汇总分需要按列解读。** Fourier Table 4 报告作者 Avg 71.1→72.6。其余五个百分制任务里，POPE 和 RealWorldQA 上升，TextVQA、MMBench、MMStar 下降，五项合计 358.4→360.3。第六项 MME 从 2138.3 降至 2110.8。若对 MME 单调换算后与其余五项等权平均，均值增幅至多约 0.32 分，无法由展示列复算出 +1.5。下文保留作者 Avg，实际任务判断用原始逐列分数，聚合公式待核。[Fourier v3 p.11 Table 4](https://arxiv.org/pdf/2508.06038v3#page=11)

## 两张单图主表中的固定预算与平均配额

以同篇论文内的目标方法为视角，以下每一票是“相同底座、相同任务列、表中同一名义档”的一次对照，只计有值的原始指标，排除均分。Fourier 表的 PruMerge 32 对 36、ATP 88 对 64 均从此表剔除。跨预算重复出现的同一数据集会产生多票，因此胜负数用于描述这两张表，不能作为独立重复实验估计显著性。

| 目标论文 | 对手 | 目标胜 | 平 | 对手胜 |
|---|---|---:|---:|---:|
| Fourier Compressor | MQT-LLaVA | 28 | 1 | 3 |
| Braco | PruMerge | 32 | 0 | 0 |
| Braco | DivPrune | 32 | 0 | 0 |
| Braco | MQT-LLaVA | 31 | 0 | 1 |
| Braco | TokenPacker | 25 | 0 | 7 |
| Braco | Fourier-VLM | 26 | 0 | 6 |
| Braco | QueCC | 12 | 0 | 12 |

**另列名义配额对照。** Fourier 固定 144 槽，PruMerge+ 按图选择，原文的 25.0% 为六项任务平均。在两个底座的可见列上 Fourier 8 胜、0 平、2 负，两次负在 TextVQA。ATP-LLaVA 在 Fourier 表标为 144 的一组为 3 胜、0 平、2 负；原作的 144 是 32 个 decoder 层和评测样本的动态均值，ATP 与 LLM 在 665K 上 SFT 一轮。Fourier v3 §5.2 对免训的概述与两项被引原文冲突。F3 具有固定入口槽数对照的是 MQT 的前缀 queries，28 胜、1 平、3 负；其训练暴露仍需单列。[ATP 正式论文 §4.1–4.2、Table 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Ye_ATP-LLaVA_Adaptive_Token_Pruning_for_Large_Vision_Language_Models_CVPR_2025_paper.pdf#page=6) · [MQT 正式论文 §§3–4](../../../../../MLLM/raw/papers/efficiency/context-compression/MQT-LLaVA.pdf#page=4)

**QueCC 是极低预算下的强对手。** Braco 在 4 槽时的论文汇总指标为 91.2，QueCC 为 91.4；同配置单图 prefill 分别为 40.97 和 64.17 ms。Braco 附录说明所有主表压缩器均按预算重新训练，两阶段训练与评测脚本共用。Fourier 的 Table 3 则说明对手分数引自原论文，仅 MQT-LLaVA 的 TextVQA 由本篇补测。两张表支持的归因力度不同。[Braco v2 Table 1、App. J.5](https://arxiv.org/pdf/2609.35232v2#page=22) · [Fourier v3 Table 3](https://arxiv.org/pdf/2508.06038v3#page=10)

## 五类任务、底座与预算


覆盖 A1 的 **3 个变换主干和 10 个全文可读近邻**。SWIFT 的正式身份计入 11 个近邻，主表页与任务未知；TACT-KV、AttentionPack 单列。下表从原表逐任务计算 $100\times s_\mathrm{compress}/s_\mathrm{dense}$，展示同一工作、底座、预算与插点中各任务桶的范围。原分使用论文量表，数值单位及裁减位置见逐行账本。颜色按格内最低比率标记，🟥 <80%、🟧 80–<90%、🟨 90–<97%、🟩 ≥97%，使用未取整比率判色。单项即单任务，— 表示该设置的入表任务无相应观测。小数四舍五入。**原分和预算为 primary-paper，比率、分桶和解释为 workspace-inference。**

T1 通用感知与语义含 VizWiz、LLaVA-Wild、CHAIR/图像字幕及 MME 综合；T2 密集文字、文档与图表；T3 定位、计数和几何，RealWorldQA、HR-Bench、V*、XLRS 单列为细节/空间代理；T4 复杂多模态推理含 MMMU、MMStar、AI2D、MM-Vet、MathVista，其中部分是多技能综合分；T5 多图与视频，包括其 OCR、定位等子类。MME 独立 OCR、计数等切片可在消融中按子任务分桶。原表总体平均或无共同分母的设置均可在账本查询。CHAIR 的 Cs/Ci 与临床翻转率越低越好，显示原分和差值。

### 单图，物理视觉接口与 LLM 层内各自核算

| 工作与底座 | 裁减位置与名义预算 | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|
| Fourier · LLaVA-1.5-7B | 入口 256 槽 | 🟩 98.5–104.6 | 🟨 96.2 | — | 🟨 93.8 | — |
| Fourier · LLaVA-1.5-7B | 入口 144 槽 | 🟩 99.0–103.7 | 🟨 94.0 | — | 🟩 100.0 | — |
| Fourier · LLaVA-1.5-7B | 入口 64 槽 | 🟨 96.5–103.7 | 🟨 90.4 | — | 🟩 97.5 | — |
| Fourier · LLaVA-1.5-7B | 入口 36 槽 | 🟨 93.4–103.3 | 🟧 87.6 | — | 🟨 92.9 | — |
| Fourier · LLaVA-1.5-13B | 入口 144 槽 | 🟨 95.9–99.4 | 🟨 93.6 | — | 🟩 98.4 | — |
| Fourier · Qwen2-VL-2B | 入口均值 236 槽 | 🟩 100.4–101.2 | 🟨 96.4 | 🟩 100.3（代理） | 🟩 98.0 | — |
| Fourier · Qwen2.5-VL-3B | 入口均值 236 槽 | 🟩 98.7–100.7 | 🟩 98.1 | 🟩 107.9（代理） | 🟩 98.4 | — |
| Braco · LLaVA/Vicuna-7B | 入口 25 槽 | 🟨 92.4–100.4 | 🟨 90.2 | — | 🟨 92.7 | — |
| Braco · LLaVA/Vicuna-7B | 入口 16 槽 | 🟨 91.4–99.7 | 🟧 89.5 | — | 🟨 90.9 | — |
| Braco · LLaVA/Vicuna-7B | 入口 9 槽 | 🟧 89.3–100.0 | 🟧 88.1 | — | 🟧 86.0 | — |
| Braco · LLaVA/Vicuna-7B | 入口 4 槽 | 🟧 86.5–100.3 | 🟧 86.6 | — | 🟧 85.4 | — |
| Braco · 高分辨率 Vicuna-7B | 入口 2880→80 槽 | 🟨 96.9–105.9 | 🟧 89.4 | — | 🟨 95.5 | — |
| Braco · 自建 Qwen2.5-3B 语言骨干 | 入口 729/1024→16、3645→20 | 🟨 90.3–101.5 | 🟧 81.9–89.3 | — | 🟥 78.0–82.7 | — |
| AgilePruner · LLaVA-1.5-7B | 入口 32 槽 | 🟧 86.1–106.6 | 🟨 93.6 | — | — | — |
| AgilePruner · Qwen2.5-VL-7B | 视觉端名义 256 槽 | 🟨 96.5–98.8 | 🟥 78.2–90.4 | — | 🟨 97.0 | — |
| PruneSID · LLaVA-NeXT-13B | 入口 160 槽 | 🟧 88.6–94.0 | 🟧 88.2 | — | 🟩 100.6 | — |
| PruneSID · Qwen2.5-VL-7B | 入口保留 11.1% | 🟧 88.1–97.3 | — | 🟧 86.5–94.7（代理） | — | — |
| SpecFlow · Qwen2.5-VL-7B | 表列名义 64 槽 | 🟧 87.5–94.2 | 🟧 81.8 | — | — | — |
| CLSE · LLaVA-NeXT-7B | LLM 层内留 320 槽 | 🟨 96.2–99.6 | 🟧 80.1–90.8 | — | — | — |
| QViD · LLaVA-1.5-7B | LLM 层内均留 64 槽 | 🟥 71.9–103.3 | 🟧 84.1–95.4 | — | 🟨 94.6–97.0 | — |
| QViD · Qwen2-VL-7B | LLM 层内留 11.1% | 🟥 55.5–88.9 | 🟧 84.8 | — | 🟧 85.2–86.5 | — |
| SparseVLM · LLaVA-1.5-7B | LLM 层内留 64 槽 | 🟧 85.2–100.4 | 🟨 91.6 | — | 🟧 80.6 | — |

此表展示核心单图全部档和代表性近邻；展开热图含 80 个设置，归入 1–36／37–144／>144 三档，比例单独记录。入口均值、固定槽、动态目标和 LLM 层内后置槽的配额含义各自保留。METEOR 的层均槽单列：论文 Table 1 报 242/126 两档，Vicuna-7B 的 Text/Doc/Chart/OCR 原分依次为 71.1/71.4/65.6/533 和 69.4/67.9/64.3/517，同配置逐项目 dense 未列；Table 5 有同模型不做 decoder pruning 的 576 槽参照，OCR 组平均 65.5→63.4（96.8%，层均 126）。其 Table 2/3 用 EAGLE 或 Cambrian-1 作架构对照，参考比写在对照列。Braco Qwen2.5-3B 是 LLaVA 配置下的语言骨干替换，原生 Qwen3-VL 的可审证据在 MuKV 和缓存表示边界。 [METEOR 正式版 PDF pp.6–8](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_METEOR_Multi-Encoder_Collaborative_Token_Pruning_for_Efficient_Vision_Language_Models_ICCV_2025_paper.pdf#page=6) · [Braco v2 p.21 Table 8](https://arxiv.org/pdf/2609.35232v2#page=21) · [MuKV v1 p.13 Table 9](https://arxiv.org/pdf/2605.22269v1#page=13)

### 多图、视频、帧与缓存条目

| 工作 | 底座和预算单位 | 同源 T5 证据 |
|---|---|---|
| Fourier | LLaVA-1.5-7B 总视频槽均值 2304→288；Qwen2-VL-2B、Qwen2.5-VL-3B 3193→1328 | MVBench 平均分别 45.6→44.0（96.5%）、61.4→59.8（97.4%）、65.2→62.9（96.5%）。Qwen2.5 的计数 63.0→54.8（87.0%）、Ch 75.5→66.0（87.4%），Cog 56.0→57.5（102.7%）。LLaVA 的计数 37.0→40.5（109.5%），Pose 44.5→36.0（80.9%）。[v3 p.12 Table 6](https://arxiv.org/pdf/2508.06038v3#page=12) |
| FreshMem | Qwen2-VL-7B / InternVL2-2B 等，历史配置 SW=5、MFM=15、STM=40，保留 top-10% residual，采样率 1/16–1/4 | 无统一固定 dense 槽。对宿主原策略，Qwen2-VL-7B OVO-Bench 52.19→54.53，FAR 48.86→48.25，StreamingBench 69.00→74.20 但 CT 35.75→30.05；MLVU 54.9→57.3 但 AC 20.4→16.5。AVA 子集 45.63→47.42，同时原文计时总长 81→95 分钟、GPU 内存 17→20 GB。 [v2 pp.6–8、14–16 Tables 1–10](https://arxiv.org/pdf/2602.01683v2#page=6) |
| PruneSID / SpecFlow / CLSE / SparseVLM | Video-LLaVA 各自从 2048 出发；PruneSID 8×17=136、SpecFlow 455、CLSE 和 SparseVLM 各 194 | PruneSID MSRVTT 59.2→53.3，A-Net 43.1→43.1；SpecFlow MSVD/MSRVTT 70.8/57.5→70.3/56.5（评首 1000 题）；CLSE-M 的 GPT 判分平均 38.7→38.7，Gemini 判分 40.4→42.3；SparseVLM 平均 47.9→47.0，TGIF 18.9→14.9。宿主名字重复，各论文判分、题集和表内基线仍独立。 [PruneSID v2 p.8 T4](https://arxiv.org/pdf/2603.09480v2#page=8) · [SpecFlow v2 pp.7–8 T3](https://arxiv.org/pdf/2607.10640v2#page=8) · [CLSE v1 p.8 T4](https://arxiv.org/pdf/2606.24165v1#page=8) · [SparseVLM v4 p.7 T3](https://arxiv.org/pdf/2410.04417v4#page=7) |
| QViD | OneVision-7B / Video-LLaVA-7B；LLM 层内留 25%、15%、10% | OneVision 10% 时 MVBench 58.4→52.5（89.9%）；Video-MME Long 47.9→47.3（98.7%）。Video-LLaVA 10% 时 MVBench 42.9→39.5；Video-MME Long 32.4→33.2。 [v1 pp.8、19 Tables 3a、12](https://arxiv.org/pdf/2610.33215v1#page=8) |
| WFS-SB | OneVision/LLaVA-Video 8 帧；Qwen2.5/InternVL3 常用 32 帧，Qwen2.5 比较 16/32 | 对同帧数 uniform，LLaVA-Video-7B 8 帧的 Video-MME 56.2→61.7、MLVU 57.4→66.9、LVB 54.9→61.1。Qwen2.5-VL-7B 32 帧依次 61.2→64.4、59.7→70.4、58.9→64.4。16 帧 DWT 去除并用 raw gradient 时 Video-MME 61.9→61.2，MLVU 67.9→66.8。 [CVPR PDF pp.6–7（印 24057–24058）Tables 1–4](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Wavelet-based_Frame_Selection_by_Detecting_Semantic_Boundary_for_Long_Video_CVPR_2026_paper.pdf#page=6) |
| FlashCache | OneVision-1.5-8B、Qwen2.5-7B/32B；缓存条目 20%、10%、5% | Qwen2.5-VL-32B 5% 时，MileBench NH 27.19→8.29（30.5%），IR 18.17→26.33（144.9%），显示分项与低分母影响。Qwen2.5-VL-7B 5% 的 FAVOR 总分 40.91→30.71（75.1%）。 [v2 pp.6–8、13 Tables 1–5、7–9](https://arxiv.org/pdf/2511.16786v2#page=6) |
| MuKV | LLaVA-OneVision-0.5B/7B；每次问答 KV 8.3K，历史 59K/300 帧；另有 0.5 fps + 5.9K/30 帧 | 对 ReKV 12.5K/59K，7B StreamingBench 总分 62.3→64.4，CT 46.3→39.4；表中两代评审的旧 ReKV 分数分列。离线 Qwen3-VL-4B Video-MME All 62.5→63.6，表内原宿主用 768 帧，MuKV 用 0.5fps 和历史缓存。 [v1 pp.5–7、13–14 Tables 1–3、9、12](https://arxiv.org/pdf/2605.22269v1#page=6) |

### 任务内反例与未测项

- **T1，ScienceQA 的较平响应会掩盖其他感知项。** Fourier 36 槽时 ScienceQA 66.8→69.0（103.3%），同表 LLaVA-Wild 65.4→61.1（93.4%）。Braco 4 槽的 ScienceQA 69.7→69.9（100.3%），GQA 62.9→54.4（86.5%）。QViD Qwen2-VL-7B 留 11.1% 时，MME-Perception 1684.0→1420.1（84.3%），MME-Cognition 635.7→352.5（55.5%）。[Fourier v3 p.10 T3](https://arxiv.org/pdf/2508.06038v3#page=10) · [Braco v2 p.7 T1](https://arxiv.org/pdf/2609.35232v2#page=7) · [QViD v1 p.8 T2](https://arxiv.org/pdf/2610.33215v1#page=8)
- **T2，TextVQA、ChartQA、OCRBench 的损伤幅度各异。** Fourier 7B 的 TextVQA 58.2→56.0/54.7/52.6/51.0 对应 256/144/64/36；Braco 25/16/9/4 槽从 58.0 降到 52.3/51.9/51.1/50.2。AgilePruner Qwen2.5-VL-7B 名义 256 槽时，TextVQA 82.1→74.2（90.4%）、ChartQA 77.5→62.4（80.5%）、OCRBench 84.1→65.8（78.2%）。CLSE LLaVA-1.5-7B 的 OCRBench 在 192 槽为 29.7→30.1，64 槽为 29.7→25.1。QViD 同为 LLaVA 64 层内槽时 TextVQA 58.2→55.5，OCRBench 31.5→26.5。核心单图表的同源 OCR/文档证据限 TextVQA；DocVQA、ChartQA、InfoVQA、OCRBench 未列。FreshMem 另测视频 OVO-Bench 的 OCR 子项 69.13→77.18。 [Fourier v3 p.10 T3](https://arxiv.org/pdf/2508.06038v3#page=10) · [Braco v2 p.7 T1](https://arxiv.org/pdf/2609.35232v2#page=7) · [Agile p.20 T16](https://openreview.net/pdf?id=2NLkhPex1M#page=20) · [CLSE v1 p.6 T1](https://arxiv.org/pdf/2606.24165v1#page=6) · [QViD v1 pp.7、18 T1/T10](https://arxiv.org/pdf/2610.33215v1#page=18) · [FreshMem v2 p.16 T8](https://arxiv.org/pdf/2602.01683v2#page=16)
- **T3，极低入口槽的独立定位和计数证据缺失。** Fourier Qwen2.5-VL-3B 的 RealWorldQA 59.6→64.3，采用 236 平均入口槽；缓存路线 FlashCache 的 V* 80.23→79.66、HR-Bench 70.75→72.38，采用 5% KV 配额。PruneSID Qwen2.5-VL-7B 的 HR-Bench-8K 68.1→58.9，XLRS 47.1→44.6，采用 11.1% 保留。AgilePruner p.7 T4 在 64 槽的 MME Position/Count 比较两种剪枝配置，但原表未给各测试切片的 dense。核心单图表未列 RefCOCO 系列、TallyQA、CountBench、CV-Bench、Blink。 [Fourier v3 p.11 T4](https://arxiv.org/pdf/2508.06038v3#page=11) · [FlashCache v2 p.7 T3](https://arxiv.org/pdf/2511.16786v2#page=7) · [PruneSID v2 p.19 T12](https://arxiv.org/pdf/2603.09480v2#page=19) · [Agile p.7 T4](https://openreview.net/pdf?id=2NLkhPex1M#page=7)
- **T4，混合推理榜与数学题需各列。** Fourier LLaVA-1.5-7B 的 MMMU 在 256/144/64/36 槽为 33.1/35.3/34.4/32.8，dense 35.3，预算与分数在这组内非单调。Braco 4 槽 MM-Vet 32.8→28.0（85.4%），其 Qwen2.5-3B 3645→20 槽设置为 37.8→29.5（78.0%）。FlashCache Qwen2.5-VL-7B 10% KV 的 MathVista 68.2→52.6（77.1%），同文 MMMU 53.18→53.18。核心单图表未列 MathVista、MMMU-Pro 或有对照的长链 CoT 诊断。Fourier v3 p.11 T4 的 Qwen2.5 六任务 Avg 71.1→72.6 按作者报值登记。其余五列合计仅增 1.9，MME 2138.3→2110.8，单调变换 MME 加六列等权平均最多增约 0.32，原表 Avg 的归一化和权重公式尚未闭合。 [Fourier v3 pp.10–11 Tables 3–4](https://arxiv.org/pdf/2508.06038v3#page=10) · [Braco v2 pp.7、21 Tables 1、8](https://arxiv.org/pdf/2609.35232v2#page=21) · [FlashCache v2 pp.7、13 Tables 2、9](https://arxiv.org/pdf/2511.16786v2#page=13)
- **T5，时空总分覆盖不到每类长时上下文。** Fourier 的视频实验限 MVBench，Braco 主表为单图，FreshMem 补流式和部分离线视频。LongVideoBench 来自 WFS-SB；MileBench 来自 FlashCache。比率的分母包括同表单任务 dense、同帧 uniform、历史策略或不同采样协议，各自解释。 [Fourier v3 p.12 T6](https://arxiv.org/pdf/2508.06038v3#page=12) · [FreshMem v2 pp.6–8 Tables 1–5](https://arxiv.org/pdf/2602.01683v2#page=6) · [WFS CVPR p.6 T1](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Wavelet-based_Frame_Selection_by_Detecting_Semantic_Boundary_for_Long_Video_CVPR_2026_paper.pdf#page=6)

### 逐论文任务覆盖

✓ 表示主文结果表或补充的结果表包含该桶。括号给出特定覆盖边界，消融中才出现的子项另注。计数单位为论文身份。范围内主干按 T1–T5 分别覆盖 2/2/1/2/2 个工作，10 个可读近邻分为 7/7/2/6/8。以备选高分辨率综合榜代替专门空间任务的观察限在代理列。

| 论文 | T1 通用 | T2 文字文档 | T3 空间定位计数 | T4 复杂推理 | T5 多图视频 | 主结果 PDF 页 |
|---|---|---|---|---|---|---|
| Fourier | ✓ | TextVQA | RealWorldQA 代理 | MMMU/MMStar | MVBench | pp.10–12 T3、T4、T6 |
| Braco | ✓ | TextVQA | — | MM-Vet 综合 | — | pp.7、21 T1、T8 |
| FreshMem | — | — | — | — | OV-Bench、OVO-Bench、StreamingBench、MLVU、MVBench | pp.6–8、14–16 T1–10，T7 为预算 |
| FlashCache | — | — | V*、HR-Bench 代理 | MMMU、MathVista | MileBench、MUIRBench、FAVOR | pp.6–8、13 T1–4、8–9 |
| MuKV | — | — | — | — | VStream-QA、StreamingBench、MLVU、EgoSchema、Video-MME | pp.6、13–14 T1、9、12 |
| AgilePruner | ✓ | TextVQA/ChartQA/OCRBench | 消融 MME Position/Count | AI2D | — | pp.9–10、19–20 T7–8、14–16 |
| PruneSID | ✓ | TextVQA | HR-Bench-8K、XLRS 代理 | MMMU | TGIF、MSVD、MSRVTT、ActivityNet | pp.7–8、18–19 T1–4、9–12 |
| SpecFlow | ✓ | TextVQA | — | — | MSVD、MSRVTT | pp.6、8 T1–4 |
| CLSE | ✓ | TextVQA/OCRBench | — | — | TGIF、MSVD、MSRVTT、ActivityNet | pp.6–8、21–22 T1–4、9–11 |
| QViD | ✓ | TextVQA/ChartQA/OCRBench | — | AI2D、MMMU、MMMU-Pro | MVBench、Video-MME | pp.7–8、18–20 T1–3、10–14 |
| WFS-SB | — | — | — | — | Video-MME、MLVU、LongVideoBench | pp.6–7 T1–2、Fig.3 |
| SparseVLM | ✓ | TextVQA | — | MM-Vet 综合 | TGIF、MSVD、MSRVTT、ActivityNet | pp.6–7 T1–3、Fig.4 |
| METEOR | ✓ | TextVQA、DocVQA、ChartQA、OCRBench | — | AI2D、MMMU | — | pp.6–7（印 21497–21498）T1–3 |
| SWIFT | 未获原表 | 未获原表 | 未获原表 | 未获原表 | 未获原表 | 出版章公开预览 |

跨 13 篇已核的主表与补充结果表，InfoVQA、RefCOCO 系列、TallyQA、CountBench、CV-Bench、Blink 未见独立数值。按论文表分出的 MME、MVBench、OVO、FAVOR 子项在相应协议内解释。缺测只说明本轮查阅范围。 [SWIFT 出版章](https://link.springer.com/chapter/10.1007/978-3-032-37553-7_3)


### 缓存表示边界

| 工作 | 预算与主结果 | 关键消融 |
|---|---|---|
| TACT-KV | 视觉 KV 的 1/2/3/4 bit 每标量、与同宿主 bf16 比。Video-MME 无字幕，1 bit 时 Qwen2.5-VL-7B 60.00→57.15（95.3%），Qwen3-VL-8B 72.33→67.56（93.4%），OneVision-7B 59.26→55.63（93.9%），VideoLLaMA3-7B 65.19→62.00（95.1%）。医疗数据是相对 bf16 的宏平均决策翻转率，1 bit Hulu-Med 7B 的 RSNA-ICH / CT-RATE 为 6.08% / 10.44%。 | Hulu-Med 7B 的 RSNA-ICH 1 bit 3 轴 DCT+频率分配 6.08%，去 DCT 42.20%，3 轴 DCT+匀分 25.76%；这三个值为翻转率。 [v1 pp.6、8–9 Tables 1、4–5](https://arxiv.org/pdf/2611.07593v1#page=6) |
| AttentionPack | KV 因子秩与缓存字节。LLaVA-1.5-7B full→rank32，A-OKVQA 76.64→75.91，OCR-VQA ROUGE-L 51.05→51.69，MMMU 34.68→32.79。Qwen3-VL-8B-Instruct rank64，MMMU 69.6→67.9（97.6%），作者报缓存缩小 3.17×。 | LLaVA-1.5-7B 的 OCR-VQA，cache 从 10.50GB 到 3.28GB（rank128/128）时 51.05→52.51，rank16/16 时 48.44（1.14GB）。4 bit 和 eviction 在 T4 表各列。 [CVPR PDF pp.5–7（印10486–10488）Tables 1–5](https://openaccess.thecvf.com/content/CVPR2026/papers/Ilhan_Attention-aware_Inference_Optimizations_for_Large_Vision-Language_Models_with_Memory-efficient_Decoding_CVPR_2026_paper.pdf#page=5) |

### 原表回查提醒

- 账本收录作者方法、核心 Fourier 对照行和关键消融。其余同表竞争方法由高频基线部分处理。图中无标注的连续曲线保留原定位与任务覆盖。FlashCache v2 p.6 Fig.5 对 Qwen2.5-VL-7B 扫 80/60/40/20/10/5% KV，在 ImageNeedleInAHaystack、ALFRED、CLEVR-Change、TextNeedleInAHaystack 诊断；SparseVLM v4 p.7 Fig.4 扫 Mini-Gemini 的 POPE、TextVQA、GQA；WFS p.6 Fig.3 扫 8/16/32/64 帧。 [FlashCache v2 p.6](https://arxiv.org/pdf/2511.16786v2#page=6) · [SparseVLM v4 p.7](https://arxiv.org/pdf/2410.04417v4#page=7) · [WFS CVPR p.6](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Wavelet-based_Frame_Selection_by_Detecting_Semantic_Boundary_for_Long_Video_CVPR_2026_paper.pdf#page=6)
- SpecFlow v2 p.8 Table 2 caption 写 Video QA，列头和正文 §5.2 指向 LLaVA-NeXT 图像任务，真实视频是 Table 3。PruneSID v2 p.10 Table 7 的 NeXT 预算标题 128/64/32 与 p.8 Table 2 的静态分数对应的 640/320/160 有差异，预算矩阵使用 Table 2；主表和消融中的个别原分也分别按来源保留。Agile p.20 Table 16 的 512/1225 与旁印 60.5% reduction 不一致，记作者名义数字 512 与 1225。 [SpecFlow v2 p.8](https://arxiv.org/pdf/2607.10640v2#page=8) · [PruneSID v2 pp.8–10](https://arxiv.org/pdf/2603.09480v2#page=8) · [Agile p.20](https://openreview.net/pdf?id=2NLkhPex1M#page=20)
- 端到端表现与消融汇总分保留各自协议。Braco 9 槽混合 c2s5 的汇总 93.2 对纯 DCT c3s0 的 89.8、仅空间 c0s9 的 92.0，Fig.5 无八项单独原分。另见 v2 p.20 Table 6 的 c2s0（4 槽，85.7）及 c0s5（5 槽，88.2），与 9 槽 c2s5 的差值同时改变了槽数；等 9 槽的成分对照取 Fig.5a。CLSE 的 2D/3D FFT 对比用同预算 194 槽，四个视频 QA 的平均准确率在 Gemini 评审下为 39.2 vs 28.2，在 GPT 评审下为 35.7 vs 26.5；两组评审各用同表自身的 dense。SpecFlow Fig.2–3 把 kNN、token attention 和 quadtree、Top-K 并列，TextVQA 分别见 54.9/50.3 和 54.9/51.3。图中完整方法的 GQA/TextVQA 55.3/54.9 与 Table 1 的 64 槽相同，本稿据此定位图中预算。 [Braco v2 p.9 Fig.5](https://arxiv.org/pdf/2609.35232v2#page=9) · [CLSE v1 p.19 T6](https://arxiv.org/pdf/2606.24165v1#page=19) · [SpecFlow v2 p.7 Figs.2–3](https://arxiv.org/pdf/2607.10640v2#page=7)


## 高频对手、胜负与来源


在 13 篇可读的六会核心与近邻中，FastV 和 PruMerge 家族各被 7 篇主表用作对照。只有 PruMerge 同时在两篇单图变换核心中出现。FastV 的 7 次来自谱信号剪枝等近邻。把两数都解释成“固定低通击败了 7 次”会改变观察对象。[Fourier v3 p.10 Table 3](https://arxiv.org/pdf/2508.06038v3#page=10) · [Braco v2 p.7 Table 1](https://arxiv.org/pdf/2609.35232v2#page=7)

### 主表发生矩阵

表的行名与数字取自原文（primary-paper），下列归并、计数及胜负方向为 workspace-inference。分母为 3 个变换核心与 10 个可读近邻。SWIFT 全文欠缺，不给它填零。主排名计有名称的压缩、选择、合并或视频记忆对手。每篇对同一算法家族计一次，同时给出不同正文主比较质量表的个数。不同预算、不同模型大小在同一张表不重复计。只在补充表中出现的方法另列。Dense/vanilla、宿主或另一个完整基础模型的参照板另记，可列出其中跨论文的 LongVA。PruMerge/PruMerge+ 按论文身份合为一家，A7/A8 明印加号。F3 的 7B/13B、144 槽行虽印 PruMerge，按全部已报告指标与原作核对后均对应 PruMerge+；7B 的 32 槽行对应基础 PruMerge。图像结果用 665K、1 epoch 的 LoRA，32 槽的 TextVQA 56.0 对应 w/LoRA，原文 w/o LoRA 为 54.0。[PruMerge ICCV 正式版 p.6 Table 1、p.8 Table 6](../../../../../MLLM/raw/papers/efficiency/context-compression/LLaVA-PruMerge.pdf#page=6)。VisionZip-Dyn 与 VisionZip 同家，胜负侧主用固定档。PDrop=PyramidDrop；FVStream=Flash-VStream（MuKV Ref.57）。WFS-SB 是帧选择，FlashCache/MuKV 删除或检索原缓存条目，它们各自的表仍纳入发生统计。TACT-KV 和 AttentionPack 的表示单位分别为 bit 和因子秩，单列在后。

| ID 前缀 | 版本、表号和实验宿主 | 数据从哪里来，怎么比较 |
|---|---|---|
| F | Fourier v3 p.10 T3，LLaVA 1.5 7/13B；p.11 T4，Qwen2/2.5 | LLaVA 先仅训 projector，再训 projector 与 LLM LoRA；Qwen2/2.5 更新视觉塔、merger 与 LLM。T3 的 Fourier 行使用适配后权重，PruMerge 等对手按各论文既有配置转引，未与 Fourier 匹配训练暴露。T3 引用各基线原文结果，唯一新测的既有方法分数是 MQT 的 TextVQA；T4 只有各自 dense 与压缩臂。K=32/36、64/88 两对不计等槽胜负。 [v3](https://arxiv.org/pdf/2508.06038v3#page=10) |
| B | Braco v2 p.7 T1，LLaVA 1.5 7B | App. J.5 pp.22–23 说明表内每种压缩器在每个 K 用同一两阶段流程重新训练、评测。Fourier-VLM 是他们的逐档重训行。25 槽 QueCC 缺格因原生网格不支持。 [T1](https://arxiv.org/pdf/2609.35232v2#page=7) · [J.5](https://arxiv.org/pdf/2609.35232v2#page=22) |
| FM | FreshMem v2 pp.6–8 T1–4，OV、OVO、Streaming、MLVU/MVBench | Qwen2-VL-7B、InternVL2-2B 的宿主原策略/加记忆可逐一配对；其余多为异构在线/离线模型。T3 另有 ViT/projector/LLM 微调，不与免训合并。 [v2](https://arxiv.org/pdf/2602.01683v2#page=6) |
| FC | FlashCache 正式 pp.6–7 T1–4，OneVision、Qwen2.5 多图/视频/高分 | ρ 为 KV 条目留存率；OOM 保留缺测，不能视为 0 分。T2/T3 的两个比例是不同条件；T4 同架构同率可比。 [正式稿](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Revisiting_Multimodal_KV_Cache_Compression_A_Frequency-Domain-Guided_Outlier-KV-Aware_Approach_CVPR_2026_paper.pdf#page=6) |
| M | MuKV 正式 p.6 T1；p.7 T5 是额外的受控消融 | T1 的 0.5/7B ReKV 与相同宿主的 MuKV 分开配对；只用当前 judge 块，旧 GPT-3.5-turbo-0613 灰行不重复。每 300 帧储存 59K，推理读入 12.5K/8.3K。T5 按表另记 5.9K，不拿来修改 T1 的数。 [正式稿](https://openaccess.thecvf.com/content/CVPR2026/papers/Xiao_MuKV_Multi-Grained_KV_Cache_Compression_for_Long_Streaming_Video_Question-Answering_CVPR_2026_paper.pdf#page=6) |
| A | AgilePruner ICLR pp.9–10 T7–8，LLaVA 1.5 7B | §5 固定预训练权重、temperature=0；训练集均值用于有效秩门槛校准。T7 的 T1/T2 和 T8 的 CHAIR 均计；T8 越低越好的两项和 recall 分开，生成长度只作诊断。 [会议版](https://openreview.net/pdf?id=2NLkhPex1M) |
| S | PruneSID v2 pp.7–8 T1–4，LLaVA 1.5/NeXT、Mini-Gemini、Video-LLaVA | T1 Early Cmp 标注入口与层内，固定档作主对照。Dyn 是每个 benchmark 平均匹配，在不同图像上改变 K。App. A.1 L20 上同机重测 VisionZip 是效率协议，线性折算 A800 的量不作实测。 [v2](https://arxiv.org/pdf/2603.09480v2#page=7) |
| H | SpecFlow v2 pp.6、8 T1–4，LLaVA 1.5/NeXT、Video-LLaVA、Qwen2.5-VL | T2 表注写 Video QA，第一行列头、宿主和正文显示实际是 NeXT 图像题；T3 才是 455 视频槽。H1/FastV 部分行与 S1、Q1 的公开数值重合，各表保留一次，独立运行数未知。 [v2](https://arxiv.org/pdf/2607.10640v2#page=8) |
| C | CLSE v1 pp.6–8 T1–4，LLaVA 1.5、Qwen2-VL、NeXT、Video-LLaVA | T4 在相同裁剪配置下另报告 GPT-4o-mini 与 Gemini-2.5-Flash；按裁后是否合并，将硬剪对 CLSE、SparseVLM 对 CLSE-M。原文附录的复跑说明和每行是否与旧跑同一份预测应分开；C1/192 FastV 的 POPE/SQA 打印为 67.3/67.1，H1/192 为 64.8/67.3，均依各自表头。 [v1](https://arxiv.org/pdf/2606.24165v1#page=6) |
| Q | QViD v1 pp.7–8 T1、T2、T3(a)，LLaVA 1.5、Qwen2-VL、LLaVA-OV | §4.1 明说六个既有方法的值取自 V²Drop 论文；作者仅自行复跑 V²Drop。T1 是平均保留槽数，T3(b) 是计算量。 [v1 §4.1](https://arxiv.org/pdf/2610.33215v1#page=6) |
| W | WFS-SB 正式 p.6 T1，LLaVA-OV/Video、Qwen2.5-VL、InternVL3；p.7 T2 | T1 星号为报告数，匕首、双匕首按表注区分作者实验与需训练的方法（实际符号见原表）。四体系用 8 或 32 帧，A.I.R. 是 ≤32 的动态方案；T2 加 WFS 的对照为宿主采样。 [正式稿](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Wavelet-based_Frame_Selection_by_Detecting_Semantic_Boundary_for_Long_Video_CVPR_2026_paper.pdf#page=6) |
| V | SparseVLM v4 pp.6–7 T1–3，LLaVA 1.5、Qwen2-VL、Video-LLaVA | T1 逐方法列原始和归一化两行，只计原始；T2 的动态输入和 600/500/400 为宿主自比，T3 取 194 槽的各视频 QA 准确率。 [v4](https://arxiv.org/pdf/2410.04417v4#page=6) |
| E | METEOR 正式 pp.6–7 T1–3，多视觉塔 Vicuna/Llama3 | T1 有训练集规模/分辨率不同的整模；T2 的竞争方法装在 EAGLE 上，EAGLE† 官方实现由作者在 Ascend 910B 重跑，METEOR 的 242 为自适应平均、其余 256。T3 用 Cambrian-1 配置，324 均值、576、2880 不能并为等 K。 [正式稿](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_METEOR_Multi-Encoder_Collaborative_Token_Pruning_for_Efficient_Vision_Language_Models_ICCV_2025_paper.pdf#page=7) |

矩阵中每一项代表该比较方法真正出现的正文主表。例如 H1–H4 同一篇，只增加 1 次论文频数。成对胜负统计使用下一节的更窄条件。正文主表中有同一方法的不同配置或作者自己方法的变体，仍以本表为一个发生单位。

| 对照方法 | 论文数 | 正文主表数 | 发生位置（论文前缀＋Table 号） |
|---|---:|---:|---|
| FastV | 7 | 14 | A7, S1, S4, H1, H2, H3, C1, C2, C3, C4, Q1, V1, V3, E2 |
| PruMerge | 7 | 10 | F3, B1, A7, A8, S1, H1, H2, C1, C3, Q1 |
| SparseVLM | 6 | 12 | A7, S1, S4, H1, H2, H3, C1, C2, C3, C4, Q1, E2 |
| PyramidDrop | 6 | 11 | A7, H1, H2, C1, C2, C3, C4, Q1, V1, E1, E2 |
| ToMe | 5 | 5 | S1, H1, C1, Q1, V1 |
| HiRED | 4 | 7 | S1, H1, H2, C1, C2, C3, Q1 |
| VisionZip | 3 | 6 | A7, S1, S2, S3, S4, H1 |
| DivPrune | 3 | 4 | B1, A7, A8, S1 |
| FasterVLM | 3 | 3 | A8, S1, H2 |
| Flash-VStream | 2 | 4 | FM1, FM2, FM3, M1 |
| DART | 2 | 3 | S1, H1, H2 |
| VisPruner | 2 | 3 | A7, A8, S1 |
| MQT-LLaVA | 2 | 2 | F3, B1 |
| ReKV | 2 | 2 | FM3, M1 |
| TokenPacker | 2 | 2 | B1, E1 |
| H2O | 1 | 4 | FC1, FC2, FC3, FC4 |
| HoloV | 1 | 4 | H1, H2, H3, H4 |
| LOOK-M | 1 | 4 | FC1, FC2, FC3, FC4 |
| MEDA | 1 | 4 | FC1, FC2, FC3, FC4 |
| SnapKV | 1 | 4 | FC1, FC2, FC3, FC4 |
| StreamingLLM | 1 | 4 | FC1, FC2, FC3, FC4 |
| VideoLLM-online | 1 | 3 | FM1, FM2, FM3 |
| V²Drop | 1 | 3 | Q1, Q2, Q3a |
| Dispider | 1 | 2 | FM2, FM3 |
| FiCoCo-V | 1 | 2 | C1, C4 |
| MovieChat | 1 | 2 | FM1, FM4 |
| A.I.R. | 1 | 1 | W1 |
| AKS | 1 | 1 | W1 |
| ATP-LLaVA | 1 | 1 | F3 |
| BOLT | 1 | 1 | W1 |
| DeCo | 1 | 1 | E2 |
| FPSPruner | 1 | 1 | A8 |
| Fourier-VLM | 1 | 1 | B1 |
| Frame-Voyager | 1 | 1 | W1 |
| FrameOracle | 1 | 1 | W1 |
| KFC | 1 | 1 | W1 |
| LiveVLM | 1 | 1 | FM3 |
| MDP3 | 1 | 1 | W1 |
| MustDrop | 1 | 1 | S1 |
| PixelShuffle | 1 | 1 | E2 |
| QueCC | 1 | 1 | B1 |
| StreamForest | 1 | 1 | FM3 |
| VTW | 1 | 1 | E2 |

**异构整模与无外部具名压缩器的表。** FM1 另列 Gemini-1.5-Flash、InternVL2 7B/4B、LLaMA-VID、LLaVA-OneVision、LongVA、MiniCPM-V2.6、LITA、TimeChat、VTimeLLM。FM2 另列 Gemini-1.5-Pro、GPT-4o、LLaVA-Video/OneVision、InternVL2-8B、LongVU。FM3 另列 Gemini-1.5-Pro、GPT-4o、Claude-3.5-Sonnet、Video-LLaMA2、LongVA、InternVL2-8B、Kangaroo、LLaVA-NeXT-Video、MiniCPM-V2.6、LLaVA-OneVision、Qwen2.5-VL。FM4 还有 LongVA、LLaVA-Video/OneVision。M1 的 LongVA(128F) 加上 FM1/3/4，共 **2 篇 / 4 张表**，若用户关心所有系统行，应与 Flash-VStream 并列。它是离线整模参照，未提供可单独替换到相同宿主的压缩臂。E1 另列 InstructBLIP、Qwen-VL、Qwen-VL-Chat、mPLUG-Owl2、MM1、LLaVA-NeXT、Mini-Gemini、SPHINX-2k、LLaVA-HR、EAGLE/†、Mousi、DeepStack-V、Brave-X5；E2 另有 EAGLE†，E3 有 MGM-HD 和 Cambrian-1。F4、V2、W2 各只比较宿主与目标，频次无额外具名方法。[FreshMem pp.6–8](https://arxiv.org/pdf/2602.01683v2#page=6) · [MuKV p.6](https://openaccess.thecvf.com/content/CVPR2026/papers/Xiao_MuKV_Multi-Grained_KV_Cache_Compression_for_Long_Streaming_Video_Question-Answering_CVPR_2026_paper.pdf#page=6) · [METEOR pp.6–7](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_METEOR_Multi-Encoder_Collaborative_Token_Pruning_for_Efficient_Vision_Language_Models_ICCV_2025_paper.pdf#page=6)

**主表之外的敏感性。** Agile T14/15 有 FastV/PyramidDrop/SparseVLM/PruMerge+/VisionZip/DivPrune，T16 的 Qwen2.5 仅对 DivPrune。PruneSID T9 再对 VisionZip，T10 仅宿主，T11 对 PACT，T12 对 VisionZip。CLSE T9 有 FastV/SparseVLM/PyramidDrop/FiCoCo-V，T10 对 FastV，T11 对 FastV/PyramidDrop。QViD T10–14 均对 V²Drop，另有 Qwen2 与 Video-LLaVA。FreshMem T8/9 是 OVO/MLVU 更细分的结果，T9 另含 MA-LMM；T10 是替换宿主。MuKV T5 受控消融将 5.9K 记忆下的 ReKV 55.8 和 MuKV 59.5 并列，另有 InfiniPot-V 的 6K/57.9；附录 T9 离线结果标“比较值取自 StreamMem”，T12 改 FPS。附录中的 PACT 和消融中的 InfiniPot-V 各有证据，不挤入上表的主表次数。[Agile 附录](https://openreview.net/pdf?id=2NLkhPex1M) · [PruneSID pp.18–19](https://arxiv.org/pdf/2603.09480v2#page=18) · [CLSE pp.21–22](https://arxiv.org/pdf/2606.24165v1#page=21) · [QViD pp.18–20](https://arxiv.org/pdf/2610.33215v1#page=18) · [MuKV p.7](https://openaccess.thecvf.com/content/CVPR2026/papers/Xiao_MuKV_Multi-Grained_KV_Cache_Compression_for_Long_Streaming_Video_Question-Answering_CVPR_2026_paper.pdf#page=7)

### Top 15 的逐任务方向

每格从**该篇目标方法**出发，顺序为**胜 / 平 / 负**。比较单位为同一主表的宿主、名义保留档、任务列和评分器；空格表示没有合资格对照。各列均按打印精度，0.1 分的“胜”也只代表纸面顺序，无显著性主张。不同文献复用同一批基线得分使计数相关。T1 含 SQA、VizWiz、SEED、LLaVA-Wild、CHAIR；T4 含 MMMU 与 MM-Vet。以三个规则避免重复加分：

1. 只计原始任务分，不计平均/保留率/效率/长度。S1 只记固定档。C4 将两位评分器各自的四个视频集准确率独立记，H3、V3 也仅计各集准确率，不重复计 judge 的连续评分。A8 的 CHAIRs、CHAIRi 越低越好，Recall 越高越好。M1 只计两个 RVS 和 StreamingBench 总成绩，每种底座各三项。
2. F3 排除不同物理槽数两对；B1 是同槽同训练协议；decoder/缓存研究保留作者的名义预算标签。A/C/H/Q/V 与同名 K 的视觉入口不会自动拥有相等的前几层 FLOPs。Q1 明写平均，不能把结果换算成一套共同入口 K 的总胜率。E1、E2、E3 和 FM 的异构系统没有进入此表。
3. T3 在这些**高频基线 × 正文可配对场景**没有合资格格。全篇 T3 覆盖见任务热力图，例如 FlashCache 的 V*/HR-Bench 有真实对照，但它的各对手均仅出现在一篇主表。PruneSID 附录与 V²Drop 等附录不进入正文计数。Flash-VStream 的两个论文是异构系统比较，保留反例在表后。

| 被比较的基线 | T1 通用 | T2 文字/图表 | T3 几何 | T4 推理 | T5 多图/视频 |
|---|---:|---:|---:|---:|---:|
| FastV | 141/1/12 | 25/0/1 | — | 6/0/0 | 18/0/0 |
| PruMerge | 147/1/10 | 25/0/2 | — | 4/0/0 | — |
| SparseVLM | 122/1/13 | 22/0/1 | — | 3/0/0 | 13/0/1 |
| PyramidDrop | 114/2/11 | 22/0/1 | — | 1/0/2 | 8/0/0 |
| ToMe | 87/0/3 | 18/0/0 | — | 3/0/0 | — |
| HiRED | 102/1/6 | 20/0/0 | — | — | — |
| VisionZip | 78/5/34 | 4/1/4 | — | 6/1/2 | 4/0/0 |
| DivPrune | 60/2/19 | 8/0/2 | — | 6/0/1 | — |
| FasterVLM | 28/0/10 | 1/0/3 | — | 2/0/1 | — |
| Flash-VStream | — | — | — | — | — |
| DART | 33/0/26 | 4/0/3 | — | 1/0/2 | — |
| VisPruner | 34/0/17 | 2/1/3 | — | — | — |
| MQT-LLaVA | 46/0/2 | 8/0/0 | — | 5/1/2 | — |
| ReKV | — | — | — | — | 6/0/0 |
| TokenPacker | 20/0/4 | 1/0/3 | — | 4/0/0 | — |

**单图变换核心的子总数。** 上表大量票来自谱近邻。单看 F3 同名义档各有效列（PruMerge+ 的 144 是平均配额），Fourier 对 MQT-LLaVA 为 28/1/3，对 ATP-LLaVA 为 3/0/2，对 PruMerge 为 8/0/2。单看 B1，Braco 对 PruMerge 32/0/0、DivPrune 32/0/0、MQT-LLaVA 31/0/1、TokenPacker 25/0/7、Fourier-VLM 26/0/6、QueCC 12/0/12。QueCC 的 4 槽总保留 91.4 高于 Braco 91.2，扣除训练、形状和预算因素后仍是有分量的对手。四项预算中，TokenPacker 在 25/16/9 槽的 TextVQA 分别赢 Braco 1.0/1.5/0.1 分。[F3](https://arxiv.org/pdf/2508.06038v3#page=10) · [B1](https://arxiv.org/pdf/2609.35232v2#page=7)

**系统比较的另一种读法。** FM1–3 用免训 Qwen2-VL-7B+FreshMem 对 Flash-VStream 的 OV/OVO/Streaming 汇总，依次为 50.82/31.2、54.53/33.15、74.20/23.23，T5 为 3/0/0。M1 的 7B 同尺 judge 块中，MuKV 对 Flash-VStream 的 Ego/Movie/Streaming 依次是 59.5/58.5、48.5/54.7、64.4/24.3，T5 为 2/0/1。主榜将 Flash-VStream 记为“无同宿主单模块对照”，两张计数回答不同问题。E2 则可比较系统使用条件。METEOR 242 个平均 token 下 11 列对 FastV、PyramidDrop、SparseVLM 均高于各自 256-token 行；原表给出吞吐与 TFLOPs，更换维度时应并读。E1 的 TokenPacker 与 PyramidDrop 各有整模训练/分辨率/视觉预算差异。[FM1–3](https://arxiv.org/pdf/2602.01683v2#page=6) · [M1](https://openaccess.thecvf.com/content/CVPR2026/papers/Xiao_MuKV_Multi-Grained_KV_Cache_Compression_for_Long_Streaming_Video_Question-Answering_CVPR_2026_paper.pdf#page=6) · [E2](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_METEOR_Multi-Encoder_Collaborative_Token_Pruning_for_Efficient_Vision_Language_Models_ICCV_2025_paper.pdf#page=7)

### 四类归因与血统交叉

A 表示训练、预算或宿主等协议不同，B 是可观察到的预算依赖，C 是可落实到算子或对照的能力承接，D 是评测任务构成。下表的“主”指首要解释限制或直接观察；把差值解释成哪个模块造成，须有对应消融。血统列依次为 02 的**机制命中 / cited-direct / 其中借鉴或采用**，前两列含窗内预警的目标，分母是 21 个可读非 V0 身份及其 53 条机制，不能拿这些次数直接除以此处 13 篇。[血统总榜及逐机制出处](method-genealogy.md)

| 基线 | 02 命中/直接/采用 | 可复查的反杀、归因和证据边界 |
|---|---:|---|
| FastV | 8/2/1 | **主 A**。早期 LLM 层先见完整图，S1 对它明确标非 Early Cmp。A7 的 128 槽 SQA 69.2 胜 Agile 的 68.6，C1 同档不保证同算力。C 的唯一采用来自窗内 E-AdaPrune 复用其选择器；六会核心无采用。 |
| PruMerge 家族 | 7/1/1 | **主 B，另有 C 和 A**。B1 同训练同极低槽，Braco 32 列全胜；F3 的名义 K144（PruMerge+ 用平均配额）TextVQA 在 7/13B 均由 PruMerge 赢（57.1/54.7、58.6/57.4），其来源是原论文行对 Fourier 新结果。FreshMem 在事件质心明确引它，是可查的 C；Braco 的学习池化源头是 TokenLearner 和 sparsemax，不能由合并同类推出继承。 |
| SparseVLM | 4/2/1 | **主 C；A、D 决定数值解释**。CLSE-M 在 C4 用相同 token recycling 后改打分，可定位继承的是丢弃槽的聚类回收。S4 的 136 视频槽，SparseVLM 在 MSVD 68.2 胜 PruneSID 67.1，另外三项来自同张表。 |
| PyramidDrop | 4/2/1 | **主 A，另有 B**。Q1 的层均 K 与早层实际长度分开，V1 的 K128 原表 MM-Vet 30.8 胜 SparseVLM 29.0。02 唯一采用为预警 E-AdaPrune 接其多层选择器，METEOR 与之作显式对照。 |
| ToMe | 1/0/0 | **主 B/D（条件性观察）**。V1 的 K64，SparseVLM/ToMe 在 GQA 为 53.8/48.6，MM-Vet 为 24.9/24.1；C1 的 VizWiz 在 192/128/64 三档却全由 ToMe 胜，如 K64 为 52.6/50.9。当前缺逐题或匹配聚类算子的消融，不能把每个分差都归给相似合并。 |
| HiRED | 2/0/0 | **主 A 或具体任务；C 缺证**。H1 K192 GQA 58.7 胜 SpecFlow 的 58.3；C2 Qwen2 的 11.1% POPE 82.8 胜 CLSE 的 81.2。分 tile 配额与 SpecFlow 按图扩散、四叉树分额在 02 只构成功能邻近。 |
| VisionZip | 7/2/2 | **主 C 是可复用接口；数值受 D 影响**。S1 把动态分配分别装在 VisionZip、PruneSID 上，原始 VisionZip 在 192 槽 TextVQA 57.3 胜 56.7；MMMU 36.3 胜 36.1。另一条采用来自窗内 E-AdaPrune 接原选择器。Braco 的双支只可作形似对照。 |
| DivPrune | 3/0/0 | **主 B/D，A 在 F/B 与 A/S 两类间变化**。B1 的逐预算重训下 Braco 四档全部单项胜。固定权重的 A7 中，DivPrune 在 32 槽 GQA 54.9 胜 54.1、POPE 81.5 胜 80.1；A8 的 CHAIR 两个错误率与 recall 方向相反。其 max-min 式多样性没有在 02 找到直接采用。 |
| FasterVLM | 0/0/0 | **主 D**。A8 K64 的 CHAIRs/CHAIRi 为 45.4/13.5，胜 Agile 的 52.2/15.9，recall 69.3 对 75.7 则失利。两组指标描述不同能力。S1 的 192 槽 TextVQA 57.3 胜 PruneSID 56.7。零次只指 02 台账。 |
| Flash-VStream | 1/0/0 | **主 A/D**。M1 的 7B Movie 胜、Ego 与 Streaming 负，三个同表系统分已在上一节列全。FVStream 额外训练且基础模型不同；作者推测过拟合，但原表未提供该训练解释的因果检验。 |
| DART | 1/0/0 | **主 D；A 须逐实现看，C 缺证**。S1 K192 的 MME 1856、TextVQA 57.4、MMMU 36.4 都胜 PruneSID 的 1791、56.7、36.1。S1 与 H1 的 DART 在同名 K192 的 GQA 已分别为 60.0 与 58.9；不将其复制成统一基线行。 |
| VisPruner | 2/1/0 | **主 D；C 仅显式对照**。A7 K128 TextVQA 57.0 打平，MMB 62.7 胜 Agile 61.8；A8 K64 的 CHAIRs 49.8 胜 Agile 52.2，recall 72.6 低于 75.7。Agile 明确对照固定配比和随有效秩变化的策略。 |
| MQT-LLaVA | 0/0/0 | **主 B，F3 有 A**。F3 K256 的 MMMU 34.8 胜 Fourier 33.1，K64 同为 34.4，K36 再以 34.4 胜 32.8。在 B1 K4 仍以 MMB-EN 62.9 胜 62.2。获得同子集、同权重配方前，原表的跨论文引用不能拆出低通的独立贡献。 |
| ReKV | 1/1/1 | **主 C/A**。MuKV 明确沿用检索块数配置，在 M1 两个底座的 Ego/Movie/Streaming 汇总列各为 3 胜，储存量相同、读取量不同。若细看子任务，7B CT 上 ReKV 46.3 胜 MuKV 39.4，说明汇总隐藏反向。 |
| TokenPacker | 0/0/0 | **主 B/D**。B1 的 25、16、9 槽 TextVQA 均胜 Braco，4 槽 Braco 50.2 胜 47.0；三档 POPE 也胜。B1 是训练对齐的可复查场景，未提供 TokenPacker 与 Braco 的逐模块替换实验。 |

**A/B/C/D 的判据。** B1 的同槽 ablation 在 K9 给出四个主槽+五个空间槽 93.2、九个主槽无空间槽 89.8（相对 dense 聚合）。这为“预算的一部分用于原始空间细节”的 C 提供受控证据，归因单位是整个分支。D 的直接证据是 F3 的八项只有 TextVQA 属 T2、B1 八项也只一列 T2，二者均无 T3 或文档专表；“作者故意回避”无证据。A 的直接例是 F3 转引及 METEOR 242 均值对 256 固定；不能用它概括 B1 的重新训练对照。B 的可验证反转见 TokenPacker 的 TextVQA 和 MQT 的 MMMU；数字只说明条件改变时胜负改变。[Braco v2 p.20 T6](https://arxiv.org/pdf/2609.35232v2#page=20) · [Fourier v3 p.10 T3](https://arxiv.org/pdf/2508.06038v3#page=10)

**给静态复现核查的 12 项。** 按同一主战底座能回答的问题，选 FastV、PruMerge、SparseVLM、PyramidDrop、ToMe、HiRED、VisionZip、DivPrune、FasterVLM、DART、MQT-LLaVA、TokenPacker。DART 与 VisPruner 同为 2 篇/3 表，前者在 S1 的 192 槽同时提供 T1/T2/T4 反例而入选；VisPruner 保留作幻觉对照。MQT 与 TokenPacker 的 2 篇/2 表虽低，分别连接 Fourier 与 Braco 的直接变换对照、匹配重训的极低槽 OCR 反例。ReKV/Flash-VStream 属视频历史专题；分别进视频专项核验与异构系统参照。额外可核 QueCC（1 篇/1 表、同槽胜负各 12），与 V²Drop（1 篇/3 表、QViD 附录 T11 的 Qwen2 MMMU-Pro 33.3% 与 22.2% 仍分别以 32.3/30.2 胜 QViD 31.7/29.9）；它们没有改变主频数。现阶段代码、权重、评测器可运行性由下一阶段独立核验。

### 两类缓存表示的对照

| 边界 | 各自的比较表及对手 | 能回答的问题 |
|---|---|---|
| TACT-KV，DCT 后按坐标量化 | v1 pp.6、9 T1/T5。T1：TurboQuant、KIVI、KVQuant、KVTC、VidKV、AKVQ-VL。T5：TurboQuant、KIVI、VidKV、AKVQ-VL。 | T1 为相对 bf16 的预测翻转率（低好），不等于疾病标签准确率。名义 bit 不含元数据，KVTC 按熵编码前 PCA 系数平均。T5 Qwen2.5-VL-7B Video-MME 无字幕 1 bit，TACT 57.15、KIVI 12.04；2 bit 两者为 59.52、59.70，纸面顺序反转。分别核字节、解码吞吐和各采样不确定性。[v1](https://arxiv.org/pdf/2611.07593v1#page=9) |
| AttentionPack，SVD 缓存因子/解压秩 | 正式 pp.5–7 T1：FastV、ScissorHands、H2O、MiniCache；T2：FastV、ScissorHands、H2O；T5：FastV、H2O。T4 量化和逐次查询字节另比 KVQuant。 | T5 Qwen3VL-8B MMMU 的 FastV 68.1、AttentionPack 67.9、H2O 66.9；实现的缓存缩减分别是 1×、3.17×、2×。这是不同字节规模下的权衡。其 FastV 等出现数单独记，不给 FastV 的 7/14 增票。[正式稿](https://openaccess.thecvf.com/content/CVPR2026/papers/Ilhan_Attention-aware_Inference_Optimizations_for_Large_Vision-Language_Models_with_Memory-efficient_Decoding_CVPR_2026_paper.pdf#page=7) |


## 原始分数与展开热图

按来源表、底座、预算、任务及单位筛选可复算完整记录。[逐任务分数与分母](../evidence/task-budget-ledger.tsv) · [基线逐格对照](../evidence/baseline-comparisons.csv)

| 工作 | 底座 | 预算口径 | 预算 | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---:|---|---|---|---|---|
| Fourier | LLaVA-1.5-7B | 视觉接口 | 256 | 🟩 98.5–104.6 | 🟨 96.2 | — | 🟨 93.8 | — |
| Fourier | LLaVA-1.5-7B | 视觉接口 | 144 | 🟩 99.0–103.7 | 🟨 94.0 | — | 🟩 100.0 | — |
| Fourier | LLaVA-1.5-7B | 视觉接口 | 64 | 🟨 96.5–103.7 | 🟨 90.4 | — | 🟩 97.5 | — |
| Fourier | LLaVA-1.5-7B | 视觉接口 | 36 | 🟨 93.4–103.3 | 🟧 87.6 | — | 🟨 92.9 | — |
| Fourier | LLaVA-1.5-13B | 视觉接口 | 144 | 🟨 95.9–99.4 | 🟨 93.6 | — | 🟩 98.4 | — |
| Fourier | Qwen2-VL-2B | 视觉接口 | 236 | 🟩 100.4–101.2 | 🟨 96.4 | 🟩 100.3 | 🟩 98.0 | — |
| Fourier | Qwen2.5-VL-3B | 视觉接口 | 236 | 🟩 98.7–100.7 | 🟩 98.1 | 🟩 107.9 | 🟩 98.4 | — |
| Braco | LLaVA-1.5/Vicuna-7B | 视觉接口 | 25 | 🟨 92.4–100.4 | 🟨 90.2 | — | 🟨 92.7 | — |
| Braco | LLaVA-1.5/Vicuna-7B | 视觉接口 | 16 | 🟨 91.4–99.7 | 🟧 89.5 | — | 🟨 90.9 | — |
| Braco | LLaVA-1.5/Vicuna-7B | 视觉接口 | 9 | 🟧 89.3–100.0 | 🟧 88.1 | — | 🟧 86.0 | — |
| Braco | LLaVA-1.5/Vicuna-7B | 视觉接口 | 4 | 🟧 86.5–100.3 | 🟧 86.6 | — | 🟧 85.4 | — |
| Braco | Vicuna-7B high-res | 视觉接口 | 80 | 🟨 96.9–105.9 | 🟧 89.4 | — | 🟨 95.5 | — |
| Braco | Qwen2.5-3B language backbone (729 dense) | 视觉接口 | 16 | 🟨 91.8–101.5 | 🟧 89.3 | — | 🟧 82.7 | — |
| Braco | Qwen2.5-3B language backbone (1024 dense) | 视觉接口 | 16 | 🟨 92.4–99.1 | 🟧 85.9 | — | 🟧 82.0 | — |
| Braco | Qwen2.5-3B language backbone (3645 dense) | 视觉接口 | 20 | 🟨 90.3–100.5 | 🟧 81.9 | — | 🟥 78.0 | — |
| AgilePruner | LLaVA-1.5-7B | 视觉接口 | 128 | 🟨 93.9–105.8 | 🟩 97.9 | — | — | — |
| AgilePruner | LLaVA-1.5-7B | 视觉接口 | 64 | 🟨 91.5–107.8 | 🟨 96.2 | — | — | — |
| AgilePruner | LLaVA-1.5-7B | 视觉接口 | 32 | 🟧 86.1–106.6 | 🟨 93.6 | — | — | — |
| AgilePruner | LLaVA-1.5-13B | 视觉接口 | 128 | 🟨 93.4–101.0 | 🟨 96.2 | — | — | — |
| AgilePruner | LLaVA-1.5-13B | 视觉接口 | 64 | 🟨 90.8–101.1 | 🟨 95.8 | — | — | — |
| AgilePruner | LLaVA-NeXT-7B | 视觉接口 | 640 | 🟩 97.5–101.7 | 🟩 97.8 | — | — | — |
| AgilePruner | LLaVA-NeXT-7B | 视觉接口 | 320 | 🟨 95.7–101.1 | 🟨 96.8 | — | — | — |
| AgilePruner | Qwen2.5-VL-7B | 视觉接口 | 512 | 🟩 97.1–100.5 | 🟨 92.3–97.2 | — | 🟩 98.9 | — |
| AgilePruner | Qwen2.5-VL-7B | 视觉接口 | 256 | 🟨 96.5–98.8 | 🟥 78.2–90.4 | — | 🟨 97.0 | — |
| PruneSID | LLaVA-1.5-7B | 视觉接口 | 192 | 🟨 96.2–102.0 | 🟩 97.4 | — | 🟩 99.4 | — |
| PruneSID | LLaVA-1.5-7B | 视觉接口 | 128 | 🟨 93.9–103.0 | 🟨 94.0 | — | 🟩 98.6 | — |
| PruneSID | LLaVA-1.5-7B | 视觉接口 | 64 | 🟨 90.9–104.8 | 🟨 93.1 | — | 🟩 101.9 | — |
| PruneSID | LLaVA-NeXT-7B | 视觉接口 | 640 | 🟨 94.6–99.9 | — | — | 🟩 108.0 | — |
| PruneSID | LLaVA-NeXT-7B | 视觉接口 | 320 | 🟨 92.6–96.2 | — | — | 🟩 103.7 | — |
| PruneSID | LLaVA-NeXT-7B | 视觉接口 | 160 | 🟧 89.0–95.6 | — | — | 🟩 103.1 | — |
| PruneSID | Mini-Gemini | 视觉接口 | 192 | 🟨 97.0–100.6 | — | — | 🟩 100.0 | — |
| PruneSID | Mini-Gemini | 视觉接口 | 128 | 🟨 95.4–100.0 | — | — | 🟩 99.7 | — |
| PruneSID | Mini-Gemini | 视觉接口 | 64 | 🟧 88.6–99.9 | — | — | 🟩 103.0 | — |
| PruneSID | LLaVA-1.5-13B | 视觉接口 | 192 | 🟨 94.3–100.6 | 🟨 95.6 | — | 🟩 101.4 | — |
| PruneSID | LLaVA-1.5-13B | 视觉接口 | 128 | 🟨 93.2–100.4 | 🟨 93.8 | — | 🟩 98.4 | — |
| PruneSID | LLaVA-1.5-13B | 视觉接口 | 64 | 🟨 91.5–101.2 | 🟨 91.8 | — | 🟩 98.1 | — |
| PruneSID | LLaVA-NeXT-13B | 视觉接口 | 640 | 🟨 94.1–99.3 | 🟨 93.6 | — | 🟩 100.0 | — |
| PruneSID | LLaVA-NeXT-13B | 视觉接口 | 320 | 🟨 91.4–97.4 | 🟨 91.0 | — | 🟩 101.7 | — |
| PruneSID | LLaVA-NeXT-13B | 视觉接口 | 160 | 🟧 88.6–94.0 | 🟧 88.2 | — | 🟩 100.6 | — |
| PruneSID | Qwen2-VL-7B | 视觉接口 | 33.3% | 🟨 91.2–99.0 | — | — | 🟨 94.5 | — |
| PruneSID | Qwen2-VL-7B | 视觉接口 | 22.2% | 🟧 87.5–97.8 | — | — | 🟨 92.6 | — |
| PruneSID | Qwen2-VL-7B | 视觉接口 | 11.1% | 🟧 82.2–94.3 | — | — | 🟨 91.8 | — |
| PruneSID | Qwen2.5-VL-7B | 视觉接口 | 33.3% | 🟨 96.0–99.5 | — | 🟨 91.6–98.3 | — | — |
| PruneSID | Qwen2.5-VL-7B | 视觉接口 | 22.2% | 🟨 93.0–99.2 | — | 🟨 90.7–96.6 | — | — |
| PruneSID | Qwen2.5-VL-7B | 视觉接口 | 11.1% | 🟧 88.1–97.3 | — | 🟧 86.5–94.7 | — | — |
| SpecFlow | LLaVA-1.5-7B | 视觉接口 | 192 | 🟨 94.2–101.7 | 🟩 99.5 | — | — | — |
| SpecFlow | LLaVA-1.5-7B | 视觉接口 | 128 | 🟨 93.1–102.2 | 🟩 97.6 | — | — | — |
| SpecFlow | LLaVA-1.5-7B | 视觉接口 | 64 | 🟧 89.3–104.8 | 🟨 94.3 | — | — | — |
| SpecFlow | LLaVA-NeXT-7B | 视觉接口 | 320 | 🟨 92.2–99.0 | 🟨 91.7 | — | — | — |
| SpecFlow | Qwen2.5-VL-7B | 视觉接口 | 192 | 🟨 91.2–99.0 | 🟨 93.4 | — | — | — |
| SpecFlow | Qwen2.5-VL-7B | 视觉接口 | 128 | 🟧 89.0–97.2 | 🟧 87.0 | — | — | — |
| SpecFlow | Qwen2.5-VL-7B | 视觉接口 | 64 | 🟧 87.5–94.2 | 🟧 81.8 | — | — | — |
| CLSE | LLaVA-1.5-7B | LLM 层内 | 192 | 🟩 97.6–101.2 | 🟩 98.8–101.3 | — | — | — |
| CLSE | LLaVA-1.5-7B | LLM 层内 | 128 | 🟨 96.0–102.0 | 🟨 95.6–97.3 | — | — | — |
| CLSE | LLaVA-1.5-7B | LLM 层内 | 64 | 🟨 91.2–101.8 | 🟧 84.5–95.4 | — | — | — |
| CLSE | Qwen2-VL-7B | LLM 层内 | 33.3% | 🟨 96.7–98.9 | 🟨 96.2 | — | — | — |
| CLSE | Qwen2-VL-7B | LLM 层内 | 22.2% | 🟨 93.7–97.8 | 🟨 94.1 | — | — | — |
| CLSE | Qwen2-VL-7B | LLM 层内 | 11.1% | 🟧 87.5–96.7 | 🟨 90.2 | — | — | — |
| CLSE | LLaVA-NeXT-7B | LLM 层内 | 320 | 🟨 96.2–99.6 | 🟧 80.1–90.8 | — | — | — |
| CLSE | LLaVA-1.5-13B | LLM 层内 | 192 | 🟩 97.6–100.6 | 🟩 98.0 | — | — | — |
| CLSE | LLaVA-1.5-13B | LLM 层内 | 128 | 🟨 95.5–100.1 | 🟨 95.3 | — | — | — |
| CLSE | LLaVA-1.5-13B | LLM 层内 | 64 | 🟧 88.4–98.3 | 🟧 89.1 | — | — | — |
| CLSE | InternVL2.5-8B | LLM 层内 | 33.3% | 🟩 97.9–100.0 | 🟩 98.8–98.8 | — | — | — |
| CLSE | InternVL2.5-8B | LLM 层内 | 22.2% | 🟨 96.2–100.2 | 🟩 97.5–97.7 | — | — | — |
| CLSE | InternVL2.5-8B | LLM 层内 | 11.1% | 🟨 94.1–99.1 | 🟨 93.6–94.4 | — | — | — |
| CLSE | Qwen2-VL-72B | LLM 层内 | 33.3% | 🟨 94.5–98.7 | 🟨 95.7 | — | — | — |
| CLSE | Qwen2-VL-72B | LLM 层内 | 22.2% | 🟨 92.7–97.9 | 🟨 92.7 | — | — | — |
| CLSE | Qwen2-VL-72B | LLM 层内 | 11.1% | 🟧 86.6–95.8 | 🟧 87.9 | — | — | — |
| QViD | LLaVA-1.5-7B | LLM 层内 | 192 | 🟨 94.6–103.3 | 🟨 95.6–99.3 | — | 🟩 98.4–102.8 | — |
| QViD | LLaVA-1.5-7B | LLM 层内 | 128 | 🟧 89.0–103.3 | 🟨 93.4–98.1 | — | 🟩 97.2–98.0 | — |
| QViD | LLaVA-1.5-7B | LLM 层内 | 64 | 🟥 71.9–103.3 | 🟧 84.1–95.4 | — | 🟨 94.6–97.0 | — |
| QViD | Qwen2-VL-7B | LLM 层内 | 33.3% | 🟥 77.6–97.1 | 🟨 96.9 | — | 🟨 93.8–94.9 | — |
| QViD | Qwen2-VL-7B | LLM 层内 | 22.2% | 🟥 70.2–94.9 | 🟨 94.6 | — | 🟧 88.5–91.4 | — |
| QViD | Qwen2-VL-7B | LLM 层内 | 11.1% | 🟥 55.5–88.9 | 🟧 84.8 | — | 🟧 85.2–86.5 | — |
| SparseVLM | LLaVA-1.5-7B | LLM 层内 | 192 | 🟨 95.9–99.3 | 🟩 99.1 | — | 🟩 107.1 | — |
| SparseVLM | LLaVA-1.5-7B | LLM 层内 | 128 | 🟨 93.7–99.8 | 🟩 97.3 | — | 🟨 93.9 | — |
| SparseVLM | LLaVA-1.5-7B | LLM 层内 | 64 | 🟧 85.2–100.4 | 🟨 91.6 | — | 🟧 80.6 | — |
| SparseVLM | Qwen2-VL | LLM 层内 | 600 | 🟩 98.9–100.1 | 🟨 95.3 | — | — | — |
| SparseVLM | Qwen2-VL | LLM 层内 | 500 | 🟩 97.9–99.9 | 🟨 93.7 | — | — | — |
| SparseVLM | Qwen2-VL | LLM 层内 | 400 | 🟩 98.1–99.3 | 🟨 91.5 | — | — | — |
