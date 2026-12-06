# 分块频空压缩的消融与附录：28 篇方法逐篇核读

**固定同一批区域后，局部频率表示能为工业读数保住多少额外信息，仍缺同配置实测。** 已有论文能分别回答几个更窄的问题：更高分辨率输入能否用同样的槽数读取；同一块该给几个地址；在已经选中的区域，高通是否优于空间滤波。最接近工业落地的结果，有些来自额外取源、局部重查或更新语言模型。以下逐篇给出能把这些贡献分开的原表，以及论文没有设置的关键对照。

按[深读计划](../history/plans/GPT-DEEP-READ-PLAN.md)的 25 个编号组织。第 9、24、25 项的两篇各有独立小节，共 28 篇。[首轮 59 篇广度索引](01-BLOCK-HYBRID-LANDSCAPE.md)保留原版；其中 WE-PaDiM 的图级/像素级列序以[本次核对](#p23)为准。全文中的数据和实测速度是论文作者的报告。面向小 Qwen 的四项对照属于 `workspace-inference`，均未运行。PDF 页码从 1 计，独立补件重新起算；只给正式 HTML 的位置以节、表和图号定位。

**分块频域、JPEG 与局部小波**　[1 DocPedia](#p1) · [2 DCFormer](#p2) · [3 Wave-ViT](#p3) · [4 WaveZip](#p4) · [5 Learning in the Frequency Domain](#p5) · [6 Faster Neural Networks Straight from JPEG](#p6) · [7 RGB No More](#p7) · [8 Frequency-Aware Token Reduction for Efficient Vision Transformer](#p8) · [9a Wavelet-Based Image Tokenizer for Vision Transformers](#p9a) · [9b WAVECLIP](#p9b)

**空间分块、四叉树与早压**　[10 VisionWeave](#p10) · [11 Foveated Compression](#p11) · [12 Bifocal](#p12) · [13 Glance-ETD](#p13) · [14 SpecFlow](#p14) · [15 S²Prune](#p15) · [16 QLIP](#p16) · [17 APT](#p17) · [18 SmartRes](#p18) · [19 LLaVA-UHD v3](#p19)

**工业缺陷定位与监督选区**　[20 FE-CLIP](#p20) · [21 FAIR](#p21) · [22 Dual-path Frequency Discriminators](#p22) · [23 WE-PaDiM](#p23) · [24a FreqPrompt-AD](#p24a) · [24b HiFRA-AD](#p24b) · [25a DRÆM](#p25a) · [25b WinCLIP](#p25b)

[横向消融总表](#comparison) · [MLLM 来源页增强建议](#handback)

## 分块频域、JPEG 与局部小波

<a id="p1"></a>

### 1 · DocPedia

**1. 身份与实读。** Feng 等，*DocPedia: unleashing the power of large multimodal model in the frequency domain for versatile document understanding*，Science China Information Sciences 67, 220106，2024。期刊 PDF pp.4–12 §3–5.4、图2–9与表1–5；核对同名 arXiv v4 及正式页面。两份 PDF 均为14页，§6 后为参考文献，期刊入口未定位到另附实验文件。数字均为 `primary-paper`。[正式版](https://scis.scichina.com/en/2024/220106.pdf) · [arXiv v4](https://arxiv.org/pdf/2311.11810v4)

**2. 方法与训练。** §3.1 图2–3。RGB 等比例缩放到指定画幅，抽取 JPEG 8×8 系数。Y 空间步长8，Cb/Cr 因色度子采样为16，双线性升至 Y 格。三路最多各64系数，拼在通道维，经1×1适配到 Swin。去掉首个空间1/4下采样，最终出口为 $(H/64)(W/64)$ 个1024维向量，线性投影后与问题 token 一起送入 Vicuna-7B。§4.1–4.2、表1给预训练925K OCR图与595K自然图描述，冻结语言模型，更新视觉与投影。微调复用925K OCR图，加370K基准问答和158K自然场景指令，更新全模型。§5.1 两阶段各1 epoch、8×A100、AdamW，batch 64/8，峰值学习率 $10^{-3}/10^{-5}$。独立1×1/投影参数未列。[图2–3](https://scis.scichina.com/en/2024/220106.pdf#page=4) · [表1与训练](https://scis.scichina.com/en/2024/220106.pdf#page=7)

**3. 消融。** 表4 p.10，列依次为输入边长、视觉塔出口行、DocVQA、TextVQA，得分均为生成文本含真值字符串的百分数。

| 输入 | 边长 | 出口 | DocVQA | TextVQA |
| --- | ---: | ---: | ---: | ---: |
| RGB | 640 | 400 | 15.1 | 28.9 |
| RGB | 960 | 900 | 22.5 | 42.3 |
| RGB | 1280 | 1600 | 30.1 | 49.2 |
| DCT | 1280 | 400 | 22.4 | 46.3 |
| DCT | 1920 | 900 | 39.5 | 54.0 |
| DCT | 2560 | 1600 | 49.3 | 61.2 |
| RGB Flattening | 1920 | 900 | 31.92 | 47.01 |
| RGB Flattening | 2560 | 1600 | 41.08 | 52.18 |

等源图同像素的1280行结果下降7.7/2.9点，出口同时减至四分之一；普通 RGB 等槽对照又改变源分辨率。隔离得最接近的两组是 1920 与2560 同画幅同槽的 RGB 展平（均为8×8×3→192通道）和 DCT，分别 +7.58/+6.99 与 +8.22/+9.02 点。处理方式仍捆绑颜色空间、色度采样/插值和频域适配。表5 p.12 的1920方图四行（预训练/微调文字/微调位置/微调理解 → DocVQA/ TextVQA）是 `无/有/有/有→23.0/35.5`、`有/无/无/有→28.7/49.6`、`有/有/无/有→35.8/52.9`、`有/有/有/有→39.5/54.0`；最后两行差+3.7/+1.1点，综合训练数据/任务差随配置变化。[表4、§5.3](https://scis.scichina.com/en/2024/220106.pdf#page=10) · [表5](https://scis.scichina.com/en/2024/220106.pdf#page=12)

**4. 实现、开销与失败。** §5.4 p.12 报告狭长 InfoVQA 可达6400×800、长宽比跨分辨率仍受限，表3 1920→2560 仅15.2→15.5，低于 Monkey 25.8；无多页布局、跨语言弱。图8 的成功单例随 DCT 分辨率提升，图9 展示联训位置/文字/理解的作用。§5只给训练硬件和配方，未报 DCT/颜色转换、视觉塔、prefill 的计时或显存，系数量化因子、归一化与各表4训练臂的逐项等暴露台账也未报。[图8](https://scis.scichina.com/en/2024/220106.pdf#page=11) · [§5.4](https://scis.scichina.com/en/2024/220106.pdf#page=12)

**5. 机制判断（`workspace-inference`）。** 两档等源像素等出口的文档结果支持 JPEG 域前端整体优于直接 RGB 展平，重训与专门位置监督对系统质量同样重要。要判定正交基自身贡献，需补同色域、同色度采样、同通道读出和训练日程的可学习空间映射；没有从表4得到逐区高频能量或工业的结论。

**6. 四切口（`workspace-inference`）。** ① 固定区域、坐标及槽数增加 RGB 展平＋学习读出；② 早层比较同源像素的 JPEG/DCT 与空间 stem 及等时缩图，记录颜色适配成本和狭长图；③ 位置感知训练提供计量监督有效的动机，独立统计掩码成本和训练暴露；④ 保持同 ROI，测去掉颜色/色度差后频率增益及数字、刻度、针尖各项失误。

<a id="p2"></a>

### 2 · DCFormer

**1. 身份与实读。** Li 等，*Discrete Cosin TransFormer: Image Modeling From Frequency Domain*，WACV 2023 proceedings，印刷 pp.5468–5478。读 PDF pp.3–8（印 pp.5470–5475）§3–5、图2–3、表1–4及脚注。正式 PDF §6 后为参考文献，CVF 会刊入口未定位到独立补充材料。数字为 `primary-paper`。[正文](https://openaccess.thecvf.com/content/WACV2023/papers/Li_Discrete_Cosin_TransFormer_Image_Modeling_From_Frequency_Domain_WACV_2023_paper.pdf) · [会刊条目](https://openaccess.thecvf.com/content/WACV2023/html/Li_Discrete_Cosin_TransFormer_Image_Modeling_From_Frequency_Domain_WACV_2023_paper.html)

**2. 方法与训练。** §3 式1–12。RGB→YCbCr，按无重叠 $p_s×p_s$ 三色块做正交 DCT，矩阵每点代表一个频带。统一 zigzag 留 $k=p_s^2/\tau^2$ 项，重排成 $p_s/\tau×p_s/\tau$ 频率块，以各块原相对地址拼成 $3×H/\tau×W/\tau$ 频率图；频率嵌入编码块内带号，位置嵌入编码几何位置，再交 Swin/NAT。无区域自适应预算。辅助层以插值加卷积重建训练图，损失 $L_{cls}+0.1L_{MSE}+0.01L_{perceptual}$，推理无解码器。§4.1 ImageNet AdamW，batch1024，峰值学习率0.001，weight decay 0.05，30轮 warmup 加270轮训练。表1 的 DCFormer-SW-T 总参数28M，频率选择本身无训练参数。[式1–12](https://openaccess.thecvf.com/content/WACV2023/papers/Li_Discrete_Cosin_TransFormer_Image_Modeling_From_Frequency_Domain_WACV_2023_paper.pdf#page=3)

**3. 消融。** 表4 a–f p.7，以 ImageNet-1K val top-1、256²源图、DCFormer-SW-T、8×8、$\tau=2$、无训练重建为默认（分表另列例外）。

| 设计 | 原表结果 |
| --- | --- |
| 4a 累积开关，均1.31G | RGB 112² 78.54 → 频率筛选78.88 → 加频带嵌入79.19 → 加训练重建79.35；三步分别+0.34/+0.31/+0.16点 |
| 4b 8×8 内 k / FLOPs / top-1 | 4 / 0.39G / 73.3；16 / 1.31G / 79.2；36 / 3.05G / 80.4；64 / 4.50G / 81.2 |
| 4c 原图边长 / 块边 / top-1 | 256/4/70.70；256/8/78.88；256/16/78.93；512/8/81.15；512/16/82.03。该分表未列逐臂 FLOPs 或补齐512/4 |
| 4d 频域 / RGB top-1 | ResNet-50 75.7/79.3；ResNet-101 77.5/80.1；ViT-B 75.2/77.9；Swin-T 79.2/81.2；不同主干跨列的 RGB FLOPs 未在该子表独立给出 |
| 4e 频率选择器 / FLOPs / top-1 | 无采样4.1G/81.1、频率位置平均1.3G/57.9、cross-attention 3.8G/77.8、zigzag 1.3G/79.2 |
| 4f 表列输入与 size / FLOPs / top-1 | RGB 256/4.1G/81.2；缩图RGB 112/1.3G/78.5；频域截断后 IDCT-RGB 112/1.3G/79.0；DCT直入 112/1.3G/79.2。DCT 112 是该子表的输入尺寸列，方法默认源图256² |

表4a +0.31 由原数求差，正文将频率嵌入收益概述为约0.2。§4.3 p.7 讨论最优时出现 $\tau=0.5$，与式10及表4b/表1 以 $\tau=2$ 表示留四分之一的约定冲突；使用表中实际 k。p.8 指出表4e 的频率矩阵元素没有像素邻接关系，57.9 这一项的替代算子在系数平面操作。[表4](https://openaccess.thecvf.com/content/WACV2023/papers/Li_Discrete_Cosin_TransFormer_Image_Modeling_From_Frequency_Domain_WACV_2023_paper.pdf#page=7) · [§4.3–5](https://openaccess.thecvf.com/content/WACV2023/papers/Li_Discrete_Cosin_TransFormer_Image_Modeling_From_Frequency_Domain_WACV_2023_paper.pdf#page=8)

**4. 实现、开销与失败。** pp.5–6，FPN/RoIAlign 的空间尺度按压缩图调整，表2 Mask R-CNN 同800×1333 对照 Swin-T 267G/23.1帧每秒/46.0框AP/41.6掩码AP，DCFormer-SW-T 116G/39.3/41.6/37.9；SW-S 放大到1200×2000 后235G/25.9/46.4/42.7，分辨率和大小共同改变。表4分类没有实测时延；表2吞吐没拆输入变换与检测模型。图3 部分样例激活区域更窄，p.7 讨论掩码欠佳并提出纹理或空间格损失的解释。§3–5 未报训练重建的额外显存与模块毫秒数。[表2–3](https://openaccess.thecvf.com/content/WACV2023/papers/Li_Discrete_Cosin_TransFormer_Image_Modeling_From_Frequency_Domain_WACV_2023_paper.pdf#page=6)

**5. 机制判断（`workspace-inference`）。** 保留统一低频子空间在该分类设置能以较低 FLOPs 维持部分质量，最接近算量的直入优势仅0.2点于 IDCT 臂、0.7点于缩图臂。57.9对应跨频带平均，未测试在相同地址的空间平均/学习池化。重建收益小且需要额外训练项。

**6. 四切口（`workspace-inference`）。** ① 必须复用同源图的缩图、截断后 IDCT、直入三个固定区编码对照；② 按相同有效网格测 Qwen 视觉开销，单记检测吞吐、前端重排和塔后 K；③ 保持频带预算固定再改区域 scorer，原文阈值不具备工业标签证据；④ 短划痕/边界单报，按材质和每轴方向测 k 截断恶化。

<a id="p3"></a>

### 3 · Wave-ViT

**1. 身份与实读。** Yao 等，*Wave-ViT: Unifying Wavelet and Transformers for Visual Representation Learning*，ECCV 2022 proceedings，印刷 pp.328–345。读 ECVA PDF pp.5–14（文内页相同）§3–4.5、图2–4、表1–5。正文末为参考文献；ECVA Related Material 只列 PDF/DOI，未定位独立附录。数字为 `primary-paper`。[正式版](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136850324.pdf) · [ECVA入口](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/6127_ECCV_2022_paper.php)

**2. 方法与训练。** §3.2 pp.6–8，先以 $W_d\in\mathbb R^{D×D/4}$ 将 $H×W×D$ 特征映至 $D/4$ 通道，二维 Haar 用 $(1,1)/\sqrt 2$、$(1,-1)/\sqrt2$ 横竖滤波并降采样，各子带 $H/2×W/2×D/4$。四带拼回 $D$ 通道，经低分格的3×3卷积再线性生成 KV；Q 保有 $HW$ 行，式2注意力交互在该2×2例由 $(HW)^2$ 变为 $(HW)^2/4$。IDWT 用卷积后张量回 $HW×D/4$，与注意输出拼接并投影。Haar 可逆适用于 $W_d$ 后、卷积前张量。§4.1 p.9 ImageNet-1K 约1.28M图从头训练，8×V100、batch1024、AdamW、lr 0.001、decay0.05，10轮 warm-up 加300轮余弦；表2用星号区分带 conv-stem 与 token-labeling/MixToken 的升级配方。[式1–3](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136850324.pdf#page=6) · [表2](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136850324.pdf#page=9)

**3. 消融。** p.13 §4.4 图3 表格是 Small ImageNet-1K，完整四行如下。图3 b 为学习池化核（卷积），原文只说明其空间降采样功能。两行 DWT 都含前投影、子带拼接与稀格卷积，c→d 为较直接的增量，+0.2 top-1 / +0.1 top-5，FLOPs 只给一位小数。

| KV 方案 | 参数 | GFLOPs | Top-1 | Top-5 |
| --- | ---: | ---: | ---: | ---: |
| AvgPool | 18.7M | 3.9 | 82.0 | 96.0 |
| 学习池化核 | 20.4M | 4.0 | 82.0 | 96.0 |
| DWT，无 IDWT | 19.8M | 4.3 | 82.5 | 96.1 |
| DWT＋IDWT | 19.8M | 4.3 | 82.7 | 96.2 |

**4. 实现、开销与失败。** p.10 §4.2 COCO 从 ImageNet 权重迁移，800短边、长边至多1333、RetinaNet 与 Mask R-CNN 12轮、train2017约118K、val2017 5K。表3 PVTv2-B2→Wave-ViT-S 为 RetinaNet AP44.6→45.8、小目标27.4→29.2，Mask R-CNN 框45.3→46.6、掩码41.2→42.4；表5 UPerNet 同组 Twins-SVT-S/Swin-S→Wave-ViT-S/B 47.1/49.5→49.6/51.5 mIoU。其身份是全骨干对照。§3–4未报告 Haar 与其他小波基的敏感性、独立 DWT/卷积/IDWT 执行毫秒或峰值显存；图4给正向定位可视化，未给密集预测失败分类。[COCO 表3–4](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136850324.pdf#page=11) · [ADE20K 表5](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136850324.pdf#page=12) · [消融图3](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136850324.pdf#page=13)

**5. 机制判断（`workspace-inference`）。** 该证据支持子带留在通道中以缩短键值序列、IDWT 旁路以较小表内增量提高分类。与池化的领先同时增加 FLOPs，且输出 Q 网格保持原行数，无法把论文的 KV 收缩作为降低 Qwen LLM 入口的证据。前置 $D→D/4$、学习卷积及后续投影都限制整个块的可逆性。

**6. 四切口（`workspace-inference`）。** ① 让 Haar、学习卷积、平均共享同一位置和槽预算，区分 KV 行和出口行；② 若 Qwen 早层用 KV 操作，单测注意矩阵、视觉塔输出和 TTFT；③ 注意力块未教工业选区，保留空间监督基线；④ 可复用细带回写作局部增强，但选择同通道宽度、同卷积核代价的对照。

<a id="p4"></a>

### 4 · WaveZip

**1. 身份与实读。** Zeng 等，*WaveZip: Wavelet-Driven Space-Time Decoupling for Video Token Condensation*，读 arXiv:2607.23265v2（2026-08-03）；作者 Jiebo Luo 的大学主页列同名同作者为 AAAI 2027 Accepted，正式会刊版本未定位。实读 PDF pp.3–8 §3.2–4.5、公式3–19、表1–4、图2–7及 pp.11–13 附录 A–F，重点为图8–10 / 表5–7；附录随 PDF 发布。数字为 `primary-paper`。[v2 正文](https://arxiv.org/pdf/2607.23265v2) · [附录](https://arxiv.org/pdf/2607.23265v2#page=11) · [作者录用列表](https://www.cs.rochester.edu/u/www/u/jluo/)

**2. 方法与训练。** §3.2 在视觉塔后、投影器前，外部冻结的跨模态 scorer 给问题相关的逐帧分数与空间热图。§4.1 默认 BLIP-ITM-LARGE-COCO。相邻帧均值向量的余弦距离作变化先验，小变化帧以阈值 $\tau$ 过滤；保留帧的相关性序列做一级 Haar，将细节乘下采样变化先验后 IDWT，按得分比例四舍五入分配 $n_m$。每帧 $X_m\in\mathbb R^{C×H×W}$ 做一级 db4，保持 LL，另三个子带共用 $G_m=\lambda P_\downarrow(M_m)$，默认 $\lambda=1.5$，IDWT 后按配额双线性插值到 $n_m$ 行，再投影和拼接送 LLM。无任务训练，scorer 与视觉/语言模型前向开销照计；变换无学习参数。[公式8–19](https://arxiv.org/pdf/2607.23265v2#page=4) · [默认配置](https://arxiv.org/pdf/2607.23265v2#page=5)

**3. 消融。** 附录 B 图8，PDF p.11，LLaVA-Video-7B、VideoMME、64帧、10%保留、同 scorer /预算/子集，完整双因素矩阵如下。时序增益在两列为+0.5/+0.8，空间增益在两行为+1.0/+1.3点；单点可见约+0.3点交互，未给区间。正文 p.7 图4 的 Uniform/WTA/Full 在10/20%逐步打开两模块，WSM 对 VideoMME 与 LongVideoBench 较显著，EgoSchema变化小。图5 的 $\lambda∈\{0.5,1.0,1.5,2.0\}$ 仅小幅变动。图3 p.6 的 Haar/db4/bior4.4 九组合在10/15/20/25%逐档比较，给定预算平均极差约0.8个百分点，名次随预算更替，相关图未给逐点数表。

| 时序分配 | 直接 Saliency-Only | 小波调制 WSM |
| --- | ---: | ---: |
| Raw Top-k | 59.3 | 60.3 |
| WTA | 59.8 | 61.1 |

正文表1的 LLaVA-OV 三任务均分按 100/25/20/15/10% 为59.0/60.7/60.6/59.5/58.8；表2换 Qwen2.5-VL 的 100/20/10% 是59.4/57.4/55.8，勿沿用 OV 的99.6%保留。附录 E 图10 pp.12–13：20%系统相对原模型，OCR 65.5（−2.16），空间推理 83.9（+5.36），空间感知64.8（+0.00），动作识别62.0（−3.83），属性感知72.5（−2.25）。这些是全流程对照，附录没有按问题类别单关 WSM。[图3–4、表2](https://arxiv.org/pdf/2607.23265v2#page=6) · [图8](https://arxiv.org/pdf/2607.23265v2#page=11) · [图10](https://arxiv.org/pdf/2607.23265v2#page=12)

图5同页表3在 LLaVA-Video / VideoMME 20%留存，16/32/96/128帧下 WaveZip 54.8/58.7/61.9/62.1，FastVID 54.5/57.3/59.9/59.7，FastV 48.8/53.1/OOM/OOM，VisionZip 47.1/47.6/48.6/OOM。表4 的三任务列 VideoMME/LongVideoBench/EgoSchema，主模型相似度为62.0/57.5/62.5，BLIP为62.7/58.2/61.4，BLIP2为62.3/57.7/61.0；使用主模型表征的质量可作廉价选区候选，此表未给它的耗时。[表3–4](https://arxiv.org/pdf/2607.23265v2#page=7)

**4. 实现、开销与失败。** 附录 A 默认每段64帧、每帧基线196视觉行、A800 80GB、单视频单问题确定性解码、无评分器并行及跨问题缓存。附录 F 表7（PDF p.12）在 VideoMME、LLaVA-Video、64帧、20%、单A800与32核 Xeon Platinum 8350C 上的分账为 WTA 0.03s/1.3%、WSM 0.01s/0.4%、评分器0.35s/15.6%、LVLM encoding 1.38s/61.3%、generation 0.48s/21.3%，总2.25s。正文图6另用三库600例串行全程，20/10%为1.48/1.59倍，10%对 VisionZip峰值48.8→23.9GB。附录 C LVBench full 41.8，20/10% 41.2/40.9；附录 D 表6调制前后帧特征质心移动半径2.7%、配对变动范数3.5%、协方差迹变化1.5%，属整体分布指标。A–F 未见专门说明逐帧独立 round 后总预算补齐策略、逐帧实际 n 分布及 ROI 噪声导致的定性失败单例。[图6](https://arxiv.org/pdf/2607.23265v2#page=8) · [表5–7](https://arxiv.org/pdf/2607.23265v2#page=12)

**5. 机制判断（`workspace-inference`）。** 附图8支持固定视频预算与 scorer 下，单级子带适配比直接乘显著图额外提高1.0–1.3点。优势依赖评分热图对小证据的覆盖，时序 Haar 的增益无从直接移植单帧仪表；OCR项目下降说明平均质量不能替代目标明细。

**6. 四切口（`workspace-inference`）。** ① 把 Saliency-Only 与 DWT＋逆重建加入相同 ROI、相同出口的空间/频率四格；② 完整视觉塔和辅助打分开销随路径计，单图不借用时序倍数；③ 以同一冻结 scorer 和简单规则对照，分账 scorer；④ 固定热图与 K 后比较局部乘权、空间高通与子带调制，并单计小字、镜面反光、缺陷召回。

<a id="p5"></a>

### 5 · Learning in the Frequency Domain

**1. 身份与实读。** Xu 等，CVPR 2020 proceedings pp.1740–1749。正文 PDF pp.3–8 §3–4、图2–6、表1–4，主表页为 p.7/8。另读 arXiv:2002.12416v4 PDF 末尾 pp.11–12，独立题头的 Supplementary Material §§A–C、图7与表5。两稿印刷页编号不同，本文以 PDF 物理页为准。数字为 `primary-paper`。[正式版](https://openaccess.thecvf.com/content_CVPR_2020/papers/Xu_Learning_in_the_Frequency_Domain_CVPR_2020_paper.pdf) · [补充原件](https://arxiv.org/pdf/2002.12416v4#page=11)

**2. 方法与训练。** §3.1–3.3。CPU 做颜色转换和 JPEG DCT，将输入每个分量的同频系数打成64个平面；三色对齐后共192通道。分类 ResNet-50 跳过原入口层并让首 residual 接收 $56^2×192$，每频带用训练集数据估均值和方差。图4 的动态图级门为全格均值→可训 SE 式瓶颈→每带两个 logit，经 Gumbel 近似和二值选通；损失为任务损失加 $\lambda\sum_i F(x_i)$，分类图5a 用 $\lambda=0.1$。每图整张统一一个带集合。动态门生成频带概率图，训练时随骨干一起更新。表1 的24D 由热图预选14Y+5Cb+5Cr后用于静态配置，S/T 是静态近方/三角的低频掩码。ImageNet 2012 ResNet-50/MobileNetV2 各训210/150 epochs，SGD初始0.1、momentum0.9，50轮步降；COCO Mask R-CNN 20轮，初始0.0025，在16/19轮衰减。静态选择没有独立参数，动态门参数数量正文未列。[输入和门控](https://openaccess.thecvf.com/content_CVPR_2020/papers/Xu_Learning_in_the_Frequency_Domain_CVPR_2020_paper.pdf#page=4)

**3. 消融。** p.7 表1 ImageNet-1K val，ResNet-50 下同 $56^2$ 的 DCT 格。数为通道 / Top-1 / Top-5 / 相对 RGB 输入标量体量。低频减少的是通道，空间地址数在 DCT 设定中不变。

| 方案 | 通道 | Top-1 | Top-5 | 相对输入体量 |
| --- | ---: | ---: | ---: | ---: |
| RGB（224² 每通道） | 3 | 75.780 | 92.650 | 1.0 |
| YCbCr（224² 每通道） | 3 | 75.234 | 92.544 | 1.0 |
| DCT-192，本作 | 192 | 77.194 | 93.454 | 4.0 |
| 64S / 64T | 64 | 77.232 / 77.280 | 93.624 / 93.456 | 1.3 |
| 48S / 48T | 48 | 77.384 / 77.338 | 93.554 / 93.614 | 1.0 |
| 24D / 24S / 24T | 24 | 77.166 / 77.196 / 77.148 | 93.560 / 93.504 / 93.326 | 0.5 |

固定24时方掩码较动态门衍生选择+0.030 top-1，后二者都固定使用24通道。图5还观察到低阶带编号5/3可输给6/9，亮度/色度与 ImageNet/COCO 的热图不同。表2 MobileNetV2 改用 $112^2$ DCT 格，RGB/6S/12S/24S/32S top-1 为71.702/71.776/72.156/72.364/72.282，其性能变化随骨干入口。表3/4 COCO Mask R-CNN 的 RGB、24S、48S、64S（框 AP / 框 AP_S / 掩码 AP / 掩码 AP_S）依次为 `37.3/21.9/34.2/15.8`、`37.7/21.7/34.6/16.1`、`38.1/22.0/35.0/16.3`、`38.1/22.5/35.0/16.9`。24S 的框总体增0.4，框小目标减0.2。[表1–2](https://openaccess.thecvf.com/content_CVPR_2020/papers/Xu_Learning_in_the_Frequency_Domain_CVPR_2020_paper.pdf#page=7) · [表3–4](https://openaccess.thecvf.com/content_CVPR_2020/papers/Xu_Learning_in_the_Frequency_Domain_CVPR_2020_paper.pdf#page=8)

**4. 实现、开销与失败。** R50 ImageNet 的源像素 RGB224² 对 DCT448²；COCO 最大尺度 RGB800×1333 对 DCT1600×2666，后者仅 DCT 网格 $200×334$。补充 §C/表5 Faster R-CNN 继续采用这一不对称尺度；RGB/24/48/64 的框 AP 为36.4/37.2/37.1/37.2，小目标21.5/21.9/21.7/21.9。补充 §A 是 PyTorch 复现入口，§B 图7 是定性掩码。正文与补充均未给端到端计时、GPU传输实测或动态门的时间和显存，也未给保证等像素的 RGB 对照和区域掩码异常案例。[§4.1–4.4](https://openaccess.thecvf.com/content_CVPR_2020/papers/Xu_Learning_in_the_Frequency_Domain_CVPR_2020_paper.pdf#page=6) · [补充表5](https://arxiv.org/pdf/2002.12416v4#page=12)

**5. 机制判断（`workspace-inference`）。** 最可转用的是同源图、同 (56^2) DCT 格中 24–64 比192维取得相近分数；可训门用于找频带并未令其衍生静态24D明显优于24S。小物体框的退步在整体改善时也存在，高分输入优势需在工业比较中拆开。

**6. 四切口（`workspace-inference`）。** ① 加近方、近三角、可学习等秩掩码的固定地址对照；② 记录实际源像素、图格、通道和 LLM K 四个量；③ 照搬图级降通道门会给全图同一掩码，工业监督需显式逐块；④ 亮度/色度和方向频带分试，细小框与掩码指标各计，保留预训练曝光匹配。

<a id="p6"></a>

### 6 · Faster Neural Networks Straight from JPEG

**1. 身份与实读。** Gueguen 等，NeurIPS 2018 proceedings。读正式 PDF pp.2–9 §2–5.3、图1–5、表1，以及同件 PDF p.12 独立排版的 Supplementary Information §S1 / 图S1；NeurIPS 条目只直链一个 PDF，补充资料实际合附。数字为 `primary-paper`。[正式版](https://proceedings.neurips.cc/paper/2018/file/7af6266cc52234b5aa339b16695f7fc4-Paper.pdf) · [补充 §S1](https://proceedings.neurips.cc/paper/2018/file/7af6266cc52234b5aa339b16695f7fc4-Paper.pdf#page=12)

**2. 方法与训练。** 224² JPEG 4:2:0 部分解码输出 $Y=28×28×64$、$Cb,Cr=14×14×64$。图3和图S1按三种对齐路径绕过部分普通 ResNet-50 早层：把色度上采样或转置卷积到亮度格，降亮度到色度格，或者亮色各经 stem 再晚拼。感受野调整 RFA 加入近端小核以减小跨度跳变；Thinner 缩减晚拼相关宽度和后续层。§5 用 ImageNet，先随机裁到224²再 JPEG 重编码为 Q=100，模型各训90轮，128 Pascal、Horovod，步降学习率按实例数调整。不同支路学习层与省略层列于 S1，独立模块参数未做数字拆账。[§3–4](https://proceedings.neurips.cc/paper/2018/file/7af6266cc52234b5aa339b16695f7fc4-Paper.pdf#page=4)

**3. 消融。** p.7 §5.1 表1，ImageNet 分类误差以百分数记，FPS是每 Pascal 处理预载 batch 1024 的推理吞吐。全部对齐/感受野变体：

| 入口 | Top-1 error | Top-5 error | FPS |
| --- | ---: | ---: | ---: |
| ResNet-50 RGB | 24.22 | 7.35 | 208 |
| ResNet-50 YCbCr | 24.36 | 7.36 | 207 |
| UpSampling | 25.07 | 7.81 | 396 |
| UpSampling-RFA | 24.06 | 7.14 | 266 |
| Deconvolution-RFA | 23.94 | 6.98 | 268 |
| DownSampling | 27.00 | 8.98 | 451 |
| Late-Concat | 24.93 | 7.62 | 401 |
| Late-Concat-RFA | 24.08 | 7.09 | 267 |
| Late-Concat-RFA-Thinner | 24.61 | 7.43 | 369 |

亮度降采样最省但最差，RFA 强化的 UpSampling 增益以速度为代价（FPS396→266）。§4.3/§5.3 图5 的四个可学习/固定块对照从 RGB 转 YCbCr 后分别对三个通道做8×8核、步长8、至少64输出通道，拼接到 ResNet Block2。DCT-Learn 随机学，DCT-Ortho 加正交正则，DCT-Frozen 固定 DCT，DCT-Frozenx2 再令步长4并允许重叠。前两臂误差略高于 RGB 和 DCT 基线，固定臂接近最佳 DCT，重叠固定臂三次均值 top-5 error 6.98%，与 Deconv-RFA 持平但无对应提速。图5有散点，未给这四个点的独立精确吞吐表。[表1](https://proceedings.neurips.cc/paper/2018/file/7af6266cc52234b5aa339b16695f7fc4-Paper.pdf#page=7) · [图5](https://proceedings.neurips.cc/paper/2018/file/7af6266cc52234b5aa339b16695f7fc4-Paper.pdf#page=9)

**4. 实现、开销与失败。** 图S1明确 Cb/Cr 拼成14×14×128 后，UpSampling 的合流格是28×28×192；Deconv-RFA用可训练转置卷积到28×28；Late-Concat 的亮/色路径先独立处理，RFA 逐步恢复感受野。表1 仅预载数据在128 Pascal的20批推理折算单 GPU FPS。§5明确训练裁剪发生解码、增广、再编码，时间不在表1；前端 CPU 到 GPU、单例延迟、Q质量扫点、模块独立时延和显存均未报。DownSampling 是量化反例，过早抹亮度细节损失明显。[测试口径](https://proceedings.neurips.cc/paper/2018/file/7af6266cc52234b5aa339b16695f7fc4-Paper.pdf#page=7)

**5. 机制判断（`workspace-inference`）。** 在此 CNN/训练规程，固定频率滤波器比单层从随机监督学习的早层块卷积更可靠，重叠臂表明采样/感受野也能主导收益。频域提速依赖删减早层和输入来自 JPEG，等准确度点仍应按实测界限选。

**6. 四切口（`workspace-inference`）。** ① 加相同区域、输出地址和参数的固定 DCT、自由卷积、DCT 初始化微调；② 预载和完整输入链分测，Qwen 物理行逐层对齐；③ 背景共用编码再变 scorer，避免误把 RFA 效应记在选区；④ 对细字保留亮度格，加半块位移和重叠窗对手并量化代价。

<a id="p7"></a>

### 7 · RGB No More

**1. 身份与实读。** Park & Johnson，*RGB No More: Minimally-Decoded JPEG Vision Transformers*，CVPR 2023（印刷 pp.22334–22346）。读正式 PDF pp.3–8 §3–6.3、图3–7、表1–3，及独立 CVF Supplemental §§A–K（表1–3），对照 arXiv:2211.16421v2 PDF pp.14–17 的内嵌补充 §§A–K（表4–6、算法1–7）；正式补充 §I 指训练设定，v2 改为附录 J，其 SwinV2-T DCT 学习率分别0.003/0.001。所引吞吐和 JPEG-Ti 训练值两版一致。`primary-paper`。[会刊正文](https://openaccess.thecvf.com/content/CVPR2023/papers/Park_RGB_No_More_Minimally-Decoded_JPEG_Vision_Transformers_CVPR_2023_paper.pdf) · [CVF Supplemental](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Park_RGB_No_More_CVPR_2023_supplemental.pdf#page=1) · [v2 补充](https://arxiv.org/pdf/2211.16421v2#page=14)

**2. 方法与训练。** §§3–4，4:2:0 JPEG 只解到去量化 DCT，亮度张量 $1×H/8×W/8×8×8$，双路色度 $2×H/16×W/16×8×8$。Grouped 将同一16×16感受野的4个 Y、1 Cb、1 Cr 共384标量投成 E 维一个 patch 向量；可先用块变换矩阵 $A=B_{large}B_{small}^{T}$ 调整子块基。224²/P16 为196 patch（推导，若含 CLS 为197序列行）。训练在 ImageNet 使用同模型分组的 epoch（Ti/Swin300，S90）、ViT global batch1024，DCT/RGB RandAug及峰值学习率不同；补充表5 给 ViT-Ti 0.001 / JPEG-Ti 0.003，RandAug magnitude 10/3。未见新学习模块总参数，原文表1量化了 embedding FLOPs。[§§3–4](https://openaccess.thecvf.com/content/CVPR2023/papers/Park_RGB_No_More_Minimally-Decoded_JPEG_Vision_Transformers_CVPR_2023_paper.pdf#page=3) · [训练表5–6](https://arxiv.org/pdf/2211.16421v2#page=17)

**3. 消融。** p.8 表3 ViT-S top-1，Grouped/Separate/Concat 的有子块转换为76.5/74.7/71.3，去转换为74.6/73.8/71.3。结构组间的融合位置与行数也会变化，Grouped 自身转换开关为+1.9。表2 RGB/DCT 按累积去除顺序的 All 76.5/74.6，No sub-block 76.2/75.1，No block-wise 76.0/72.6，No Special-case 76.3/73.3，No Freq. based 75.9/74.2，No DC based 74.4/75.5，Best subset 76.5/76.5（RGB 去 MidfreqAug）。DCT 的子块式几何增广 9.31 ms 对 RGB 1.28 ms，打包结构的子块换基和训练中昂贵的子块增广是两项开关。主文、补充 §§A–K 未给 JPEG 质量因子扫描或低质量细节鲁棒性曲线。[表2–3](https://openaccess.thecvf.com/content/CVPR2023/papers/Park_RGB_No_More_Minimally-Decoded_JPEG_Vision_Transformers_CVPR_2023_paper.pdf#page=8)

**4. 实现、开销与失败。** 表1 p.7，512²盘上输入、景框224²、2×A40/8核Xeon 6226R，在 ViT-Ti RGB→JPEG，embedding 28.9→16.1M FLOPs，训练单图解码3.68→1.42ms、增广3.08→2.62ms，Train Pipeline 493.8→687.6 图/s/GPU，Eval Pipeline 638.0→752.3，纯 Model Fwd 2898.7→2847.5，精度74.1→75.1。补充 §K 的算法区分 load（含搬 GPU）、模型虚拟输入、实际流水线。§§B/G/H 更有边界：部分解码每块理论 $3N_s+128$ ops、全解 $3N_s+1717.3$；DCT 非整数尺度裁剪更贵。补充表4 p.16 换优化 Pillow-SIMD 后，512² ViT-Ti DCT vs SIMD 训练687.6 vs 724.7、评测752.3 vs 1630.8（−5.1%/−53.9%）。256²、少 resize 时 DCT 788.0 vs 722.4、2447.1 vs 1893.9（+9.1%/+29.2%）。未报峰值显存或工控裸 RGB 入口结果。[表1](https://openaccess.thecvf.com/content/CVPR2023/papers/Park_RGB_No_More_Minimally-Decoded_JPEG_Vision_Transformers_CVPR_2023_paper.pdf#page=7) · [补充表4](https://arxiv.org/pdf/2211.16421v2#page=16) · [测速算法](https://arxiv.org/pdf/2211.16421v2#page=17)

**5. 机制判断（`workspace-inference`）。** 同感受野组装再投影提供证据，已编码 JPEG 的工作流能省 CPU 解码，但高效解码、重新缩放和数据变换足以改变整条链的胜负。Grouped 的空间格和 RGB patch/16 对齐，优势主要来自输入标量、解码与训练系统，独立缩槽证据仍缺。

**6. 四切口（`workspace-inference`）。** ① 等址比较合组、色亮分槽、空间学习映射；② 从现场相机的格式开始做完整计时，分别加 JPEG、RGB和直接缩图对手；③ scorer 获得四个 Y 地址与压过的 Cb/Cr 后分别验小色差缺陷；④ 固定 ROI 合成 JPEG 质量和量化历史切片，测反光、细颜色划痕及小数点。

<a id="p8"></a>

### 8 · Frequency-Aware Token Reduction for Efficient Vision Transformer

**1. 身份与实读。** Lee 等，NeurIPS 2025 proceedings DOI 10.52202/085713-1144。读正文 PDF pp.3–9 §§3、5–6.4、图1–6/表1，并回查同件 pp.19–26 的补充 A–L，重点 D–L（p.21–26）含表2–7。会刊入口把补充合在论文。数字为 `primary-paper`。[正式版含补充](https://papers.neurips.cc/paper_files/paper/2025/file/30e15e5941ae0cdab7ef58cc8d59a4ca-Paper-Conference.pdf)

**2. 方法与训练。** 对 $n$ 个槽，式5–9 对注意矩阵 $A$ 去均匀 $A_{LP}=\mathbf{11}^T/n$ 后跨头、跨 query 求列均；此均匀偏移不改变排序（推导）。保留高分原槽，每个 $w×w$ 空间分区把剩余槽均值汇成一个 DC，后续层给当地 DC 与新被并槽作均值（式10–11）；输出由高分原槽与最多 $w^2$ 区域 DC 组成。FFT用来诊断。新增注意力权重 $\omega_1,\omega_2\in\mathbb R^h$ 分别给残差项和 DC 相关项重标定，DC 有额外位置嵌入。§5.1 预训练 ViT/DeiT 后 ImageNet-1K 微调30轮，默认第4、7、10层各减当时约30%，常用 $w=2,1,1$，ViT-S 为2,2,1。附录 D 给8×RTX4090混精度，batch128每GPU，AdamW lr $10^{-4}$、decay $2×10^{-5}$，交叉熵和未剪教师的自蒸馏（另有大教师版本）；局部参考的是图中原空间分区，非任意序列均值。[方法式5–12](https://papers.neurips.cc/paper_files/paper/2025/file/30e15e5941ae0cdab7ef58cc8d59a4ca-Paper-Conference.pdf#page=4) · [附录 D](https://papers.neurips.cc/paper_files/paper/2025/file/30e15e5941ae0cdab7ef58cc8d59a4ca-Paper-Conference.pdf#page=21)

**3. 消融。** §6.2 p.8 图5a 把 HF 或 LF 相反集合抹掉，保 HF 约80% / 保 LF 约73–74%（读图）；正文另提微调中仅保 LF 时接近20%，没有将该数值标在图5a上。图5b 同单一插层对 $w=0/1/2/4$（$w=0$ 为不留 DC）给柱形：第4层约79.1/79.2/79.3/79.3，第7层约79.9/80.0/80.0/80.0，第10层约80.1/80.2/80.2/80.3，均为图读近似，保更多 DC 时真实总槽也增加。§6.3 图6同一插层50%减量、$w=1$、各臂30轮，EViT与本法高频振幅接近，ToMe 与空间池化的高频振幅更低，早层合并掉点更大，深层 top-1 收敛。该图没有精确逐组数表。附录 H 同 DeiT-S 去/加 $\omega_1$ 79.8→79.9，$\omega_2$ 作者称提早收敛，未列节省轮数。附录 F 表3 定档 DeiT-S 为4.6→3.0G、79.8→79.9；搜索档可至2.6G/79.6或1.5G/73.5，后者前移第2层并减70%。[图5–6](https://papers.neurips.cc/paper_files/paper/2025/file/30e15e5941ae0cdab7ef58cc8d59a4ca-Paper-Conference.pdf#page=8) · [表3、附录 H](https://papers.neurips.cc/paper_files/paper/2025/file/30e15e5941ae0cdab7ef58cc8d59a4ca-Paper-Conference.pdf#page=23)

**4. 实现、开销与失败。** pp.4–5 图2a 首层 HF/LF 的实测高频能量排序与一般深度相反；附录 E 图7–8 换预训练/模型大小后曲线变化，MAE 高频衰减更少；附录 K p.25 的定性文字还报告浅层一些高范数背景被列HF、深层真实前景会列LF，原页未放逐例图。附录 I 表5 RTX4090 FP32 DeiT-S 原始/EViT/ToMe/DiffRate/本法分别 2803/3742/3555/3538/3659 图每秒，精度79.8/79.5/79.5/79.6/79.9，速度最快的是 EViT。附录 J 表6 FP16 FlashAttention 同卡9303→12759，作者用 $\sum_i Q_iK_j^T$ 作为无显式注意矩阵的列信号候选，和 softmax 后列均的等价性未证。附录 G 表4 ADE20K 3%每层、30%仅4/7/10层，baseline/两方案吞吐21.7/68.0/92.1、mIoU51.3/51.1/50.8；全程模块、采样数、批量和显存没有给逐项拆账。附录 L 表7 ViT-B原49行的低分辨率补丁场景 80.7→77.9，576行则86.6→87.0（55.5→35.9G），低原始长度是实测反例。[图2](https://papers.neurips.cc/paper_files/paper/2025/file/30e15e5941ae0cdab7ef58cc8d59a4ca-Paper-Conference.pdf#page=4) · [附录 G–L](https://papers.neurips.cc/paper_files/paper/2025/file/30e15e5941ae0cdab7ef58cc8d59a4ca-Paper-Conference.pdf#page=23)

**5. 机制判断（`workspace-inference`）。** 应首先保留「同一组选中地址＋余块空间均值」基线，其价值在普通空间均值和注意力排序，不需要实现频谱变换。30轮自蒸馏、局部 DC 的额外槽和可学习重标定共同塑造主表领先；首层排序反转提示工业前景需按插点独验。

**6. 四切口（`workspace-inference`）。** ① 同 K 扣除局部均值用掉的 DC 槽，固定选区加裸剪枝、ToMe、均值与 DCT；② Qwen 无 CLS 时定义列均/局部代理并实测 FlashAttention 开销；③ 按深度检验位置覆盖、反光高范数背景和隐没前景；④ 将空间 DC 与空间高通分别作为基础和显著增强对手，不能给频率臂额外曝光或输出行。

<a id="p9a"></a>

### 9a · Wavelet-Based Image Tokenizer for Vision Transformers

**1. 身份与实读。** Zhu & Soricut，arXiv:2405.18616v1（2024-05-28），按预印本记。读 PDF pp.3–10 的 §§3–6、式1–23、图1、表1–3；稿件 pp.11–13 继续参考文献，arXiv 条目未定位单独补编。数字为 `primary-paper`。[v1 PDF](https://arxiv.org/pdf/2405.18616v1)

**2. 方法与训练。** §3–4 把图像转成 YCbCr，先把色度下采样2×2，再做 2D db1 或 coif1 DWT，只向下分解近似带；最细层只保 Y，因为 Cb/Cr 已半采样。较细层的 detail 重排到最粗坐标 $\tilde N=N/2^L$，以重排与拼接组成每个格的 $W=[W^{(L)},\ldots,W^{(1)}]$，总系数宽 $C=(3/2)·4^L$。按幅值将大量项设零，然后各层用可学 $Q^{(k)}\in\mathbb R^{C_k×H_k}$ 的块对角投影，拼成 $H=\sum H_k$；两最粗层设 $H_k=C_k$，较细层宽由超参搜索。此「块稀疏」先剪系数再低维混合，空间上仍均匀排列。§5.1 ILSVRC-2012 约1.3M图，ViT-Base、$d_{model}=768,d_{ff}=3072$ 为主配方，保持同类监督及含 Mixup/RandAugment 的训练设置；各轮数与模块独立耗时未列。实证同槽的 $H$ 由768缩至384或512，因此 Transformer 的实际通道预算也变。[§3–4.2](https://arxiv.org/pdf/2405.18616v1#page=3) · [§5.1](https://arxiv.org/pdf/2405.18616v1#page=8)

**3. 消融。** p.9 表1–2 给分辨率、等槽的同表对照，单位为 top-1 / TPUv4训练图每秒每核 / 参数量，其中所有结果均有下游训练。coif1/db1 与 DWT 深度成对变化，正文未给固定深度互换 db1/coif1 的单因素表。

| 分辨率 / 槽数 | 普通 patch 配置及结果 | 小波配置及结果 |
| --- | --- | --- |
| 256² / 1024 | p8：82.21 / 99.8 / 86.76M | coif1-3：83.43 / 116.5 / 44.05M |
| 256² / 256 | p16：80.30 / 589 / 86.61M | db1-4：81.56 / 996 / 43.87M |
| 512² / 1024 | p16：82.86 / 99.8 / 87.20M | coif1-4：83.14 / 102.1 / 44.31M |
| 512² / 256 | p32：80.89 / 311 / 88.38M | db1-5：81.63 / 341 / 59.59M |

表3同 db1-4、256²、256槽、$d_{model}=768,d_{ff}=3072$，$H=256→384$ 时为80.44→81.56、1101→996、29.52→43.87M。在 $H=384$ 把 FFN 3072→6144 时，81.56→81.55、996→769、43.87→72.21M。作者称再加一层 dense 无精度收益，未列该臂分数。§4.2/§5.1 默认幅值最小的80%系数置零，称可能去噪，表1–3未给0%或多阈值扫描，§3.2 提到JPEG2000的90%也不能替作本文监督实证。[表1–3](https://arxiv.org/pdf/2405.18616v1#page=9)

**4. 实现、开销与失败。** §4.3 公式23 以 $T/(6H)$ 比较注意力的行数平方项与通道宽度平方项，说明缩宽节省可在同槽实现。P8明确内存复杂度不纳入分析。§6 对混合网格及大于1024的伸缩属于展望；无独立伸缩/小波阈值计算吞吐、单例端到端时延、GPU显存、特殊边界和工业细节失效表。对照仍调整训练模型的隐藏宽度；例如 512²同1024槽速度仅+2%，不能把256² 256槽的69%提升跨设置套用。[计算分析](https://arxiv.org/pdf/2405.18616v1#page=7) · [结果与展望](https://arxiv.org/pdf/2405.18616v1#page=9)

**5. 机制判断（`workspace-inference`）。** 多级 detail 按地址折到一个现有槽、再缩通道，支持“出口槽不变也可改每槽信息组成和代价”。coif1/db1、深度、投影宽度、阈值捆绑，尚无哪个波形或哪个阈值优于同参数学空间压缩的证据；零值比例不能换算为传给 LLM 的序列长度。

**6. 四切口（`workspace-inference`）。** ① 固定锚、H、采样区域，比较等秩 block-projection、自由线性和低频截断；② 同时记物理行、有效通道、稀疏核耗时和不同输入尺寸；③ 全图阈值不能担当工业逐块 scorer，缺陷稀疏时用覆盖率核查；④ 单测低能量小划痕、低对比字体及跨边界，同样的置零比例按材质分层。

<a id="p9b"></a>

### 9b · WAVECLIP

**1. 身份与实读。** Kimhi 等，*WAVECLIP: Wavelet Tokenization for Adaptive-Resolution CLIP*，arXiv:2509.21153v1（2025-09-25），按预印本记。读 PDF pp.1–5 全文，§§3–5 在 pp.2–4，式1–3、图1–4、表1–2及算法1，p.5 为参考文献。发行页未定位独立补编。数字为 `primary-paper`。[v1 PDF](https://arxiv.org/pdf/2509.21153v1)

**2. 方法与训练。** Y/Cb/Cr 分解成多级 LL 和三个细节带，按空间 patch 化并顺序拼到粗到细的序列。先处理全图最粗 LL，低置信度时追加一级的整图 detail。跨级 block-causal mask 允许新级读旧级 KV，旧级缓存可重用。每一级分类嵌入与冻结 CLIP ViT-B/16 教师的向量做余弦蒸馏，使用新 [CLS]；§4 描述图像塔/文本塔保持结构，全量权重冻结范围、学生训练样本数、步数/epochs、投影参数、小波核未具体报告。推理每级算文本候选的余弦分数，最高和次高差≥阈值即退出；图4以最高类分数阈值作对照。算法1首行先计算多级 DWT，早停节省对应未进入 Transformer 的细节槽。[§3 与图2–4](https://arxiv.org/pdf/2509.21153v1#page=2) · [算法1](https://arxiv.org/pdf/2509.21153v1#page=4)

**3. 消融。** 表1 p.4，224²、P=16，作者列累计行数（含 [CLS]，按其表注计各级标记）：$L=1$ 为197，$L=2$ 为50→198，$L=3$ 为13→51→199，$L=4$ 为4→14→52→200。最高级行数略超过普通 CLIP 的197。同表2，224² ImageNet 验证零样本标准提示，CLIP 197行/16.87G/66.3，WaveCLIP low 71.93/6.22G/62.6，mid 89/7.8G/64.2，high 160/14.03G/66.3。叙述另称 low/mid/high 分别26/57/74%样本需全部槽，但未报告逐图路由记录；比如按 $L=2$ 表1 的50/198两档折算，57%全槽得到约134平均行，与 mid 表89需作者解释，引用时保留原文两个口径。图3 §4.2 按同准确率的四个工作点，重新编全部旧槽比有 KV 缓存的渐进方式额外费0.56/1.01/2.23/2.80G。图4未附详细阈值与各数据集校准表，§3.1–4 没有子带类型、不同小波核、同训练的非小波层级或蒸馏开关结果。[表1–2、图3–4](https://arxiv.org/pdf/2509.21153v1#page=3)

**4. 实现、开销与失败。** 表2只计视觉塔 GFLOPs，文本 embedding 每套提示计算一次，输入 DWT、缓存空间和真实延迟未拆分，且对手预训练曝光不等。最省档质量较原 CLIP 低3.7点，较 Open CLIP B/32 的同表 4.37G/62.9 更贵且低0.3点，后者使用不同预训练。仅同一模型推理阈值变更可分析早停；pp.4–5 没有 OCR、区域选择、对象定位或逐例错误的实证。全图细化和逐区保留是不同的预算粒度。[实验、限制及参考文献](https://arxiv.org/pdf/2509.21153v1#page=4)

**5. 机制判断（`workspace-inference`）。** 跨级因果注意力配 KV 复用会降低重复视觉计算，退出时减少实际浏览行。可迁移的值来自低成本证据能正确拒绝早停的比例；单纯把同一模型最大可见行数报成压缩系数会误导。与同成本学习多级空间图的归因仍待控制。

**6. 四切口（`workspace-inference`）。** ① 同一批退出图和区域里增加按空间残差分级的强对照；② 对 Qwen 逐层验证粗细相容和可复用 KV，同时测最坏档；③ 用工业目标覆盖与误判早停率替换全图类别差；④ 保留多方向 detail 与原格位置对照，测加入高频后究竟救回了针尖/数字还是增加增强伪影。

## 空间分块、四叉树与早压

<a id="p10"></a>

### 10 · VisionWeave

**身份与实读。** Feng 等，*VisionWeave: Weaving Elastic Visual Representations as a Native Capability of MLLMs*，arXiv:2610.07987v1（2026 预印本）。本轮实读正文 PDF pp.2–13，附录 pp.18–25 §§A–E（E.1–E.4 和表7–8），另查 §2.5 的部署处理。正文及附录合在同一原件。[原件](https://arxiv.org/pdf/2610.07987v1)

**机制与训练（`primary-paper`）。** 塔内仍做完整前向，取 patch embedding、中层、末层（27B 用 [0,13,27]）。每个 4×4 视觉 patch 块对应四个原生 2×2 merger 行或一个粗行。先对相邻四点做 LN，用联合上下文生成逐通道空间权重和内容残差，池化后用原生 merger，粗行置在原语言网格半整数中心。三层各配局部和全图交叉注意，共六个独立块，16 头、FFN 倍率 2；粗概率过 0.5 换成粗行，推理原 raster 拼接。表1–3：27B 同一约77.7万样本混合（24.6万图像、28.1万视频、25万 GUI），全程教师原生、top-512 KL。阶段一用全粗 25% 输入只训池化器（5,257 步），阶段二将粗表征软混到四个原生位置、以 100% 行数只训 router（2,500 步，目标粗块比例0.8、平衡损失系数0.02），阶段三在校准为约50%节槽的固定 hard router 下联合更新池化器和 LLM（1,000 步，B512 样本，ViT/merger/router 冻结）。阶段一二 batch 以打包序列计，不能直接按步数认定三阶段曝光相等。所读 §§2.2–2.4 给出结构及宽度关系，未列池化器和 router 各自参数总量。[pp.4–7](https://arxiv.org/pdf/2610.07987v1#page=4)

**消融（`primary-paper`）。** 三阶段证据各自对应不同切面。表7 比较同一 27B 阶段三前后，未提供独立取消阶段一/二、再匹配后续训练的端到端表。表6 是每张图或每段视频内部打乱 score 所在位置，逐输入粗块数保持；表8 给另外两种算法匹配每个数据集的平均保留量，表中没有独立打乱跨图配额的臂。图7 的实测对手为 pixel-unshuffle 后投影，阶段一同样节槽75%；均值是 gate/value 零初始化时的函数，§4.1/附录 E 未报独立 AvgPool 或半整数对整数锚点的质量消融。图8 从阈值0.5→0.25，27B Video-MME 节槽54.2→66.0%，得分 −0.37；4B 节槽51.4→62.1%，得分保持67.22。[图7–8、表6–8](https://arxiv.org/pdf/2610.07987v1#page=11)

| 控制（原件） | 主要结果 |
|---|---|
| 阶段三前→后，27B（表7） | 八集73.15→76.73，去 ScreenSpotV2 +0.54；屏幕定位66.59→91.43，DocVQA 90.76→91.33，RealWorldQA 79.08→77.91 |
| 路由→输入内洗牌（表6） | 4B平分72.59→70.28、27B 76.73→71.37；去屏幕定位后平均 −1.30/−1.53，27B DocVQA 91.33→88.35 |
| 阶段一门控相对 unshuffle（图7） | 4B 八集皆高，DocVQA +2.64、VideoOCR +2.77 |

**附录与计时（`primary-paper`）。** E.2 对 4B 阶段三的 on/off-policy 各胜四集。E.3 同数据集平均比对时 27B 的优势多由 GUI 贡献，剔除 GUI 后 74.63 对 FastV† 73.86、VisionZip 73.85；表4 DocVQA 27B 自适应臂保72.7%，固定基线节槽50%那列预算不同。§2.5 为支持半整数坐标，将全部坐标乘二、旋转频率折半，保持相位。表5与 E.4 为两个 A100 80GB、BF16、LLM TP2、各卡一个视觉塔，SGLang Triton、prefill chunk 4096、decode CUDA graph、客户端并发4、LongVideoBench 2 fps/最多256帧/每帧最多1024槽；native→压缩 req/min 0.90→2.07、平均 TTFT 169.90→77.54 s、P95 281.41→120.59 s，平均 TPOT 355.64→140.29 ms。表5/E.4 未拆 pooler/router、峰值显存和单图 B1 时间。[表5、附录 E.3–E.4](https://arxiv.org/pdf/2610.07987v1#page=25)

**机制净值（`workspace-inference`）。** 同一 checkpoint 内的打乱实验证明了位置分配的贡献，平均幅度要同时给出去 GUI 切片。阶段三的主要增益来自特定任务，单独训练机会、池化器更新和语言主干适配无法由这两行拆开。

**对四切口的启示（`workspace-inference`）。** ①作为塔后学习式空间编码器，固定每块四个可寻址锚与 ROI 再换 DCT。②本方法全塔及路由均须付费，服务协议可借鉴，2.30×不作为小 Qwen 单图预期。③用逐图固定 K 的块内洗牌拆开预算量和区域命中，同时记录同批图跨图调节的独立收益。④固定重点块比较原特征/残差增强，避免换区后将覆盖增益记给局部频域。

<a id="p11"></a>

### 11 · Foveated Compression

**身份与实读。** Han 等，*Foveated Compression: Selective High-Resolution Preservation for Token-Efficient VLMs*，arXiv:2610.07729v2（2026），稿首页标注 NeurIPS 2026 VLM4RWD workshop。本轮读正文 §§2–5 pp.3–8、附录 A–E pp.13–18，含训练表 A1、配对区间 A5、匹配压缩失败 A6 与图 A1。[原件](https://arxiv.org/pdf/2610.07729v2)

**机制与训练（`primary-paper`）。** Qwen2.5-VL-7B-Instruct 全部冻结。完整视觉塔后、原生 merger 前，对 3×3 组的九个 1280 维 patch 做均值加学习残差（9C→2560→C，末层零初始化）；经过冻结 2×2 merger 变成 3584 维粗槽，选择器联合原生均值、粗槽、归一差和位置投影至512维，另用冻结词嵌入最多48词、8头问句交互和 3×3 深度卷积。3×3 个粗区中选一个回填原槽，原网格以顶左坐标标粗块，$K_{LLM}=17N/81$。Merger 32.77M，79,723 个缓存教师答案、top-256、1 epoch/2,378 步约6.9 GPU·h；selector 10.8M，冻结 merger 后跑九种行为获取18,048份标签约18.1 GPU·h，再用7,678个非全平局的例训练四轮，按图分割，保留所有并列最佳。分辨率按 252 px 对齐，GQA 训练 cap600 行、其余1600。全评估用 greedy、一 beam、最多16生成词和同提示。[§3、附 A–B](https://arxiv.org/pdf/2610.07729v2#page=13)

**消融（`primary-paper`）。** 表1 用同一37,610道题，macro 上 MME 除28；表2 selector 专用 rerun 69.77，与主表69.61仅随机种子不同。问句分支删除的配对差为 Full−No question −0.031，95% CI [−0.238,0.180]，去掉问句与位置为69.65且改了容量。在 K=1 档，学习选择器减近等槽缩图为 −1.378 点，95% CI [−2.062, −0.707]。单赢家→保留并列的监督增加1.236分 [0.768,1.734]。Oracle 对测试每题评完九路再选答案得分最高者，不可部署。在 11.11% 等槽，行为训练粗编码相对均值 +5.57 [5.00,6.20]，而统一压缩 vs 缩图宏差 −0.24 [−0.586,0.521]，区间跨零。原文给定一个块径及 K=1，§5 未试其他窗口和配额。[表1–2、A5](https://arxiv.org/pdf/2610.07729v2#page=7)

| 方法（表1–2） | 入口比例 | Macro／OCRBench／ChartQA |
|---|---:|---|
| Native | 100% | 78.85／80.20／84.28 |
| 均值→学习粗槽／等槽缩图 | 11.11% | 59.05→64.62、缩图64.86／41.40→49.30、缩图57.30／24.12→34.24、缩图27.44 |
| Random K=1／Fixed K=1／Learned | 20.99% | 67.98／68.48／69.61（Macro） |
| Learned／近等槽缩图 | 20.99%／19.82% | 69.61／70.99，58.40／67.00，57.84／53.48 |
| Oracle | 20.99% | 82.73／77.60／78.92 |

**附录与失败（`primary-paper`）。** 表 A3 训练里固定/随机入赢家集合45.40%/40.65%，holdout selector 55.34%。表 A4 的评估口径则是78.5%题九路打平，有效空间选择21.5%；统一压缩保原先答对的86.1%，ChartQA仅38.8%。§D 的 3,416例诊断以“原生对、统一压缩错”为标签，178例为正，原始 prefill 前信号 vs 首词解码熵 AUC 0.5239/0.7651，OOF 0.5476/0.8072，测的是是否需救援。图 A1 有 OCR 漏选案例，两种部署方法都错而换原生区可救回；OCR 的跨区证据也可能仍在粗格中丢失。§5 及 A–E 未报推理 wall-clock、FLOPs 或峰值显存，仅一套宿主；近等入口预算有量化误差且缩图省视觉塔，原法照付完整高清视觉塔。[附录 C–E](https://arxiv.org/pdf/2610.07729v2#page=14)

**机制净值（`workspace-inference`）。** 给定同一粗表示，区域选择能带来单题级改善，现有选区相对同预算缩图的得失随任务翻转。问句注意力结构的存在与问句输入的独立实证应分别记录；oracle 把选区可提升空间与剩余区域编码误差共同暴露出来。

**对四切口的启示（`workspace-inference`）。** ①固定空间候选和替换拓扑，保留行为训练池化器、均值和均匀缩图三臂。②加同实测 TTFT 的整图缩放并判别跨区读刻度。③记录 oracle、规则和监督选择的配对命中，以及训练时生成标签成本。④将未精读区压缩误差与选错区分别分桶，在已命中子集上才评价频域增强。

<a id="p12"></a>

### 12 · Bifocal

**身份与实读。** Yin 等，*Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs*，arXiv:2610.18399v2，2026 预印本。本轮读 §§3–5（PDF pp.4–13），附录 A–J pp.18–32，重点 Fig.3、表4–6、Qwen/NeXT 表7–9 和 TextVQA 表10。正文及附录合在同一原件。[原件](https://arxiv.org/pdf/2610.18399v2)

**机制与训练（`primary-paper`）。** 全塔编码后，Stage 1 先以投影到语言宽度的视觉行和问题词余弦相似度做软合取，结合平滑且去范数偏置的图像显著性，选一组提问证据；第二个分支用 CLS 加权设施选址，最大化每点到入选集合的最近相似度所覆盖的内容，补一组图像内生点（式8–9）。最后各块只对未被选作细槽的行按注意力池化，坐标取包含全块的注意力加权质心并四舍五入（式10）。细槽维数沿宿主，LLaVA 例 576→入口224（64粗、80图像、80问题）；Stage 2 用最后文本 token 注意力乘存活邻域密度后再 Top-K、层平均128。全程无额外训练参数、数据或 epoch。第一阶段已经读问题，第二阶段才是语言层注意力再筛。[§4 pp.6–9](https://arxiv.org/pdf/2610.18399v2#page=6)

**消融（`primary-paper`）。** 图3 的144槽下，80细槽+64原位格点、+64统一全图均值、+64分块摘要的 RefCOCO A/B Acc@0.5 分别54.98/40.88、56.62/42.59、63.02/46.18，叙述明确固定后两种的空间布局；直接只给真值框内144原位 patch 为39.14/27.80。表4保持 Stage 1 总数224及同一 Stage 2；下列 REC 为两个 RefCOCO+ 子集相对原生值，OCRBench为原分。正文 §§3.2/4.3/5.3 与附录 A–J 给了有无粗槽及区域 vs 全图内容，未给在同粗/细槽数下仅改变池化包含/排除已选细槽的对照，也未给完全移除 Stage 2 后按相同实算量匹配的因果对照。[图3、表4](https://arxiv.org/pdf/2610.18399v2#page=12)

| C/图像 I/问题 Q（表4） | OCRBench | DocVQA | Gen.／REC |
|---|---:|---:|---:|
| 0/224/0 → 64/160/0 | 200→209 | 20.9→19.4 | 93.6→92.9%／83.6→89.0% |
| 0/112/112 | 213 | 21.2 | 93.9%／95.5% |
| 0/0/224 → 64/0/160 | 242→226 | 20.8→19.3 | 93.9→92.2%／97.0→101.8% |
| 64/80/80 | 262 | 20.4 | 95.4%／102.7% |

**附录与计时（`primary-paper`）。** 附 A 图8 展示问题支对瓶子不存在却回答“有”、图像支和混合支答对，提供保留周边证据的案例。附 D 表6 去范数相关部分将最高范数5%的注意力质量占比由64–75%压至46–50%。DocVQA 在表4按当前固定预算加粗槽时挤占细槽，应按精细文本被稀释的解释处理，原文未直接报告对错转移或把原因归到某类文档。Qwen2.5-VL-7B 表3保25%时 OCRBench 842→711、DocVQA 94.7→90.3（Nüwa 为680/87.8），附 G 另有 LLaVA-NeXT。附 H 表10 的 LLaVA-1.5-7B TextVQA 层平均128行，原生→Bifocal prefill 50.36→28.61 ms、TTFT 89.32→70.61 ms、13.5→13.4 GiB；同平均行的 HiPrune 为24.40/64.75 ms、VisionZip 24.37/65.42 ms。表10没有把 TTFT 的非 prefill 残差42.00 ms归到路由、视觉塔或调度，也没列该计时批量、硬件和 warm-up。等层均预算下首几层仍有不同入口行数。[附录 G–J](https://arxiv.org/pdf/2610.18399v2#page=27)

**机制净值（`workspace-inference`）。** 区域粗内容加原位细槽能让结构任务受益，单独把层均 K 锁死可看到 OCR 与定位间存在分配代价。去重复配方的价值仍需普通池与残余池在同 ROI、同锚、同 K 下直接比较。

**对四切口的启示（`workspace-inference`）。** ①加残余池为学习空间和 DCT 的对照，另以保留细槽的普通池做独立因果臂。②同物理行另列入口和层均量，用闭环图算早期预算。③同时测问句支和盲图支，存在性误报须有高相关伪候选。④固定细点并原位回写频率增强，报告对粗背景和正常亮纹的影响。

<a id="p13"></a>

### 13 · Glance-ETD

**身份与实读。** Wang 等，*Glance, then Select: Evidence-Tempered Visual Token Selection for Extremely Compressed Multimodal LLMs*，arXiv:2611.20006v1，2026 预印本。本轮实读正文 §§3–5 PDF pp.3–9 和附录 A–F pp.13–27（算法 S1，表 S4–S18），逐页核了双通路、数据重叠、zoom 和计时协议。[原件](https://arxiv.org/pdf/2611.20006v1)

**机制与训练（`primary-paper`）。** 原图视觉 patch≥4,096 时，像素 2×2 平均后以1/4序列做全注意力概览；对粗格的得分最高25%读取原像素对应 patch，用同塔在第二程把这些行联成一个全注意力序列，沿用原绝对/旋转坐标。merger 后其余粗特征复制到四个原生位置，形成原长候选格。末端从格内取严格5% LLM 行，逐步最大化 $d_i(Np_i)^{0.25}$，$d_i$ 是到已选集合最近余弦距离。两个阶段共用1.9M scorer（256维交叉注意和 MLP）；scorer 训练在冻结特征上，用 TextOCR 对齐及 Visual-CoT 框，把各格被框覆盖比例作名单式目标，422K记录、每轮采样60K、共3轮。宿主的视觉塔和 LLM 用 LT-OPD 学生 rollout 自蒸馏175步，14K prompts 含替换入的1.5K空间题，训练时两级用多样性选择以独立于 scorer，视觉学习率 2×10⁻⁶ 是原配方10倍。表 S4 在8 A800 上1 rollout、256输出上限 4.7 h，8 rollout、1024上限17.4 h，表内同预算 retention 90.7/90.1（floor-32）。[§3、附 B.4–B.5](https://arxiv.org/pdf/2611.20006v1#page=16)

**消融（`primary-paper`）。** 表2 的 Qwen3.5-4B、三种子、九集，在严格5%下拆出 10×视觉学习率、证据选择、早编码，表1则是十四集。表 S7 同构 scorer 在冻结 LLM 下 ETD 九集保留 422K框83.8%、14K框81.1%、422K框不读问题81.3%、14K无框 LearnPruner 75.8；最后一臂也改监督目标，不能直接解释为纯删框效应。D.3 去除851个与评估近重复训练图后，原 scorer→去重在完整模型九集93.3±0.4→93.1±0.7。表3 同种子同档场景，重新编码的 top-p→多样性→随机给92.9→91.9→90.9，V* 82.7→77.5→73.8。附 D.4 的余弦正则权重试验中，精读12.5/25/50%粗格的四个高清集平均在问句相关选择下56.0/58.2/58.9（多样性55.3/55.0/57.8），HR-4K TTFT 12.5%档约1.2–1.3 s、50%档约2.0 s。仅低分辨率 vs 两级在 S5 有同训控制，2×2 概览倍率本身未做尺度 sweep。[表2–3、S5/S7–8](https://arxiv.org/pdf/2611.20006v1#page=7)

| 九集、Qwen 4B 严格5%（表2） | 保留率 | TextVQA／OCRBench |
|---|---:|---:|
| 冻结 dense：DivPrune→ETD | 75.8→83.8% | 49.2→70.2／264→426 |
| dense DivPrune 自蒸馏 1×→10× ViT LR | 85.3→88.8% | 64.7→70.4／394→489 |
| 同10×配方 dense DivPrune→dense ETD | 88.8→92.5% | 70.4→76.3／489→597 |
| 同10×与 ETD，加 Glance 视觉前端 | 92.5→93.3% | 76.3→76.3／597→590 |

**附录与计时（`primary-paper`）。** S14–S15 单张 A800-80GB、BF16 FA、B1、每集30问中位、3次预热，以 CUDA 同步 hook 拆 ViT/scorer/selection/LLM prefill/CPU 余项。HR-4K 原生/末端ETD/Glance的 TTFT 4035/3355/1290 ms，E2E 4329/3658/1588 ms，B1/B8峰值 13.0/33.9、13.3/13.3、12.1/12.1 GB。相对原生，Glance 在 Qwen TextVQA TTFT/E2E 0.89/0.96×、MMBench 0.88/0.95×、MMMU 0.85/0.95×、InfoVQA 0.95/1.14×，2–3 ms scorer 之外另有逐贪心选择；S17 8K CPU 预处理 865 ms。4,096阈值是物理 patch，§D.4 每图都走概览时九集91.4→89.6（此对照用余弦正则权重）；2048/3072/6144阈值单种子 ret 91.3/91.4/91.8，低阈值伤中尺寸 OCR。S13 的九集同宿主 dense+ETD→Glance 为 Qwen4B 92.5→93.3%、Gemma 91.3→91.1、GLM-4.6V-Flash 89.3→88.2、InternVL3.5-8B 86.3→83.8，后两者单种子、各宿主另训 scorer，InternVL 精读整 crop。Gemma S15 的 HR-8K/HRScene E2E 0.93/0.96×，所以小 Qwen 需要重新测阈值。[附 E–F 表 S13–17](https://arxiv.org/pdf/2611.20006v1#page=24)

**机制净值（`workspace-inference`）。** 正向证据有两种：给定同自蒸馏日程，ETD 对阅读分数较强；给定 ETD 与高学习率，双程编码主要省高清塔算量，分数小幅变化并含 OCR 退化。低负载交通固定开销和 8K 的 CPU 处理会改变净时延，须以原图 patch 数和计时段共同确定有效区间。

**对四切口的启示（`workspace-inference`）。** ①保留整秩候选回填、实际送入 K、视觉实际处理行三本账，末端换编码只改指定位置。②复用 2×2 粗看、固定精读比例、同延迟缩图、分辨率回退对照和高尾端 CPU 单独计时。③复用 box/无问句/打乱问句/同真值 K，按实体去重。④只在同 25% ROI 中做局部频率操作，跟踪漏选和细小特征损失两项。

<a id="p14"></a>

### 14 · SpecFlow

**身份与实读。** Li 等，*Spectral Heat Flow for Conservative Token Condensation in Vision-Language Models*，正式 ICML 2026，PMLR 306:67871–67889。本轮以 arXiv:2607.10640v1 为数字定位（pp.3–9 §§3–5、pp.13–19 附 A–E），并取 PMLR 正式原件核对附 B.2 和 C.1–C.3。两稿均包含补充推导及测时报表。[PMLR 会议页](https://proceedings.mlr.press/v306/li26ce.html) · [v1 原件](https://arxiv.org/pdf/2607.10640v1)

**机制与训练（`primary-paper`）。** 全视觉塔后对 $Z\in\mathbb R^{N\times d}$ 构造余弦近邻图，边对称化、softmax 成行随机矩阵 $W$，从 CLS 注意力得到种子 $s$。式2 $e_{t+1}=(1-\alpha)s+\alpha W^T e_t$，$1-\alpha$ 是重启系数，扩散只改能量优先级。重排为 $H\times W$，在子块高宽均至少 $2m$ 且 $\sigma(c)>\delta$ 时递归四分；叶区按质量分配 $q_c\propto\sum_{i\in c}e_i$，再整数容量修正和局部 Top-K。被删行能用均值及距均值最远的一个原槽组成两枚附加摘要，式15–16，保留宽度 d，无训练或增量权重。算法2先取 K 个原槽、可追加两槽，正文表的192/64无法逐行确认是否计入摘要。附 A 证明扩散和均值性质以及预算容量，叶区按能量取整并无每叶至少一个的约束。[算法1–2、式8–16](https://arxiv.org/pdf/2607.10640v1#page=4)

**消融（`primary-paper`）。** 图2/3 的数据直接读柱注。正文 §5.3 将图2误写为图3，已按图题复核。已查主文 §§3–5、附 A–E：有 α 的数学域与作用，有 $m,\delta$ 的分裂条件，未见重启系数、最大树深度/阈值的单因素数字或启闭两枚 sink 的等总槽对照。§5.3 图的 Top-K 和 Uni Crop 给准确率；HiRED 没出现在 C.1 测时对照，Uni Crop 图也没报时延。表4 在 Qwen2.5-VL-7B 同名义64字样下 HoloV→SpecFlow 综合87.3→89.4%、TextVQA 63.6→69.4，原生84.8；正文没有钉死无 CLS 宿主的种子取法，跨宿主复用应重查实现。[图2–3、表4](https://arxiv.org/pdf/2607.10640v1#page=7)

| 消融或时延（v1） | GQA／TextVQA 或 prefill／E2E |
|---|---|
| 图2 Token attn／CLS attn／kNN | 49.6／51.1／55.3 与 50.3／51.5／54.9 |
| 图3 Top-K／Uni Crop／四叉树 | 52.8／54.0／55.3 与 51.3／53.5／54.9 |
| 表5：名义192，FastV／HoloV／SpecFlow | 42.0／22.0／24.5 ms 与 .284／.248／.259 s |
| 表5：名义64，FastV／HoloV／SpecFlow | 29.0／14.0／15.5 ms 与 .249／.221／.229 s |

**附录与计时（`primary-paper`）。** 附 B.2 固定扩散2步、叶边下界 $m=4$，基线设置按各自论文。RTX A6000、LLaVA-1.5-7B，表5 dense 86.6 ms prefill／.397 s E2E／19.2 GB；SpecFlow 64行峰值14.8 GB。192/64行的 kNN 1.1/1.1 ms、扩散 .6/.6 ms、树＋TopK＋sink .9/1.2 ms，合计2.6/2.9 ms。表7 64行 FLOPs dense 8.12T、FastV 1.64T、SpecFlow 1.26T。C.1 与 E 核查范围未列匹配的 warm-up、生成长度、批量/精度或独立 sink 时间。§E 明列小目标、密 OCR、计数和稀有属性的两枚摘要可能不足，两维空间四分未显式建模时间轴。作为静态实现证据，发布 commit `754c563908fa3ee80ce43cc0f8c8181fbfee49b9` 的 `heat_flow_simple` 默认 $k=25,\alpha=.7$，重启系数 .3，`prune_tokens_with_quadtree` 默认 $\delta=10^{-4}$、两汇总行从配置的总 K 中先扣。该版本的默认值与论文各测试行的配置证据分别记录。[附 B.2–E](https://arxiv.org/pdf/2607.10640v1#page=16) · [发布实现](https://github.com/Lzy-dot/SpecFlow/blob/754c563908fa3ee80ce43cc0f8c8181fbfee49b9/llava/model/utils.py#L24)

**机制净值（`workspace-inference`）。** 免训练测试支持在语义近邻图上平滑分配优先级、在空间上自适应分区，这份证据针对选区与留点。摘要贡献仍未从组合系统分离；平均或离群摘要对散落指针、反光和细划伤的证据可能过粗。

**对四切口的启示（`workspace-inference`）。** ①用相同叶区、K和锚的 Uni Crop/局部峰值/学习空间盆池替换 DCT；加全局低频替代均值摘要并从总 K 中扣位。②图构造发生在完整塔后，须单独计高分图近邻代价。③固定每叶预算比 Laplacian、图能量与真值分配，记录是否保证非空叶。④在固定 ROI 对比细局部增强，避免把图谱传播的平滑解释为局部 DCT 增益。

<a id="p15"></a>

### 15 · S²Prune

**身份与实读。** Jia、Tang、Yang，*S²Prune: Spatially Structured Visual Token Pruning for Multimodal Large Language Models*，WACV 2027 官方已接收。本轮读 arXiv:2609.01224v1 正文 §§3–5 PDF pp.2–8、附录 pp.11–末页，含 A.1–A.6、算法 S1–S2、空间偏置和 Qwen 扩展结果。[WACV 名单](https://wacv.thecvf.com/Conferences/2027/AcceptedPapers) · [原件](https://arxiv.org/pdf/2609.01224v1)

**机制与训练（`primary-paper`）。** 672² 预处理的 Qwen2.5-VL-7B 以14 px patch 和2×2 merger，物理视觉塔 48×48 行、进入第一个语言块576行。对整张灰图作四邻 Laplacian（仅外边界复制），逐粗区在响应图裁区取方差，逐图 min-max；每区先1槽，剩余按结构分数分配并封顶、饱和区以最大余数重分。每粗区再沿长边递归平分为对应数目的非空小格，首个 LLM 块后每小格取 ERC 最大者，即输入到输出的残差变化 L2 范数。后续层物理移除其他视觉行，原顺序及 M-RoPE ID 保留。无新参数/训练。附 A 的默认预算32/64/128/192 对应 4²/5²/8²/9² 粗区，以 $G/B$ 计算，50%/39.1%/50%/42.2%先作为保底。[§4，附 A pp.11–12](https://arxiv.org/pdf/2609.01224v1#page=11)

**消融（`primary-paper`）。** 图7 保持 64槽、同粗分区和 ERC，仅换配额；TextVQA 的方差收益较明显，VizWiz 与 FFT 仅差0.1点。表4 固定分区、配额、裁减层，在5×5粗网格内比较代表点：Random/hidden norm/全问题注意力/末词注意力/ERC 三任务均分69.3/64.7/71.8/72.3/73.6，TextVQA 44.9/30.5/52.4/53.8/55.2。图5 对三任务按结构异质性切片，高异质子集在 B64/B32 的自适应密度胜等密度 1.39/2.79 点，低异质优势小；均匀的竞争力取决于图内容。附录扩展192档用于汇报更宽 K，保底比例同时变动。[图5/7、表4](https://arxiv.org/pdf/2609.01224v1#page=8)

| 区域配额（图7） | MMMU | TextVQA | VizWiz |
|---|---:|---:|---:|
| Uniform／FFT／有效秩／Random／Laplacian | 45.7／44.6／44.9／45.4／46.3 | 53.4／53.4／52.8／52.6／55.2 | 30.4／30.9／30.5／30.8／31.0 |

**附录与计时（`primary-paper`）。** A 中对内边界保留跨区邻居，最小数值阈值取对应浮点机器 epsilon，配额余量按小数余量→score→raster tie-break。附 D p.14 表 S3 同64槽试 4²/5²/6²/8² 网格，保底25%/39.1%/56.25%/100%，随格径和边界一起变，四集 Acc.74.0/73.9/73.9/73.4，TextVQA 54.6/55.2/53.8/52.9；同32槽用3²/4²/5²，Acc.67.7/68.2/68.5。表3 单 RTX 5090，B64，POPE accuracy 71.3→62.3、prefill 56.97→28.66 ms、FLOPs 8.181→1.596T、KV 31.50→4.50 MB。表1 POPE 用 F1，表3的 KV 仅缓存；§5.4 和附 A–E 未见单独粗配额耗时或整任务 TTFT。表2 跨 LLaVA-OneVision-7B 报80/160档；原网格及坐标接口须按宿主处理。附 E 的 POPE 配图为筛选出的成功案例。[表2–3](https://arxiv.org/pdf/2609.01224v1#page=8) · [附 D–E](https://arxiv.org/pdf/2609.01224v1#page=14)

**机制净值（`workspace-inference`）。** 同 K 的分解实验分别支持结构分配和 ERC 各自的净收益。代价是全视觉塔加首个 LLM 块仍用完整视觉行，空间高频对粗区域只能表示结构复杂度，易给高光、网纹和背景边缘分配过多预算。

**对四切口的启示（`workspace-inference`）。** ①固定粗网格配额及代表，编码对手采用当地原槽与无重训练 Laplacian。②测完整塔+首语层，作为早压的下游对照。③在相同预算拆比较均匀、FFT、Laplacian、正常模板残差和有标签 scorer，按纹理异质性与反光分桶。④Laplacian 与 DCT 增强共享频率偏好时固定 ROI，避免双重强调背景峰。

<a id="p16"></a>

### 16 · QLIP

**身份与实读。** Chickering、Li、Chen，*QLIP: A Dynamic Quadtree Vision Prior Enhances MLLM Performance Without Retraining*，ICLR 2026。本轮读 arXiv:2505.23004v2 的 §§2–5 PDF pp.3–9、并入的 §§A–H PDF pp.14–24。正式独立补充由 OpenReview 的可索引全文页核对 §E（附件 p.10，印刷 p.23）与 arXiv 同页内容一致；其余附录采用合订版。[正文](https://arxiv.org/pdf/2505.23004v2) · [独立补充 §E](https://openreview.net/attachment?id=DSq3r8PjpQ&name=supplementary_material#page=10)

**机制与训练（`primary-paper`）。** 图像短边先定位到目标尺度，整 patch 边缘裁切，按 2 的幂边长方形覆盖可四分区域，其余 patch 原样。每个像素块依原文式2方向导数 $D(I)=\max_{x,y}(\partial_x I+\partial_y I)$，低于 α 或不可分就作叶；大叶缩回14×14，再由 CLIP 嵌入。每个二维坐标经48 Fourier features 和四层宽1024 MLP 得1024维位置向量，加进 patch embedding。ImageNette 约10K、冻结 CLIP 和语言主干，只训 MLP 100 epoch，B14、Adam 7.5×10⁻⁵、短边≤560、训练有10%随机合并；对齐 336² dense 的 CLS L2 加24×24原坐标表 L1，权1，4张 L40S 11h（超参搜索时间未跟踪）。[§3、附 B–C](https://arxiv.org/pdf/2505.23004v2#page=15)

**消融（`primary-paper`）。** 表1 给各模型 sweep 最优，V* 7B 42.4→53.4、13B 45.0→58.6，7B 的 MMBench 62.5→59.7、RealWorldQA 49.0→47.3。图5 在无四叉树的不同分辨率比较坐标 MLP、双三次和双线性，后两者在 V* 平均低过原生；图7随机每设置重复10次，以相对576的实际 K 为横轴，故可看相近 K，附表3–6 的相同 α 列两条路径并非相同 K。附 D 的 V* 短边224–700步28，定向阈值0.05–3.0；同短边 7B 364、α0.05/0.50/3.0 得52.36/53.40/41.88，13B 476、α0.05/1.30/3.0 得49.21/58.64/39.27，最佳随分辨率移动。13B 随机同短边476、参数0.30得47.12，该点用于展示随机 sweep，近等 K 证据来自图7及附 G 图18–19。[表1、图5/7](https://arxiv.org/pdf/2505.23004v2#page=7) · [附 D.9](https://arxiv.org/pdf/2505.23004v2#page=21)

| LLaVA-QLIP 模型，V* | 原生→最佳 | 固定短边处的定向阈值变化 |
|---|---|---|
| 7B | 42.4→53.4 | 364：α 0.05/0.50/3.0 → 52.36/53.40/41.88 |
| 13B | 45.0→58.6 | 476：α 0.05/1.30/3.0 → 49.21/58.64/39.27 |

**附录与移植（`primary-paper`）。** §E 认为 Qwen 的原生多分辨率和二维 RoPE 已覆盖 CLIP 的位置插值问题，实际尝试四叉树选块时卡在相邻 patch 组成 token merge 单元，破坏直接把任意大小四叉树叶当作独立标准 ViT patch 的假设，因此没给 Qwen 结果。文中把相邻 patch 的 merge 概括为进视觉编码器前发生，只引用为作者对移植障碍的描述，Qwen 家族具体预排与融合位置以各型号代码为准。§A 表明未验证稠密分割、其他训练库，B 定性称造树较便宜，D.10 明说评估未跟踪运行时间，因此全稿没有 TTFT、峰值显存或定量前处理拆分。[附 A/B、D.10、E](https://arxiv.org/pdf/2505.23004v2#page=23)

**机制净值（`workspace-inference`）。** 在已冻结的 CLIP/LLaVA 中，位置拟合和像素自适应 patch 都有可辨贡献。最优 V* 同时涉及分辨率、阈值、训练 MLP 和每图 K，适用边界不能由最佳值泛化到固定压缩预算或工业分割。

**对四切口的启示（`workspace-inference`）。** ①以原坐标输出和同尺寸 resize 作为空间编码对手。②移植 QLIP 分数和树规则时，以目标 Qwen 的原生 2×2 merge group 为原子，分别核物理行、位置和等时缩图。③保留逐图相同 K 的随机四分、梯度和监督臂。④位置 MLP 中的 Fourier 特征用于坐标回归，需对同 ROI 局部频率内容另做实验。

<a id="p17"></a>

### 17 · APT

**身份与实读。** Choudhury 等，*Accelerating Vision Transformers with Adaptive Patch Sizes*，ICLR 2026。实读作者刊印 arXiv:2510.18091v2 PDF §§3–4 pp.3–10、附 A–C pp.17–24，并对读 OpenReview 正式版 p.8 表3、p.17 附 A、p.19 附 B/C 和 p.24 末页图14。两份24页文件在这些位置一致，附录止于 C。等吞吐的 0.4 点差值见主表 3。[OpenReview 正式 PDF](https://openreview.net/pdf?id=SzoowJtd14#page=8) · [ICLR 排版 arXiv v2](https://arxiv.org/pdf/2510.18091v2)

**机制与训练（`primary-paper`）。** 在输入像素上分灰度直方图，$H=-\sum p_i\log_2p_i$，由粗往细递归，低于该尺度 τ 的块保粗。LLaVA 从336²、14×14细块出发，28×28粗块用 τ=5.75，未合并的原生 24²=576 槽。每粗块缩回14²嵌入，同时对子 patch 分别做同一个 $E$，过2×2卷积降采样及零初始化线性，加到粗向量，输出与原 patch 同宽；位置插值、跨图可变长 sequence packing 与分块注意力以减少实际算子长度。使用已 SFT 的 LLaVA-1.5-7B/13B，在原数据/迭代量约5%续训，仅更新新卷积分支/MLP，原配方学习率降到1/10；原件未按这一宿主列新增总参数。分类和 EVA-02 检测/分割是另外的更新方案，分割和检测更新全模型。[§3、§4.3、附 A](https://arxiv.org/pdf/2510.18091v2#page=17)

**消融（`primary-paper`）。** 主表3 的等吞吐 7B/13B TextVQA 均只比 resize 高0.4点，7B 的 GQA 升0.3而 POPE 低0.2；表里未列各臂实际平均 K、数值置信区间。随机粗合并吞吐更高一点但 OCR 掉得更多。表7是在分类实验的随训/训前对照，原模块88.15/88.15，普通 residual 87.40/87.52，非零初始化87.50/87.81，零初始化87.98/88.13，未在同 LLaVA 预算证明卷积分支单独贡献。附 C 图8 的阈值 sweep 对336分辨率 ImageNet，多模型在 τ 超过约6.0后准确率明显下降，图9同 K 标的比较熵、Laplacian、缩后还原误差时三者差距小，激进压缩时熵占优；未报对 LLaVA OCR 的阈值敏感度矩阵。[表3/6/7](https://arxiv.org/pdf/2510.18091v2#page=8) · [图8–9](https://arxiv.org/pdf/2510.18091v2#page=19)

| 表3 TextVQA（图/秒，准确率） | 原生 | 随机 | 等吞吐缩图 | APT |
|---|---|---|---|---|
| LLaVA-1.5-7B | 3.70，58.2 | 4.58，54.1 | 4.51，56.5 | 4.51，56.9 |
| LLaVA-1.5-13B | 2.22，61.2 | 2.79，55.7 | 2.72，59.1 | 2.72，59.5 |

**附录与计时（`primary-paper`）。** B 文档为分类8 A100、其他训练8 RTX A6000，单卡推理/吞吐/FLOPs；主表的 Img/s 与 TTFT 定义不同，没报该 TextVQA 各分段时延和峰值显存。表6 在 τ=−1 无缩槽时仍付改造固定开销，例如 ViT-L 336/14 从395→360图/s。图6 分类条件 τ=5.75 下 ZeroConv 约总时间10%，下游减行抵消后净快33%；CPU dataloader 熵靠多核与 GPU 重叠，单请求未必可重叠。附 A 的对照先进实现为开启 FlashAttention 移除了部分对手的加权注意力操作。正文/附 C 将一般阈值写5.75，图10图注明写5.5，LLaVA 数值按附 A 的5.75。[附 A–C](https://arxiv.org/pdf/2510.18091v2#page=17)

**机制净值（`workspace-inference`）。** 早层物理缩行能节省主塔，卷积支路在分类同条件有正向证据。对于当前文字任务，终端可见的额外优势只有表内0.4点，训练机会与计时段需匹配后再解读。

**对四切口的启示（`workspace-inference`）。** ①同 ROI/K 的可学卷积为重要空间读出对照。②把等 TTFT resize 加为硬对照并单列熵、卷积和 packing，检查低负载净开销。③固定大小分配比较灰度熵、Laplacian、重建差和监督，做多设备阈值验收。④在同区域的粗槽保留小卷积高频残差，比较 DCT 是否在同训练量和位置下增加微缺陷召回。

<a id="p18"></a>

### 18 · SmartRes

**身份与实读。** Sun 等，*Dynamic Resolution Routing for Efficient Egocentric Grounding*，NeurIPS 2026（官方会议名单）；以 arXiv:2608.01638v1 读取正文 §§3–5 PDF pp.3–9、附录 A–F pp.14–18（网格、数据、损失与 Attn2HR）。[会议](https://neurips.cc/Downloads/2026) · [原件](https://arxiv.org/pdf/2608.01638v1)

**机制与训练（`primary-paper`）。** 将 LR/HR 图按 $\sqrt{r}$ 放缩，再按 Qwen2.5 的14×2=28px 步幅对齐。LR 塔第30层特征 $F\in\mathbb R^{N_{LR}\times D_v}$ 给轻量视觉 MLP 做 sigmoid 和阈值0.5，训练用 STE 过离散掩码；HR 按附 A 的 floor 比例映射只运行被激活的原坐标块。LR 跑完其余视觉层，原行以 raster 遍历，选中父槽由其高清子槽替换，其余保持 LR，送原投影器和语言头。框栅格 BCE 与 $[m-(\mu_{FG}-\mu_{BG})]_+$ 联合答案序列交叉熵。作者称所有对照同 Qwen2.5-VL-3B、同 LoRA rank、同3 epochs、基准学习率10⁻⁴，SmartRes router 另以5×10⁻⁴更新；正文与附 A–F 未列实际 LoRA rank 值、所命中的完整模块列表和 router 总参。训练2张 H100-96GB。[§3.2–4.1 pp.4–7](https://arxiv.org/pdf/2608.01638v1#page=4)

**消融（`primary-paper`）。** 表3在 EgoIntention 两个分集用 32–33% 行，缩图27.47、同布局随机32.15、Attn2HR 36.12、BCE 45.35、BCE+hinge 49.39。FG-Recall 37→54%，精度24.7→31.1%，输出比32.94→33.05%，图5也呈现3,000 token 的分布。附 C 表5 Dice/Focal/Tversky/hinge 对应 FG-Recall .42/.45/.49/.54、总体46.85/47.82/48.15/49.39。表3b layer 2/15/30 的 FG-Recall 47.1/51.8/54.2%，P@.5 47.82/48.95/49.39；阈值 .3/.5/.7 下49.41/49.39/46.20，LLM prefill FLOPs 4.82/4.05/3.10T。真值 oracle 58.45 时实际18.97%行、FG 覆盖100%，用于反映规则上限，需要单列预算。附 D 的 Attn2HR 固定全部 HR re-encode 与拼接，取第30层受注意力均值 Top25父槽，给相近预算下纯选区对照。[表3、附 C/D p.17](https://arxiv.org/pdf/2608.01638v1#page=17)

| 表1：Ego4D + EgoIntention Context/Uncommon 跨三分集 | 实际平均入口比例 | 宏 P@.5 | GPU latency |
|---|---:|---:|---:|
| 原生 | 100% | 59.33 | 553.6 ms |
| 缩图约32%／Lite 设置 LR 10→HR 50% | 32%／33% | 29.23／51.11 | 240.8／252.6 ms |
| 缩图50%／Pro 设置 LR 10→HR 100% | 50%／55% | 48.37／53.11 | 323.6／365.8 ms |

**附录与计时（`primary-paper`）。** 附 B 表4 的 Ego4D/EgoIntention 均值分辨率1825×1270/1844×1297，小物分别17.07%/10.07%；RefCOCO 系列均值554×486，小物0%，Pro 只留42%而不是55%，P@.5 70.88（表2，50%均匀缩图64.78、原生87.95）。§4.1 表1时间用单 H100-96GB、同步 `torch.cuda.Event` 的 GPU latency，不包括可核对的 CPU 解码、阈值筛选/独立 router/预热和视觉及语言逐段账；FLOPs 列是 LLM prefill 口径。附 E 看手与对应工具的原位证据；无工业或跨模型尺寸迁移结果。表5 caption 称 Ratio 为 HR retention，表3相同 ablation 数字及 §4.2 则用于最终视觉行预算；读者需区分选中的 LR 比例、HR 分支上限和最终入口占比。[表1–2、附 A–F](https://arxiv.org/pdf/2608.01638v1#page=7)

**机制净值（`workspace-inference`）。** 约同预算下同组消融直接支持任务监督及类别间隔对稀疏前景覆盖的作用。29.23→51.11 来自高分第一视角定位和有框训练的整套适配，覆盖证据不能直接推到表盘、多处微缺陷或零样本异常辨识。55% Pro 对50%缩图差距显著小于32/33档，分母、真实预算和 GPU 时延要同时报告。

**对四切口的启示（`workspace-inference`）。** ①冻结相同 LR/HR 区与装配顺序后比较内容；不能让候选编码额外扫图。②小 Qwen 首选匹配整图缩放、两程物理行和端到端 TTFT，给同训练、计时段与实际入口。③用 BCE、等预算 hinge、标注 oracle、同配额随机以及独立盲显著性，报告前景召回/精度及正常误报。④固定已命中 ROI 后核实反光或小尺寸导致的漏选是否仍能靠局部增强补足。

<a id="p19"></a>

### 19 · LLaVA-UHD v3

**身份与实读。** Sun、Zhang、Song 等，*LLaVA-UHD v3: Progressive Visual Compression for Efficient Native-Resolution Encoding in MLLMs*，作者官方工程页披露 ECCV 2026 接收。本轮用 arXiv:2511.21150v1（2025 年上传）阅读正文 §§2–4 pp.3–9 和附录 A.1–A.8 pp.14–23，尤其附 A.3–A.7、表4/5/7/8 和图5/7/8。[官方项目](https://github.com/thunlp/LLaVA-UHD) · [论文 v1](https://arxiv.org/pdf/2511.21150v1)

**机制与训练（`primary-paper`）。** ViT-UHD 先用 PI-resize 重映射 patch 嵌入权重，以更小的 patch 取样；塔内预定层对不重叠的2×2局部窗把四个 $D$ 维行压成一行。CA 用 $f_\theta([x_i;\bar x]):2D\to D$ 估每通道空间 softmax，零初始化令其起始为均值；每次物理压缩把后段行数降为1/4，末端变换及 MLP projector 接 Qwen2-7B。主模型 MoonViT-SO-400M，三阶段对齐4.3M、联合预训练5M（含重播）、SFT 13.3M（表6的数据池，含图表/OCR），约32 A100-80GB ×300h。表4模块消融另用 SigLIP2-SO-400M、558K projector 对齐加858K联合微调，新增早压组另有视觉预对齐。§3、附 A.4 未独立报 CA 这一 MLP 的参数总量。[§3、表1、A.3–A.4](https://arxiv.org/pdf/2511.21150v1#page=18)

**消融（`primary-paper`）。** 表4 基线已经在27层用 pixel-unshuffle，故1024是已压的语言槽。表注称各配置均在27层使用 pixel-unshuffle，行内 WTC 计数与是否展示末端步存在差异，原样保留表的层号与实际出口 K。CA 对 AvgPool 同256槽、同消融训练协议下 +2.2 OCR&Chart、+1 ms TTFT，同时相对已压基线仍低6.2点。图5 固定 P=8、1024²：不压16384行1910 ms，单插18层/4层同4096行636/498 ms，插4/18层1024行181 ms，三插4/14/27、4/18/27、4/24/27 同256行119/123/130 ms，四插4/14/24/27 的64行117 ms；与表4 RPE行160 ms的消融条件分开。图7 示早插 pixel-unshuffle 扰动收敛更强，AvgPool 更稳，CA 又提升末表平均。[表4、图5/7](https://arxiv.org/pdf/2511.21150v1#page=9)

| 1024² SigLIP2 + 同 Qwen2-7B（表4） | 入口行 | TTFT | 平均／OCR&Chart |
|---|---:|---:|---:|
| 基线：P16，末层压缩 | 1024 | 233 ms | 62.1／61.8 |
| AvgPool／CA／pixel-unshuffle：P16，4/18 | 256 | 82／83／83 ms | 59.2／60.7／57.5，53.4／55.6／53.5 |
| RPE：P8，4/18/27 | 256 | 160 ms | 63.0／64.6 |

**附录与计时（`primary-paper`）。** §4.2 表4 TTFT 单张 A100-80GB、BF16、FA2，1024²、100次取均值。A.1 表5 在统一 Qwen2-7B、六个指标下列不同分辨率，ViT-UHD 1024² 为67.5/121 ms、MoonViT 同分辨率66.9/296 ms；较小 MoonViT 768² 为67.1/146 ms、Qwen2.5-ViT 768² 为66.7/138 ms，但分辨率、视觉塔和实际 token 都变化，未严格等 TTFT 配对同一 resize baseline。A.5 表7 跨 MoonViT/SigLIP2 的 PVC 绑定 RPE、插深和适配；表8 让两臂都看额外同一4M预对齐，再给同558K/858K，MoonViT GNE→ViT-UHD 776→380最大槽、均分64.11→64.26、TextVQA 72.93→71.73；仍是系统对照。图8 比 GNE/SBE/PVC 的分辨率曲线，最大点标注视觉阶段低约70.1%、MLLM约52.4%，未单独给 CA overhead、峰值显存或等 TTFT 缩图读数匹配。A.7 指超过4K仍会达到二次注意力的延迟瓶颈；A.8 给对比案例，无专业工业留出数据。[附 A.1、A.5–A.8](https://arxiv.org/pdf/2511.21150v1#page=19)

**机制净值（`workspace-inference`）。** 同早压位置、同输出槽及训练配方的 Avg/CA 比较支持学习式空间编码作强对手，OCR 的恢复只有部分。把同一个压缩点前移后，更多视觉层用短序列，插层、分辨率和预对齐各自有独立成本，RPE + PVC 仅能标为系统增益。

**对四切口的启示（`workspace-inference`）。** ①保留同局部地址的 CA、均值和固定/可学频率对照。②设计 4/18式早晚插点、物理稀疏和等 TTFT 缩图，注明最后一层原生 merger 是否已压，并对照同预对齐。③原法没有稀疏监督 ROI，换 scorer 时保持训练和输出量。④固定重点槽再换带通表示，按高光、低频污渍、跨块字符分报；CA 的逐通道不同权重是强替代。

## 工业缺陷定位与监督选区

<a id="p20"></a>

### 20 · FE-CLIP

**1. 身份与本轮实读范围（primary-paper）。** Gong 等，*FE-CLIP: Frequency Enhanced CLIP Model for Zero-Shot Anomaly Detection and Segmentation*，ICCV 2025 正式版，印刷 pp.21220–21230。核读正文 PDF pp.2–8（§§3–4、式1–5、图2–5、表3–5），独立补充材料全部 pp.1–3（§§1.1–1.4、§2、表1–5、图1–2），并回看缺陷与正常边缘共同响应的热图。 [ICCV 正文 §3](https://openaccess.thecvf.com/content/ICCV2025/papers/Gong_FE-CLIP_Frequency_Enhanced_CLIP_Model_for_Zero-Shot_Anomaly_Detection_and_ICCV_2025_paper.pdf#page=4) · [独立补充材料](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Gong_FE-CLIP_Frequency_Enhanced_ICCV_2025_supplemental.pdf#page=1)

**2. 核心方法（primary-paper）。** 冻结 CLIP ViT-L/14@336，四个视觉阶段各读 H×W×D patch。FFE 在不重叠 P×P 窗上 DCT→单线性层及 GELU→iDCT，LFS 在滑动 Q×Q 窗上 DCT，将 Q² 组频响逐位置求均值后做卷积及 GELU。式2 将两臂按 λ=0.1 混到原 patch，整格回注下一阶段。补充材料的均值发生在频响应组轴，输出依然是空间 map。局部 map 和 CLS 图级分数跨阶段平均，式4–5 用图级 BCE 和像素 Focal+Dice。§4.2 以 MVTec AD **测试集**图级标签和真缺陷掩码微调后评其他库，评 MVTec 时换 VisA 测试集作源，Adam、9 epochs、lr=5e−4、总 batch 16、五次平均。式3 前另述可学习像素对齐 fc，训练文字只点名两类 adapter，fc 是否同训及新增参数总量未单列。 [正文 pp.4–5，式2–5](https://openaccess.thecvf.com/content/ICCV2025/papers/Gong_FE-CLIP_Frequency_Enhanced_CLIP_Model_for_Zero-Shot_Anomaly_Detection_and_ICCV_2025_paper.pdf#page=5)

**3. 核心消融（primary-paper）。** 下列每库顺序 P-AUROC/PRO｜I-AUROC/AP，百分数。正文 p.7 表3（MVTec｜VisA）：Conv 89.0/85.1｜87.8/94.5；94.8/89.8｜82.3/83.5。FFE 90.6/86.2｜90.0/95.4；95.1/91.3｜83.3/85.0。LFS 91.5/87.1｜90.6/95.7；95.5/91.8｜83.9/85.7。双臂 92.6/88.3｜91.9/96.5；95.9/92.8｜84.6/86.6。移除 FFE 的像素 AUROC 差 1.1/0.4 pp，移除 LFS 差 2.0/0.8 pp。表4 全换 FFT 为 92.8/88.3｜92.0/96.2；95.5/93.0｜84.1/86.8，DCT 即双臂行。FFT 实部和虚部分别处理，胜负随库和指标翻转。以下是附表4–5 完整块径消融，Q 是 LFS 滑窗，P 是 FFE 非重叠窗，另一个窗保持默认3。原文未测全图 DCT。 [正文表3–4](https://openaccess.thecvf.com/content/ICCV2025/papers/Gong_FE-CLIP_Frequency_Enhanced_CLIP_Model_for_Zero-Shot_Anomaly_Detection_and_ICCV_2025_paper.pdf#page=7) · [补充 pp.1–2 表4–5](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Gong_FE-CLIP_Frequency_Enhanced_ICCV_2025_supplemental.pdf#page=2)

   | 设置 | MVTec P-AUROC/PRO | MVTec I-AUROC/AP | VisA P-AUROC/PRO | VisA I-AUROC/AP |
   | --- | --- | --- | --- | --- |
   | Q=3 或 P=3 | 92.6/88.3 | 91.9/96.5 | 95.9/92.8 | 84.6/86.6 |
   | Q=5 | 91.1/87.2 | 90.9/94.9 | 94.7/91.7 | 83.5/85.7 |
   | Q=7 | 89.9/85.8 | 89.8/93.1 | 93.5/89.9 | 81.7/83.4 |
   | P=2 | 92.5/88.1 | 91.8/96.2 | 95.5/92.5 | 84.7/86.8 |
   | P=4 | 92.3/88.1 | 91.6/95.9 | 95.3/92.2 | 84.5/86.5 |
   | P=6 | 90.1/86.0 | 90.2/93.5 | 93.9/90.2 | 82.3/84.7 |


**4. 关键附录与开销（primary-paper）。** 附表2 只平均末3/末6/全部9组时，MVTec P-AUROC/PRO 依次 91.2/86.9、92.1/87.7、92.6/88.3，VisA 为95.2/91.7、95.3/92.4、95.9/92.8。拼接9组再卷积为92.3/87.9、95.2/92.4。附表3 λ=.05/.1/.2/.3 的 MVTec P-AUROC 为89.2/92.6/90.9/89.5，VisA 为94.5/95.9/96.1/94.1，故 .1 是综合默认档，VisA 单项峰值在 .2。正文 §4.5 给单 3090 上完整方法 125 ms，与 APRIL-GAN/AnomalyCLIP/VCP-CLIP/AdaCLIP 的105/120/128/160 ms 同报，正文与补件未给 FFE/LFS 逐臂时间、峰值显存或等算量 Conv。正文用变形饺子作思想反例，只有露馅时频谱更易突出。附图2 的示例则覆盖裂纹、切口、弯曲，部分强边缘仍响应。 [正文 p.7](https://openaccess.thecvf.com/content/ICCV2025/papers/Gong_FE-CLIP_Frequency_Enhanced_CLIP_Model_for_Zero-Shot_Anomaly_Detection_and_ICCV_2025_paper.pdf#page=7) · [附表2–3及附图2](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Gong_FE-CLIP_Frequency_Enhanced_ICCV_2025_supplemental.pdf#page=2)

**5. 真实方法价值（workspace-inference）。** 已站住的是受源域真掩码监督的双路局部频率适配，对两个目标库的特定普通 Conv adapter 有增益。FFT/DCT 接近且全部频组均值占优，最脆弱的是将增益扩大成高频独有、变换基独有或测试域外任意标签协议下的结论。

**6. 本方向的对照位（workspace-inference）。** 切口4保留 FE-CLIP 作同格残差参考，在同 ROI 里增加相同训练量及参数量的空间高通/线性卷积，单报正常金属强边缘误报。切口3如用异库真实掩码，清楚登记源库 split 并保证目标图/实体从未参与训练。切口1–2仍须单测槽数和实际早层减行。

<a id="p21"></a>

### 21 · FAIR

**1. 身份与本轮实读范围（primary-paper）。** Liu 等，*FAIR: Frequency-aware Image Restoration for Industrial Visual Anomaly Detection*，arXiv:2309.07068v1（2023），正文 pp.1–11；实读 §§1、3.1–5.6、图1、3–10和表5–12，p.12 为参考文献，v1 内无附录。后续正式身份为 *Simple and effective Frequency-aware Image Restoration for industrial visual anomaly detection*，*Advanced Engineering Informatics*，第 64 卷（2025 年 3 月），文章号 103064，DOI 10.1016/j.aei.2024.103064。出版页开放引言明确增加统一框架下的伪异常合成分析，正式排印全文未取得，以下数字只对应 v1。 [arXiv v1](https://arxiv.org/pdf/2309.07068v1) · [正式出版页](https://www.sciencedirect.com/science/article/abs/pii/S1474034624007158)

**2. 核心方法（primary-paper）。** 正常训练图叠 Perlin/外部 DTD 纹理与来自目标正常图、遮盖超过半图的大 CutPaste，训练时使用合成扰动，推理不叠扰动。输入 256² 整图做2D DFT，乘径向 Butterworth 传递函数 1/[1+(D₀/D)^(2n)]，默认 n=2、截止半径 D₀=30，再 iDFT 给带跳连的 U-Net 复原原图。原图与复原图的多尺度梯度相似性残差加 Lab 色差，经过21边长的均值滤波得异常图，取最大值得图分。U-Net 从头训，MVTec 800、VisA 400 epochs，B8、Adam 起始 10⁻⁴、五轮均值。网络基宽 c 默认128，小型规格 c=64/32。 [正文 pp.3–6](https://arxiv.org/pdf/2309.07068v1#page=4)

**3. 核心消融（primary-paper）。** §5.3 表7–8 完整值如下，单位均为百分数，正常重建 MSE 列单位 10⁻⁴。硬截断 IHPF 的空间脉冲振荡最强、Gaussian 没有振铃，二阶 Butterworth 介于两者，见图5–6。表6 同口径 DeAE 与 DeAE 无跳连均为95.5/96.4/89.8，灰色复原 ColorRe 为96.4/96.8/91.3，FAIR为98.6/98.2/94.0。MVTec 图7 的普通 DeAE 在 metal nut 和 cable 正／异常频谱相似度曲线接近。图8 比较模糊电池印字的中间重建，不是按低频缺陷分层的误检率。 [图5–6](https://arxiv.org/pdf/2309.07068v1#page=5) · [图7–8及表6–8](https://arxiv.org/pdf/2309.07068v1#page=8)

   | 表与变体 | I-AUROC | P-AUROC | AUPRO | 正常 MSE |
   | --- | ---: | ---: | ---: | ---: |
   | 表7 理想硬截止 | 96.0 | 97.2 | 91.3 | 1.50 |
   | 表7 Gaussian | 98.2 | 97.7 | 93.3 | 0.90 |
   | 表7 三阶 Butterworth | 98.3 | 98.2 | 93.9 | 1.15 |
   | 表7 二阶 Butterworth | 98.6 | 98.2 | 94.0 | 1.06 |
   | 表8 D₀=10 | 97.6 | 98.0 | 93.1 | 0.99 |
   | 表8 D₀=30 | 98.6 | 98.2 | 94.0 | 1.06 |
   | 表8 D₀=60 | 98.1 | 98.3 | 94.0 | 1.15 |
   | 表8 D₀=90 | 98.1 | 98.1 | 93.6 | 1.21 |


**4. 附录对应分析与开销（primary-paper）。** v1 的关键补充都在正文 pp.8–11。表9 Sobel 双方向3×3 两库平均97.6/97.9/91.9，表10 的仅 x 3×3、双向5×5、双向3×3 在 MVTec 为98.2/97.9/93.8、98.0/97.3/93.0、98.5/97.2/92.8。梯度改变相位并有方向盲区。表11 MSGMS/仅色差/学习判别器/联合为98.4/98.0/93.6、87.2/92.5/79.3、98.2/97.2/89.6、98.6/98.2/94.0。表12 去外部 DTD、从正常图取源两库平均97.9/98.5/92.4；表5 原默认宽两库平均97.7/98.5/92.7（57 FPS、65.8 MB），c=64 是97.3/98.5/92.7（100 FPS、16.5 MB），c=32 是96.4/98.4/91.9（132 FPS、4.1 MB）。作者读取的实现机器为3090 Ti和 i7-12700，原稿未拆滤波/网络/评分的独立毫秒或给按低频缺陷单列失败率。 [表5](https://arxiv.org/pdf/2309.07068v1#page=7) · [表9–12](https://arxiv.org/pdf/2309.07068v1#page=10)

**5. 真实方法价值（workspace-inference）。** 在同重建任务中，高通前置抑制部分低频异常原样穿过，同时保有正常细节供重建。滤波器形状、重建目标与判分器都有贡献，最脆弱的是把频带、振铃强度或平均性能直接对应到某类低频污染召回。

**6. 本方向的对照位（workspace-inference）。** 切口4将软 Butterworth、Gaussian 残差、Sobel 双向与正常模板残差纳入同 ROI 比较，分开测反光、低频染色和顺纹划痕。切口3用训练正常图自产纹理设置免外库监督臂。切口1–2不能直接用其 FPS 替代 Qwen 槽压缩时间。

<a id="p22"></a>

### 22 · Dual-path Frequency Discriminators

**1. 身份与本轮实读范围（primary-paper）。** Bai 等，*Dual-path Frequency Discriminators for Few-shot Anomaly Detection*，arXiv:2403.04151v1（2024-03-07），核读 PDF pp.5–14（§§3–5、图3/5–7、表1–6），随稿 Supplementary pp.18–23（§A–D、表7–10、图8–9）。对照六作者 arXiv v4 pp.9–13 的计时、消融和限制。对应 *Knowledge-Based Systems* 302 (2024), 112397；仅正式出版页的身份和框架已核，版本数字标在各自作者稿。 [v1 正文](https://arxiv.org/pdf/2403.04151v1#page=5) · [v1 附录](https://arxiv.org/pdf/2403.04151v1#page=18) · [正式出版页](https://www.sciencedirect.com/science/article/pii/S0950705124010311)

**2. 核心方法（primary-paper）。** 从每类 1/2/4 张正常源训练图起步，随机旋转，按 Perlin 阈值生成形状，掺外部 DTD 纹理得到有精确像素标签的伪图，也给特征加 Gaussian 噪声造第二类伪异常。MFIC 低频臂以 Gaussian 平滑和下／上采样得到低频图，同尺度输入减去它成高频残差；对空间生成的这两份图再抽特征。冻结 ImageNet WideResNet-50，读 level 2+3 并适配一层线性投影。2 层 MLP 判 feature noise，1 层 MLP+1 层 ViT（16头）判 Perlin 图异常。v1 256²、80 epochs、batch 8、Adam，适配器／两判别器 lr=5e−4/2e−4/1e−4，MVTec 与 VisA 使用不同损失权重。附 §A 的旋转为±90°、加图像伪异常概率70%，每源图80个增强样本；真实异常来自测试用，没加入 few-shot 训练组。 [v1 §3–4.1](https://arxiv.org/pdf/2403.04151v1#page=6) · [v1 附 §A](https://arxiv.org/pdf/2403.04151v1#page=18)

**3. 核心消融（primary-paper）。** v1 p.12 表4、5 为 MVTec 2-shot，顺序 I-AUROC/P-AUROC/PRO（%）。完整频带 95.7/97.2/88.9；原图无 MFIC 93.3/96.2/70.3；仅高 92.5/94.2/80.4；仅低 91.7/94.1/73.6。仅高比仅低多 6.8 PRO，但原图比仅高多 2.0 P-AUROC、少 10.1 PRO。伪异常双路 95.7/97.2/88.9；关两路 59.7/36.3/8.9；仅图像级 91.3/87.4/39.1；仅特征级 83.7/91.4/70.7。表3 的模块轨迹（同指标）为 Gaussian 77.5/74.4/47.9，加 Perlin 为79.6/85.3/61.3，加增强为91.6/95.1/84.6；由该点单加 MFIC 是93.7/96.3/88.9，单加相似损失是93.1/96.5/88.0。完整模型减 Perlin 判别器为92.9/96.4/86.2，减 Gaussian 为94.0/93.4/83.7，两臂全开95.7/97.2/88.9。表3 的下降与表4 属不同配置，分别归因。 [v1 表3–5](https://arxiv.org/pdf/2403.04151v1#page=12)

**4. 关键附录与开销（primary-paper）。** v1 p.13 表6 替换截断 L1 为 CE/Focal/MSE 的结果为94.0/96.8/84.0、94.8/96.3/82.0、93.6/96.2/88.6。p.14 图7 的增强曲线在80附近较好，再加样会下降。附 §B 表8，Perlin 简单两层 MLP 94.5/96.0/88.8，对单 MLP 加单 ViT 为95.7/97.2/88.9。附 §B–D 报告 screw、toothbrush、capsules、macaroni2 较弱，伪异常纹理容易近似划痕，难覆盖多对象、错放或缺件，逐类热图印证部分漏检。v1 正文及附录没有等训练量真异常 few-shot 对照或推理拆账，v4 p.9 表2 的训练时间/训练 FLOPs/推理时间，DFD 为10.1 s/59.3 G/0.09 s，RegAD 为43.5 s/73.3 G/0.34 s。表中训练时间单位为秒，报告未给适用于 Qwen 的端到端阶段拆账；这些数字限 v4。 [v1 表6和图7](https://arxiv.org/pdf/2403.04151v1#page=13) · [v1 附 §B–D](https://arxiv.org/pdf/2403.04151v1#page=19) · [v4 p.9](https://arxiv.org/pdf/2403.04151v4#page=9)

**5. 真实方法价值（workspace-inference）。** 能同时支持互补频带和互补伪异常，且在各自表中具有实测增益。增强在组件轨迹中给出的缩差远大于单加频带，多对象、逻辑缺件和真实异常监督差距是更脆弱的外推范围。

**6. 本方向的对照位（workspace-inference）。** 切口3以 Perlin＋纹理、特征扰动、两者联合和等标签强度的真 mask 四臂检验单独训练的 scorer。切口4先用等预算的 Gaussian 低/高与双带作对照，避免给变换基归功。切口1–2另测全局低频槽是否保住装配关系和表盘量程。

<a id="p23"></a>

### 23 · WE-PaDiM

**1. 身份与本轮实读范围（primary-paper）。** Gardner 等，*Wavelet-Enhanced PaDiM for Industrial Anomaly Detection*，arXiv:2508.16034v1（2025-08-22）。读正文 pp.4–13（§§3–6、算法1、图3–4、表1–3），内附 A–B pp.13–14 表4–5。另读新增 Dhiren 的 IEEE Access 正式排印版（2026，14:37702–37718，DOI 10.1109/ACCESS.2026.3669882）的公开全文转录，对读印刷 pp.37710–37715 的 §§IV–V、附 A–D 及两版选择条件。正式版固定像素最优的文字结论与 v1 搜索均值有关键差别。 [v1 pp.4–14](https://arxiv.org/pdf/2508.16034v1#page=4) · [IEEE 正式版](https://ieeexplore.ieee.org/document/11418894) · [排印文本](https://www.researchgate.net/publication/401534779_Wavelet-Enhanced_PaDiM_for_Industrial_Anomaly_Detection)

**2. 核心方法（primary-paper）。** 接 ImageNet 预训练 R18/EfficientNet-B0–B6 的中间图，独立对各层各通道做2D DWT，取 LL、LH、HL、HH 的非空子集，插值对齐空间网格后沿通道拼接。每个空间位置只用该类全部正常训练图估多元高斯均值和带 εI 的协方差，测试用 Mahalanobis 距离、上采样、Gaussian σ 平滑，图分取最大。v1 通常从 256² resize 中裁 224²，在单 A100 40GB 开展评估，无反传训练 epoch。多子带改变特征维数与协方差估计代价，DWT 后对齐空间保留定位坐标。 [v1 §3、算法1、§4.2](https://arxiv.org/pdf/2508.16034v1#page=7)

**3. 核心消融（primary-paper）。** v1 p.9 表1–2 的 B6 Haar/L1、σ=2、ε=.10 匹配对，LL 的 I/P-AUC=98.84/86.09%，HL+LH+LL=98.59/86.69%；表2 首列是 P-AUC，首轮索引将后者写成 86.69/98.59。下列是 v1 p.12 表3 的全部 15 种子带组合跨配置统计，按 I/P 顺序，均值±原表标准差，0–1 标度。同表最高图级 LL 与最高像素级 HL+LH+LL 不同，且后者仍保留 LL。v1 pp.9–10 的组件汇总中 LL 同时提高 I/P-AUC（+0.0144/+0.0228），加入 HL/LH 分别对应像素 +0.0092/+0.0133，HH 对图级 −0.0050。这些是配置层分析。 [v1 表1–2](https://arxiv.org/pdf/2508.16034v1#page=9) · [v1 表3](https://arxiv.org/pdf/2508.16034v1#page=12)

   | 子带 | I-AUC 均值±SD | P-AUC 均值±SD |
   | --- | --- | --- |
   | LL | .9821±.0236 | .8352±.0889 |
   | HL+LL | .9797±.0274 | .8471±.0846 |
   | LH+LL | .9793±.0272 | .8466±.0834 |
   | HH+LL | .9791±.0275 | .8443±.0876 |
   | HL+LH+LL | .9781±.0318 | .8567±.0795 |
   | HH+HL+LL | .9772±.0301 | .8529±.0853 |
   | HH+LH+LL | .9762±.0355 | .8532±.0813 |
   | HL | .9684±.0425 | .8081±.0922 |
   | HL+LH | .9681±.0462 | .8445±.0774 |
   | LH | .9670±.0388 | .8179±.0807 |
   | HH+HL+LH | .9665±.0459 | .8506±.0764 |
   | HH+HL | .9627±.0490 | .8262±.0860 |
   | HH+HL+LH+LL | .9624±.1266 | .8457±.1330 |
   | HH+LH | .9620±.0476 | .8322±.0791 |
   | HH | .9562±.0532 | .8075±.0879 |


**4. 关键附录与版本边界（primary-paper）。** v1 附 A/B 分别按该类图级／像素级指标取最优，其宏平均 99.32% 与 92.10% 是各自配置上限。v1 指出详细时间仍待测，也没有等维空间投影的质量、训练、耗时三方匹配。正式版增 VisA，对固定配置、按类最优、匹配 anomalib 复跑和历史原 PaDiM PCA/随机结果分表。正式 pp.37711–37712 表5及 pp.37714–37715、附表10/12 明示**固定像素级两库均以 R18/Haar/L1/LL 为主**，MVTec 逐类像素最优也都选此骨干/基/级/子带，VisA 只有少数细节带例外。正式文仍见跨配置加带可提高像素指标，同时指定固定 R18 的 LL 比较更强。其逐类像素上限为 MVTec 96.65%、VisA 96.43%。表6 的原 PaDiM 随机/PCA 只比图级，预处理与聚合区别于正式表2；表7 补 DGX Spark B1 测速，WE-PaDiM 比较维数约424–448 对随机100/550，需按对应容量解读。 [v1 讨论及附 A–B](https://arxiv.org/pdf/2508.16034v1#page=13) · [正式版 pp.37711–37715 与附表10/12](https://www.researchgate.net/publication/401534779_Wavelet-Enhanced_PaDiM_for_Industrial_Anomaly_Detection)

**5. 真实方法价值（workspace-inference）。** 方向性子带在部分骨干和搜索域内能补定位，但固定协议的低频基线很强，正式版对此给出直接反例。较稳妥的贡献是有可控频带且确定性的选择方式，最脆弱的是凭 v1 的跨配置平均为任何材质设定高频优先。

**6. 本方向的对照位（workspace-inference）。** 切口1、4 固定宿主、ROI、空间地址及输出宽度，先对比 LL、LL+定向细节、等维空间卷积或投影，类别外及仪表型号外各自留出验证。切口3若用异常定位效用选择子带，只在开发集确定。切口2原论文的统计图层不能替代实际 Qwen 早层减行试验。

<a id="p24a"></a>

### 24a · FreqPrompt-AD

**1. 身份与本轮实读范围（primary-paper）。** Qiao 与 Liu，*FreqPrompt-AD: Frequency-guided local semantic prompting for zero-shot industrial anomaly detection and segmentation*，*Journal of King Saud University Computer and Information Sciences* 38:696，2026-08-19 正式发表。核读出版社 HTML §§3.2–3.7、4.1–4.11（文内式5–17，主站行156–412），以及正式独立表页2–5、7、9–10。目录、全文末和数据声明中未列独立补件或附录，关键复杂性、稳健与失败分析都在正文。 [正文 §3](https://link.springer.com/article/10.1007/s44443-026-01084-9#Sec6) · [消融表2](https://link.springer.com/article/10.1007/s44443-026-01084-9/tables/2)

**2. 核心方法（primary-paper）。** 冻结 CLIP ViT-L/14@336，FPI 将像素残差 |I−Gσ∗I| 映射到 patch 支撑 Ωᵢ 并照 5/95 分位裁剪归一化。设文本异常概率 a⁰，式8 给 aᶠ=a⁰(1+0.3 wᶠ a⁰)。LSC 部分减掉 patch token 沿全局类别方向的投影，再取低风险的30% patch 建正常原型。TAD 混合文本图与原型偏差并以 top 2% 聚合图级指标，输出整密图。主版本新增训练参数为0；FT 变体在 6/12/18/24 层后插 r=16 的瓶颈（0.68M），基座及文本锚冻结，只用各目标库正常训练图，10%内留验证、初始 lr=1e−4、AdamW、B8、最多20轮，使用耐心5的早停。 [式8–17](https://link.springer.com/article/10.1007/s44443-026-01084-9#Sec10) · [§4.2](https://link.springer.com/article/10.1007/s44443-026-01084-9#Sec16) · [效率表10](https://link.springer.com/article/10.1007/s44443-026-01084-9/tables/10)

**3. 核心消融（primary-paper）。** 下表为表3 的完整四库平均。表2 同一完整模型 I-AUC/I-AP/P-AUC/P-AP/AUPRO/Dice=94.9/98.4/97.3/74.2/92.4/77.8。减 FPI 的 P-AP/PRO 为62.7/84.1，减 LSC 为60.5/83.6，减 TAD 为63.6/84.9，不平滑为58.7/80.6，单用 TAD/FPI/LSC 为42.6/71.5、51.2/77.3、55.6/78.0，FT 为93.1/97.8。表4 σ=1/2/3/5/7 的 P-AUC/PRO 为96.5/90.9、97.0/91.8、97.3/92.4、96.8/91.5、96.1/90.4。表5 结构低频／中带／FFT 高通半径20%/30%/40%／Gaussian σ=3 的 P-AUC/PRO 为92.0/80.3、95.1/87.8、96.8/91.5、97.1/92.1、96.6/91.2、97.3/92.4。表2/3/5 的 FFT30 为同一配置。 [表2](https://link.springer.com/article/10.1007/s44443-026-01084-9/tables/2) · [表3](https://link.springer.com/article/10.1007/s44443-026-01084-9/tables/3) · [表4](https://link.springer.com/article/10.1007/s44443-026-01084-9/tables/4) · [表5](https://link.springer.com/article/10.1007/s44443-026-01084-9/tables/5)

   | 频率先验 | I-AUC | P-AUC | AUPRO |
   | --- | ---: | ---: | ---: |
   | 无 | 91.9 | 94.0 | 84.1 |
   | Sobel 3×3 | 92.6 | 95.0 | 86.7 |
   | Laplacian 3×3 | 92.8 | 95.3 | 87.1 |
   | 语义门控 FFT 高通 30% | 94.7 | 97.1 | 92.1 |
   | Haar 高频 LH+HL+HH | 93.6 | 96.1 | 89.5 |
   | Gaussian 残差、无语义门 | 94.2 | 96.6 | 90.1 |
   | Gaussian 残差、有语义门 | 94.9 | 97.3 | 92.4 |


**4. 关键对应分析与开销（primary-paper）。** 正文 §4.6 表7 按正常边缘/PCB/金属反光拆 FPR：裸 Gaussian 为12.6/16.8/14.3，高于原 patch 文本9.8/13.5/11.2，语义门控 FPI 变为6.1/8.4/7.2，加 LSC 为4.9/6.5/5.6，加 TAD 后3.8/5.2/4.7。§4.11 图10 列亮金属边与密集 PCB 正常高频误报、低频色偏异常缺响应。§4.7 表10 单 RTX3070、336² 整流程每图58 ms，FT 61 ms，未给 Gaussian、FFT 或 Haar 各自算子耗时、输出行缩减和同组模型配对信赖区间。主版本无梯度拟合，默认参数来自四库全局敏感性结果；训练无掩码与阈值完全外部锁定是不同口径。 [表7](https://link.springer.com/article/10.1007/s44443-026-01084-9/tables/7) · [表10](https://link.springer.com/article/10.1007/s44443-026-01084-9/tables/10) · [§4.11、图10](https://link.springer.com/article/10.1007/s44443-026-01084-9#Fig10)

**5. 真实方法价值（workspace-inference）。** 门控 Gaussian 的定位比分已测 Haar 更高，与同门控 FFT 只差0.2 P-AUC、0.3 AUPRO。主要贡献在语义抑制正常高频和原型校准；最脆弱的是同一图内可稳定找到正常 patch，强反光或广域低频异常皆会破坏该假设。

**6. 本方向的对照位（workspace-inference）。** 切口4必须设置同门控 Gaussian、空间 Laplacian、频率幅值和低频/原始特征兜底。切口3把正常边缘/反光引入困难负样本，报告固定正常误报下定位召回。切口1以同址同宽消融检验其温和的频率增益能否迁到压缩，切口2单独计先验运行开销。

<a id="p24b"></a>

### 24b · HiFRA-AD

**1. 身份与本轮实读范围（primary-paper）。** *HiFRA-AD: High-Frequency Residual-Aware Sparse Refinement for Unsupervised Industrial Anomaly Detection*，Chen，*Symmetry* 2026, 18(11), 1922（2026-11-17）。核读出版社 HTML §§3.1–3.6、4.1–4.7、结论与数据声明（行263–670），图2–3、表5–18（表项行837–1019）。版本声明与正文末无独立附录或补件，作者按请求提供代码与实验输出。 [正式版方法及结果](https://www.mdpi.com/2073-8994/18/11/1922)

**2. 核心方法（primary-paper）。** 用冻结 DINOv2 ViT-S/14（含 registers），448² resize 后中裁392²为28×28格，取八个中间层融合。保留 prefix 不变，瓶颈前用 F⁺=F+.2(F−AvgPool3×3(F)) 在原 token 格增强，运行原瓶颈／八层解码器。全局异常图按峰值和矩形抑制选四个边长各为全局裁幅 25% 的 ROI，回原图重读，每个 crop 单独 resize 至392²，用同权重生成热图。回写时以局部/全局中位数与90分位尺度对齐、软门控、累加非负残差，出框保留全局图。训练每库联合所有类别的正常图，优化 bottleneck/decoder 40,000 步、B16（显存允许时），没有额外可训练参数，也不需训练 ROI 路；标注只用于评估及选择后述超参。 [§§3.2–3.6、式7/18–25](https://www.mdpi.com/2073-8994/18/11/1922#sec3dot2-symmetry-18-01922) · [§4.1](https://www.mdpi.com/2073-8994/18/11/1922#sec4dot1-symmetry-18-01922)

**3. 核心消融（primary-paper）。** 表10 使用同 ViT-S、同训练与后处理，顺序 I-AUROC/P-AUROC/P-AP/AUPRO（%）：Base 99.55/98.31/67.5/94.40；HF 99.58/98.43/68.8/94.72；ROI 99.57/98.45/69.2/94.81；ROI+Cal 99.59/98.52/70.0/95.05；HF+ROI 99.61/98.58/70.7/95.20；HF+ROI+Cal 99.80/98.70/71.6/95.50。表14 以五个配对训练种子核对像素 AP 差值：HF−Base +1.30 [1.18, 1.42]，ROI−Base +1.70 [1.24, 2.16]，完整系统−Base +4.10 [3.95, 4.25]，方括号为 95% 配对区间，八项检验作 Holm 校正。表11 同 ROI 校准贡献 +0.8 P-AP（无 HF）或 +0.9（有 HF）。表15 α=0/.1/.2/.3/.5 的 P-AP/AUPRO=70.0/95.05、70.8/95.24、71.6/95.50、71.0/95.31、69.9/95.02。表16 固定边长比 .25，K=0/1/2/4/6 的 P-AUROC/P-AP/AUPRO/相对时间为98.43/68.8/94.72/1.00×、98.51/69.7/94.96/1.35×、98.59/70.6/95.19/1.63×、98.70/71.6/95.50/2.08×、98.69/71.5/95.44/2.71×。K=0 行仍有 HF，表7 的 10.0 ms 基线是无 HF 的 Dinomaly2-S。 [§4.5、表10–16](https://www.mdpi.com/2073-8994/18/11/1922#sec4dot5-symmetry-18-01922)

**4. 关键对应分析与开销（primary-paper）。** 表7 同单 RTX4090、B1，S 10.0→20.8 ms 与26.2→131.0 GMAC，B 19.5→44.8 ms 与103.5→517.5 GMAC。全局加四次局部前向，可批处理四 ROI，故运算 5× 而时延 S 2.08×。推理峰值显存 S 2.1→5.5 GB、B 4.6→11.9 GB；表9 17/50 次密集全扫只有理论 MAC，未测等墙钟时延或准确率。表17 的四 ROI 真值覆盖／覆盖至少一半的召回率，按面积小/中/大为45.8/52.3、63.1/69.7、78.5/87.4，按初始分弱/中/强为42.1/52.0、65.0/74.0、90.2/92.5，小且弱为28.5/33.3。出全局裁剪的实例在面积分层计零覆盖，响应排行分层只包括可见实例。§4.5 明记用带标注 MVTec AD 评估图开发 α 与 K，再把同设置转到 VisA/MVTec AD 2；AD2 的主表是 TESTpriv 同光照2045张、AU-PRO@.30，TESTpriv,mix 成绩未报。 [§§4.4–4.6、表7–9、17](https://www.mdpi.com/2073-8994/18/11/1922#sec4dot6-symmetry-18-01922)

**5. 真实方法价值（workspace-inference）。** 同训练的 token 空间均值残差独立贡献 +1.3 P-AP，局部额外取源和校准给另一部分增益。最脆弱的是粗图已经看见小缺陷；对弱与小的交集，额外高清算力大多无法覆盖失败部位。

**6. 本方向的对照位（workspace-inference）。** 切口2以同四框的等墙钟缩图、全图粗看、一次额外高清，以及同计算随机/均匀框作支点，逐步验覆盖和读数。切口3报告小且弱连通实例的覆盖，开发集另留组。切口4固定选区和调用次数，仅替换空间残差、DCT、小波和模板；切口1计进入 Qwen 的实际行数，保留金属反光及低频前景。

<a id="p25a"></a>

### 25a · DRÆM

**1. 身份与本轮实读范围（primary-paper）。** Zavrtanik、Kristan、Skočaj，*DRÆM – A Discriminatively Trained Reconstruction Embedding for Surface Anomaly Detection*，ICCV 2021 正式版，印刷 pp.8330–8339。核读正文 PDF pp.3–8（§§3.1–4.3、式1–4、图3–10、表1–4），独立补件 §§1–3 与表1、图1–7（pp.1–8），包括专门展示整图异常与 DAGM 的页。 [正文 p.3](https://openaccess.thecvf.com/content/ICCV2021/papers/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.pdf#page=3) · [独立补件 p.1](https://openaccess.thecvf.com/content/ICCV2021/supplemental/Zavrtanik_DRAEM_-_A_ICCV_2021_supplemental.pdf#page=1)

**2. 核心方法（primary-paper）。** Perlin 噪声随机阈值取伪异常掩码 M，外源 DTD 纹理通过三种随机增强后与正常图混合。式4 是 M 外保持 I，M 内以 (1−β)I+βA 混合，β 论文给均匀采样区间 [0.1,1]。编码器—解码器复原干净图，使用像素 L2 和 patch SSIM。把原输入与复原图按通道拼接送 U-Net 判别支路，输出输入原尺寸的像素分数，合用合成掩码的 Focal 损失端到端拟合。图分取均值滤波后的最大值。MVTec 正常图配 DTD，旋转±45°，700轮，起始 lr=1e−4，400、600轮后降十倍。正文未列两支子网参数拆分。 [§3 式1–4、图3–5](https://openaccess.thecvf.com/content/ICCV2021/papers/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.pdf#page=4) · [§4.1](https://openaccess.thecvf.com/content/ICCV2021/papers/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.pdf#page=5)

**3. 核心消融（primary-paper）。** 正文 p.7 表3 全表如下，单位为百分数。单换 Perlin 为多个矩形，I/P-AUROC/P-AP 从98.0/97.3/68.4到96.9/96.8/65.1。关随机透明度和图像增强时 P-AP 64.3，只开图像增强是64.5，只开随机透明度恢复到68.4。换 ImageNet 纹理仅 −0.5 P-AP。只训判别器 P-AP 62.5，重建加手工 MSGMS 50.9，说明合成掩码本身不能覆盖全部方法增益。 [正文表3](https://openaccess.thecvf.com/content/ICCV2021/papers/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.pdf#page=7)

   | 变体 | I-AUROC | P-AUROC | P-AP |
   | --- | ---: | ---: | ---: |
   | 仅判别 | 93.9 | 92.7 | 62.5 |
   | 仅重建 AE | 83.9 | 89.7 | 47.5 |
   | 重建 AE + MSGMS | 90.7 | 93.4 | 50.9 |
   | Božič 等架构、相同伪数据 | 92.8 | 93.9 | 60.7 |
   | 来源换 ImageNet | 97.9 | 97.0 | 67.9 |
   | 随机颜色 | 96.2 | 92.6 | 56.5 |
   | 矩形（替换 Perlin） | 96.9 | 96.8 | 65.1 |
   | 无图像增强、无随机透明度 | 97.4 | 94.5 | 64.3 |
   | 仅图像增强 | 97.4 | 95.0 | 64.5 |
   | 仅随机透明度 | 97.9 | 97.1 | 68.4 |
   | 完整 Perlin+DTD | 98.0 | 97.3 | 68.4 |


**4. 关键附录与开销（primary-paper）。** 独立补充 p.1 表1 把相同伪异常用于 Rački 模型与 Božič 模型，I/P-AUROC 为90.7/84.3、92.8/93.9，DRÆM 为98.0/97.3。附 pp.2–5 展示类别热图，p.6 图5 展示整黑、均匀噪声、叠噪正常药片、域外对象，pp.7–8 给 DAGM 比较。正文 p.5 图6 里截断晶体管引脚仅发现断口，掩码覆盖的缺失区域被背景填充。另一图例整粒药片标成异常，而输出专注黄点，显示标注粒度的不一致。正文 DAGM 有使用真缺陷标签的外部监督基线，MVTec 无同骨干和同数据量的少量真缺陷臂。所查正文和补件未报重建/判别独立计时、等预算的频域对照或当前 Qwen 口径的净收益。 [正文图6及表4](https://openaccess.thecvf.com/content/ICCV2021/papers/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.pdf#page=5) · [补件图5](https://openaccess.thecvf.com/content/ICCV2021/supplemental/Zavrtanik_DRAEM_-_A_ICCV_2021_supplemental.pdf#page=6)

**5. 真实方法价值（workspace-inference）。** 来自常见正常图和简单可控伪损伤的定位监督成立，Perlin 形状是增益的一部分，透明度与重建对照同样重要。最脆弱的是将伪异常外推到缺件、错位或小数点丢失。

**6. 本方向的对照位（workspace-inference）。** 切口3锁定源图和训练步数，分别训练矩形、Perlin、透明度扫参及同量真标签 scorer，分开划痕、缺件、仪表结构；切口4保留空间重建残差，切口1–2报告 scorer 算力与真正的减槽边界。

<a id="p25b"></a>

### 25b · WinCLIP

**1. 身份与本轮实读范围（primary-paper）。** Jeong 等，*WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*，CVPR 2023 正式版，印刷 pp.19606–19616。本轮核读 PDF pp.4–8 的 §§4.1–5.4、式2–5、图3–5、表1、3–8；独立补件 A–D pp.1–11（设置、骨干/同骨干消融、失败案例与各类结果表10–21）。 [正文 p.4](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf#page=4) · [独立补件](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_CVPR_2023_supplemental.pdf#page=1)

**2. 核心方法（primary-paper）。** 冻结 OpenCLIP ViT-B/16+。输入短边240，主方格 15×15=225 patch；用模板×状态词产生正常与异常文本原型。小／中窗口为重叠的2×2／3×3 patch，整图为第三尺度。每个 window 在视觉编码前丢掉窗外 token，让窗的 CLS 与文本原型直接匹配，像素位置收集重叠窗口的调和平均，再混各尺度。+版保存正常参考的两档窗口及最后池化前 patch 三种 memory，以位置无关最近余弦相似度形成视觉异常图并与文本分互补。0-shot 无目标训练、无学习参数增量。1/2/4-shot 用同目标域正常训练图构造 memory，五随机抽样种子。 [正文 §§4–5、式2–5](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf#page=5) · [附 §A](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_CVPR_2023_supplemental.pdf#page=1)

**3. 核心消融（primary-paper）。** 表8 在 MVTec 零样本 AS（G4dn，每图）如下。从完整组去中窗减 198.7 ms，pAUROC/PRO 降1.1/3.0 pp；去小窗减124.0 ms，降0.4/1.0 pp；整图尺度额外约10.8 ms 带来3.1/1.6 pp。表6 few-shot 的 patch-only、加中窗、再加小窗于1/2/4/8张时 pAUROC 为94.5/94.8/95.4/95.8、95.1/95.7/96.3/96.6、95.2/96.0/96.2/96.5，故4、8张加入小窗各回落0.1。表3 图级两类基础74.0 AUROC、加状态组合89.8、加模板90.8、加多裁幅91.8，图级分依赖文本设计。 [正文表3](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf#page=7) · [正文表6–8](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf#page=8)

   | 表8 变体 | pAUROC | PRO | F1-max | ms/图 |
   | --- | ---: | ---: | ---: | ---: |
   | 全图 patch token 直接打分 | 22.4 | 2.3 | 8.0 | 95.5±18.8 |
   | 稠密图像裁片 | 77.9 | 57.5 | 25.5 | 1442.1±62.2 |
   | WinCLIP 三尺度 | 85.1 | 64.6 | 31.7 | 389.4±18.5 |
   | 去整图 | 82.0 | 63.0 | 29.5 | 378.6±20.2 |
   | 去中窗3×3 | 84.0 | 61.6 | 30.5 | 190.7±13.9 |
   | 去小窗2×2 | 84.7 | 63.6 | 30.6 | 265.4±15.9 |
   | 去调和平均 | 81.5 | 60.5 | 27.3 | 279.9±22.8 |


**4. 关键附录与开销（primary-paper）。** 补 §A 记录 VisA 非方图沿长边取方 tile、最少20%重叠，跨 tile 平均，故要与表8的 MVTec square 口径分开。补 §B 表9 的分辨率也随骨干变，ViT-B/16@224 的 I/P-AUROC=86.1/71.1，ViT-B/16+@240 为90.8/85.1，两因素同时变化。附 §C p.6 图11 的失败为错位轴、胶囊少字、PCB 缺电容、极小纹理缺陷，以及正常孔洞/允许的轻划痕误报。补 §A 将“像素 AUROC 大于95但 F1-max 小于60”直接列为实际难处。表8 数字是删臂的整图时间，调和平均差值不等于该算子的隔离运行时间。所查正文和补件未报告逐阶段计时、每类峰值显存及匹配相同算力质量的 Qwen 比较。 [附 pp.1–2](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_CVPR_2023_supplemental.pdf#page=2) · [图11](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_CVPR_2023_supplemental.pdf#page=6)

**5. 真实方法价值（workspace-inference）。** 在同个冻结宿主内，窗 CLS 多尺度比末层密集 patch 直打分更可用，图/中/小尺度承担不同费用。目标视觉参考对部分逻辑缺陷有帮助，而微小缺陷、可接受划纹、绝对计时和新骨干迁移仍需独立核验。

**6. 本方向的对照位（workspace-inference）。** 切口2/4用等 ROI、等尺度、等读取次数的空间多窗和单窗作对照；粗全图保量程和上下文，小窗留针尖、数字或细伤，并测漏区。切口3将少量正常模板和文本评分作为免真掩码的空间底线。切口1 报实际出口地址与物理前向行，避免把单窗的 mask 或多窗分数平均当成 Qwen 序列压缩。

<a id="comparison"></a>

## 横向消融真相总表：哪些机制真有效、哪些靠训练/选区撑着

每行关注同一篇或同一配置内的变化。分数单位、模型、计算位置和样本不同，跨行不作排名。

| 所问的因果问题 | 原件给出的对照 | 对工业方案可作的判断 |
| --- | --- | --- |
| 已截断的块，直接读 DCT 有多少增益？ | DCFormer 表 4f，约 1.3G 下缩图、截断再逆变换、频域直入分别 78.5、79.0、79.2。DocPedia 表 4 的 1920² 同槽比较则同时换了颜色路径和输入适配。 | 给定源图和系数集合，设立“逆变换回空间”这一臂，才能判断直接读频率坐标的增量。[DCFormer](#p2) · [DocPedia](#p1) |
| 通道、K/V 网格、LLM 入口行各省了什么？ | Xu 在相同 56² 块格选择频率通道。Wave-ViT 的四子带用于注意力键值，查询维持原格。Wavelet Tokenizer 还能在同样的 token 长度改变表示宽度。 | 分开记录源像素、通道宽、Q/K/V 长度和语言入口 K。把 80% 系数置零的计数与物理序列长度分开。[Xu](#p5) · [Wave-ViT](#p3) · [Wavelet Tokenizer](#p9a) |
| 带“频率”的策略实际执行了什么？ | Frequency-Aware Token Reduction 按注意力列均值留原行，低分区做空间均值。WAVECLIP 以分类置信度决定是否追加全图细节，两级全开为 198 行，三级、四级全开为 199、200 行，普通 CLIP 为 197 行。 | 补上原位留点加空间平均的对手。可早停的系统报告每档触发率、缓存和实际长度。[Frequency-Aware](#p8) · [WAVECLIP](#p9b) |
| 小波是否单独改善视频/OCR？ | WaveZip 同打分器 2×2 消融在 10% 保留率上有空间与时间两项贡献；20% 档 OCR 的下降来自完整流程相对稠密基线。 | 单张仪表没有跨帧配额。把单图频带门开关固定在同一批细节区域再看 OCR、读数和正常高光误报。[WaveZip](#p4) |
| 保真分给谁，以及 LLM 能否读懂改变后的槽？ | VisionWeave 逐输入打乱粗细位置，同时保住各图预算；硬路由下再蒸馏主要抬高 GUI 定位。Foveated 选择器赢过随机分区，却在宏均分上落后近等槽缩图。Bifocal 的区域背景摘要有独立用途，是否要排除细槽缺少完整匹配反事实。 | 位置打乱须保持逐图 K 与块预算；额外训练需给频域与空间对手同样机会，缩图保留为外部参照。[VisionWeave](#p10) · [Foveated](#p11) · [Bifocal](#p12) |
| 四叉树与边缘评分的哪一步起作用？ | SpecFlow 的图扩散、区域分区、汇总槽有不同预算位置。S²Prune 的不同空间配额对不同数据集带来的差值不同，首语言层仍见完整输入。QLIP 的像素端四分依赖 patch 接口。 | 对比随机、均匀与学习规则时，固定原始格、最终槽数、汇总槽和首个真正缩短的层；Qwen 上重写几何分组。[SpecFlow](#p14) · [S²Prune](#p15) · [QLIP](#p16) |
| 视觉早压能否赢过全图缩放？ | APT 7B 在 4.51 图/s 的缩图和 APT 的 TextVQA 准确率分别为 56.5、56.9。SmartRes 的近等槽定位优势伴随较长 GPU 延迟。UHD v3 同出口行数改变压缩插层，仍改变首词时间。Glance-ETD 在若干小图设定 TTFT 反而变长。 | 记录每图实际输入像素、触发的高清块、首次删行处和 B1 时延；按延迟重新选缩图工作点。[APT](#p17) · [SmartRes](#p18) · [UHD v3](#p19) · [Glance-ETD](#p13) |
| JPEG 输入是否让全流水线更快？ | JPEG-CNN 对预载输入计时。RGB No More 在常规解码器上有优势，换成 Pillow-SIMD 后，512² 文件档的 JPEG-Ti 评测管线为 752.3 图/s/GPU，对手为 1630.8。 | 以现场相机实际提供的 RGB 或 JPEG 开始计时，固定解码库、缩放幅度和增广；另报模型前向。[JPEG-CNN](#p6) · [RGB No More](#p7) |
| 高频是否直接改善缺陷定位？ | FE-CLIP 的两种窗口有不同尺寸，加模块还涉及辅助域真实测试掩码；FAIR 的软截止和空间梯度均可工作。WE-PaDiM 正式版的固定像素最优配置在两库都用 LL。FreqPrompt-AD 在相同语义门下，Gaussian 与 FFT 的四库像素 AUROC 只差 0.2 点。 | 用同一套选区、监督和读出对比低通、空间高通、频带、学习映射。按图级、像素级和正常误报选择工作点。[FE-CLIP](#p20) · [FAIR](#p21) · [WE-PaDiM](#p23) · [FreqPrompt-AD](#p24a) |
| 稀少真标签能否由合成监督替代？ | Dual-path 在伪异常上分拆增强与双支路；DRÆM 固定训练体系比较伪异常形状、纹理和混合强度。两者都不能量出本路真实缺陷标签的边际价值。 | 先固定异常面积、形状、对比度和纹理来源，再给同容量 scorer 一条少量真实标注臂；对新产线单独计分。[双频判别器](#p22) · [DRÆM](#p25a) |
| 高清局部重查买回了什么？ | HiFRA-AD-S 完整流程含高频残差、四块局部重查和校准，将像素 AP 从 67.5 提到 71.6；只加 ROI 重查提高 1.7 点；模型运算量为五倍，延迟 10.0→20.8 ms。小且弱缺陷的平均提议覆盖仅 28.5%。WinCLIP 的密集多尺度窗口提供另一种局部读出。 | 分开验首轮命中、命中后读出、未命中时的全局回退，以及重查开销。仪表针尖和刻度需计联合覆盖。[HiFRA-AD](#p24b) · [WinCLIP](#p25b) |

<a id="handback"></a>

## MLLM 已入库页面增量增强建议

以下各项对应现有唯一页，供单写者集中处理。原件版本尤其影响新增附录的页码。UHD v3 与 S082 初代是不同论文，v3 的表不归入初代来源页。

| 现有唯一页 | 可补入的具体证据与落点 |
| --- | --- |
| [S056 JPEG-CNN](../../../../../MLLM/wiki/papers/vision/representation/JPEG-CNN.md) | 在表 1 的预载吞吐旁补 §5.3 图 5 和图 S1。固定频率核、随机学块卷积、正交正则和重叠步长各改变了什么，见[卡 6](#p6)。 |
| [S057 Learning in the Frequency Domain](../../../../../MLLM/wiki/papers/vision/representation/Learning-in-the-Frequency-Domain.md) | 保留已核的 24D/24S 定义。把补充表 5 的 Faster R-CNN 小目标与主文检测器分列，同时注明 RGB、DCT 两种取源尺度，见[卡 5](#p5)。 |
| [S058 RGB No More](../../../../../MLLM/wiki/papers/vision/representation/RGB-No-More.md) | 给主文表 1 的管线吞吐补上 arXiv v2 附录 H 的 Pillow-SIMD 对照和文件边长；CVF 补件与作者版的 SwinV2 学习率按版本并列，见[卡 7](#p7)。 |
| [S059 DCFormer](../../../../../MLLM/wiki/papers/vision/representation/DCFormer.md) | 在已有表 4b/e/f 旁补 4a 的逐项累计增益与 4c 的块边长×输入边长。当前证据不能将 512² 行的改善全归给块径，见[卡 2](#p2)。 |
| [S060 DocPedia](../../../../../MLLM/wiki/papers/architecture/visual-interfaces/DocPedia.md) | 与表 4 的两组同槽比较并列给出表 5 的四臂预训练、文字、位置和理解任务开关，以便读者辨别训练暴露，见[卡 1](#p1)。 |
| [S067 Frequency-Aware Token Reduction](../../../../../MLLM/wiki/papers/vision/representation/Frequency-Aware-Token-Reduction.md) | 分开定位正文图 2a 的首层谱反转与附录 K 的定性误分。将后续层实际增加的 DC 行与“30%”名义裁减并列在消融旁，见[卡 8](#p8)。 |
| [S078 Wave-ViT](../../../../../MLLM/wiki/papers/vision/representation/Wave-ViT.md) | 现页已有图 3 四臂；建议补下游检测和分割表的训练设置及比较边界，区分骨干系统对照与只开关 DWT 的受控实验，见[卡 3](#p3)。 |
