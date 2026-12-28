# 视觉token 的坐标能否改变定位回答

[分块对照 Z2](../experiments/E001-routing-adaptation/records/TILE-AUDIT.md) · [坐标读出](../experiments/E001-routing-adaptation/records/COORDINATE-PROBE.md) · [语言端位置对照](image-position.md) · [上下文与切块](context-geometry.md)

2026-12-28，Tier 1。核读指定原文段落（literature partial，primary-paper），页码按链接版本 PDF，印刷有页码时与 PDF 相同。代码仅静态核对所列实现（core-path-verified），未核权重或复现实验。范围限于 Z2/Z4 的归因，不判断首创性。

**local-measurement**　[Z2 留产品读出](../experiments/E001-routing-adaptation/records/COORDINATE-PROBE.md#位置读出结果)中，分块后整图训练的线性头更偏向块内坐标。

**workspace-inference**　要解释缺陷定位损失，最有信息的检验是让横、纵方向分别反转，看回答是否各自偏向对应的镜像象限。即使给分块特征补入全图坐标有效，也仍要区分外加提示与恢复原有信息。

## 三种干预分别说明什么

**可读出的位置可能包含与目标无关的结构。** [Yang 等，Denoising Vision Transformers](https://arxiv.org/pdf/2401.02957v2#page=4)（ECCV 2024，核 arXiv v2），p.4 图 3、pp.6–7 §4.1–4.2。DINOv2 在场景不同的帧上保留固定位置伪影。作者以随机视图分离随图像变换的语义与各视图共享的位置成分。无位置嵌入的模型另行训练，不能当作同权重消融。[Mannes 等，How Vision Transformers Represent Position: A Mechanistic Comparison of Absolute and Rotary Positional Encodings](https://arxiv.org/pdf/2610.13992v1#page=4)（2026 预印本 v1），p.4 §3.2、pp.6–7 §4.3 图 4。作者在图块嵌入后打乱内容、保留位置，分别做坐标岭回归和格位分类。在四个 RoPE ViT 中，仅移除纵轴旋转平面使纵轴分类降至机会水平，随机移除等量平面没有这种选择性。该检验针对编码器，未证明问答模型读取同一方向。

**相同幅度的方向对照已有先例。** [Wang 等，Knowing Isn’t Always Saying: When Do Spatial Encodings Reach Answers in Vision-Language Models?](https://arxiv.org/pdf/2608.22916v1#page=3)（核 v1，[作者注明 EMNLP 2026 主会录用](https://arxiv.org/abs/2608.22916v1)），p.3 §2.3。五折交叉拟合物体词隐状态的类别中心，把目标与来源的中心差加到物体词或前缀末位残差，分别报告相对等范数随机扰动的目标选项翻转与分数变化。这里匹配的是扰动范数。Z4 编辑进入语言模型前的视觉token，另保持每个向量的范数，两者的层位和监督信息不同。

**视觉编码器、输入顺序与语言端位置可以分开改。** [Cui 等，Where Do Vision-Language Models Get Left and Right? Position-Code Counterfactuals in Qwen2.5-VL, Qwen3-VL and InternVL3](https://arxiv.org/pdf/2611.14060v1#page=8)（2026 预印本 v1），pp.4–5 §3.2、pp.8–10 §4.2、表 3、§4.4。Qwen2.5-VL-7B 在 CV-Bench Relation 全部 383 道左右题上，仅镜像语言端宽度 ID、仅镜像顺序且 ID 随内容走、同时改二者，答案变化分别为 0.3%、2.9%、2.3%。但宽度占低频带，文中宽 36 个合并后视觉token 的例子最大相移只有 0.0062 弧度。同表 267 道上下题仅改高度 ID 的变化达 11.6%。左右弱效应不可推广到两轴。

同文另取原图与真实镜像图都答对的 327 题，仅镜像视觉编码器四个全局注意力层的横坐标，95.4% 翻答，仅改 28 个窗口层为 6.7%。筛选条件和分母与表 3 不同，二选一翻答也不能排除破坏。作者[分开改两端位置](https://github.com/chen4study-hub/where-vlms-get-left-right/blob/81e35590e43c40c0a76d408265070526dad58b40/vlmlr/hooks.py#L18-L48)，[独立置换合并特征和位置 ID](https://github.com/chen4study-hub/where-vlms-get-left-right/blob/81e35590e43c40c0a76d408265070526dad58b40/vlmlr/hooks.py#L251-L282)。

## 切块与补坐标的边界

Cui 等 p.8 §4.2 的 InternVL3-2B 验证题，单块、左右两块无缩略图、两块互换的左右准确率为 73.1%、66.7%、63.0%。[作者实现](https://github.com/chen4study-hub/where-vlms-get-left-right/blob/81e35590e43c40c0a76d408265070526dad58b40/experiments/extra/tiles.py#L74-L105)先按布局缩放再切，每块 448²、256 个视觉token。仅后两项保持像素量与语言端预算一致，不能从单块到双块的落差估计 Z2 固定像素分块的损失。

[Sun 等，Revealing Object Localization Mechanisms via Implicit Coordinates and Scale in LVLMs](https://arxiv.org/pdf/2612.10504v1#page=5)（2026 扩展预印本 v1，[作者注明早版发表于 ICLR 2026](https://arxiv.org/abs/2612.10504v1)），pp.5–6 §III-C 图 2。在 RefCOCO testA 给图像底部或右侧补边，给原图区域重配原绝对位置嵌入，Qwen3-VL-8B 预测尺度比回到约 1。这里测的是尺度，依赖绝对位置嵌入。另一条工程路径是 [Mllama 的布局位置表](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/mllama/modeling_mllama.py#L126-L159)，以可学习门混合块内共享位置和布局相关的分块位置。

**workspace-inference**　[Transformers v4.57.1 的 Qwen2.5-VL](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L203-L210) 在视觉端旋转 Q、K。[分组与窗口](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L416-L463)固定且各块独立时，给同块所有位置加原点 b，有 R(pᵢ+b)ᵀR(pⱼ+b)=R(pⱼ−pᵢ)。理想精度下平移抵消，适合作零效应校验。跨块可见、[语言端图文相对位置](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L653-L656)变化、直接改 z 都不满足这个条件。

## Z4 优先反证（workspace-inference，未运行）

1. 固定选点、顺序、参考、语言端位置与适配器。每个视觉token 核对编辑后范数、目标轴读数、正交轴漂移、无法达到目标的比例。用留产品头交叉复核。随机对照逐点匹配转角，并复用随机方向基以保留扰动的空间相关性。仅在构造编辑的同一头上达标，属于算子检查。
2. 可见件以真象限 y 为锚，横向反转考察水平镜像 H(y) 相对垂直镜像 V(y) 的分差变化，纵向对调两项，再各减匹配随机对照。按产品配对重抽，另报真实首选转移、无缺陷项、报警与类型损伤。两轴分列，若只见真值下降且无同轴偏移，方向性解释缺乏支持。
3. 分块时按 G=(B+L)/2 拆开区块符号 B 和块内坐标 L。固定 L 缩放，对照正确 B、单轴反号 B 和不加 B，匹配或分层核对编辑幅度。若错误块号同样有效，优先考虑尺度或一般扰动。只有正确块号有效也只说明下游能利用外加坐标，仍未分离跨块上下文损失。
