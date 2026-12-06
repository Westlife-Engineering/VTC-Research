# 频域–空间混合视觉 token 压缩｜段 E 候选裁决

2026-11-30 · Tier 1 文献与想法 · 阶段 5–7 · [课题日志](history/decisions.md) · [论文与阶段 4 缺口](literature/LITERATURE.md) · [设计轴](../../../knowledge/framework.md)

**阅读顺序：I1 主线，I3 备选模块。** I1 的立项理由收窄到一个交互效应：同一组细槽究竟在补哪一种粗格实际丢掉的证据。I3 追问换粗格后，剩下的局部槽是否还值得花在同一批位置。I2 的尺度与位置诊断并入 I1。I4 的同锚对照进入通用评测。两条存活项均为待证伪的研究假设；资源 `unchecked`，执行 `not-run`，最近结果 `n/a`。

## 阶段 7｜Stage A 门槛与 Stage B 排序

评分、预测、数学推导及候选裁决均为 `workspace-inference`。Stage A 的 Pass 表示研究问题达标。按科学价值 $V=0.35N+0.35S+0.15C+0.15R$ 排序，$T$ 单列。$N<3$ 或 $S<3$ 禁入候选 Tier 1。

| 顺位与处置 | 新颖性 / 可证伪性 → Stage A | N | S | C | R | V / 5 | T / 5 | 最快判别 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 · I1 主线，候选 Tier 1 | L3 / Pass → Pass，仅限粗格与补槽选择的交互 | 3 | 4 | 3 | 4 | **3.50** | **3** | 在同一冻结宿主、同一批有细字证据的图上，把 DCT 与池化的粗格和选址图交叉互换；逐图比较正确答案净变化及选槽落点。 |
| 2 · I3 备选，依赖可用的混合表示 | L3 / Pass → Pass，仅作 I1 附属模块；独立通用路由 L2 | 3 | 3 | 3 | 3 | **3.00** | **2** | 先比较同图所有问题共用一档的事后上界与开发集锁定的最佳静态档；上界尚无实用余量时，停止路由方向。 |
| I2 · 并入 I1 | L2 / Pass → Fail | 2 | — | — | — | — | — | 在 I1 内检查尺度及坐标。 |
| I4 · 淘汰 | L2 / Pass → Fail | 2 | — | — | — | — | — | 保留同锚、同 donor 与配对修复/回退。 |

I1 的 $S=4$ 来自对混合表示、OCR 与空间定位均有意义的算子归因；已公开的残差选点和池化组合将 $N$ 压在 3。单个交叉对照很清楚，但位置、纹理与局部特征内容仍须独立控制，故 $C=3$。一个可信的等效结果能删去昂贵算子，$R=4$；下游答案及位置必须经冻结模型核验，$T=3$。I3 的 $N,S,C,R$ 各为 3：候选频带会改变局部点的边际价值，适用范围限于能互换总槽的两支表示，残余能量可计算，但与问题效用之间隔着冻结解码器。$T=2$ 源于多档逐题反事实、同图异问和独立路由计时。两项均未启用冲刺加权综合分。

## I1 · 校准粗格与逐点补槽是否真正互补

**status: redteamed** · L3 · `method`（带机制诊断）· [F1/F2 跨脉络依据](literature/LITERATURE.md#段-d-跨脉络补刀与优先级重构2026-11-30)

**P × M × E。** 给冻结的单图 VLM 每图恰好 $K=K_b+K_r$ 个物理入口槽，要求全局布局可用，且散布小字可从图像本身读出。LLaVA 在 projector 前、Qwen 在 2×2 merger 后压缩。$X$ 为 $H\times W$ 的特征，$L=HW$。将正交 2D-DCT 截成 $r_h\times r_w$，小格 iDCT 乘 $\sqrt{K_b/L}$ 产生 $K_b$ 个空间采样点。用同一组系数**原格补零反变换**得到 $P_bX$，以 $\|X_i-(P_bX)_i\|_2^2$ 排序，另送 $K_r$ 个原位的 **$X_i$**。粗格赋予原图采样中心对应的整数坐标，细格保留原 ID；按空间顺序合并，明示位置碰撞和等序规则。DCT 基有全图支撑，采样中心只定义几何地址。视觉编码仍处理全图。固定总槽、规则无参、图像条件、问题无关、宿主冻结；Qwen3 的三个 DeepStack 支路须同步使用相同几何、索引与各自的特征。LLaVA 的一维位置单列。

**红队与一刀证伪。** DCT 与局部均值具有不同的频率响应，但数学差别须转化为模型能用的细节。设 $Q(B,S)$ 是使用粗格算子 $B$ 和选址规则 $S$ 的配对任务分。做四格 $B\in\{DCT,AvgPool\}$ × $S\in\{DCT残差,池化插值残差\}$，等 $K_b,K_r$、权重、坐标、槽序、输出内容和解码。四格可分别读出同锚时的主干效应、同主干时的选址效应和交互项。先验预测为在细字分散且两个选址图分歧的图上，用主干自身漏掉的证据选址更有利；必须另报全体题。要保留**频域方法**还须校准 DCT 的完整臂胜过完整的 **2D AvgPool + 双线性上采样残差**，在同质量下支付得起完整重建。如果只有选址主效应，保留选址发现；如果池化臂等效且更快，撤掉 DCT 主干；若两种残差都输给普通显著度，撤掉残差选择命题。融合优于纯频域这一项已有 Braco 正结果；其 p.9 Fig.5c 的 Spatial/Haar 对照也比单测稠密基线更强，但尚缺同冻结权重的校准 DCT 对池化＋插值残差。附测不重叠分块均值＋块内复制（块常数空间的正交投影），将插值规则的影响分出来。

- **纹理假阳性。** 保持文字、大小、位置、答案不变，只替换证据框外的平坦/高频纹理；同一背景换文字作阳性对照。按 dense 两图均答对的组及全样本分别报告，框只用于事后评估。以同主干同配额比较纯残差 $e_i$、同一图像显著度 $a_i$、$a_i e_i$、随机点；按证据框命中、背景占槽、对→错和错→对逐级判别。只有乘积在纹理替换后减少背景占槽、保住目标覆盖，且比单独 $a_i$ 减少净错误，才支持加权修复。单图注意力取得代价另计，注意力热图本身不能证成修复。已有干预研究说明换选址能改变正确性，其分母与本题的全样本净恢复分开。[VTC-AUDIT v1 p.6 Tables 2–3](https://arxiv.org/pdf/2610.34545v1#page=6)
- **局部槽内容与重复。** 固定同一批地址，分别送 $X_i$ 与尺度匹配的 $R_i$；对照 Bifocal 从粗池化中移除已选位置和 Foveated 的区域替换；另与只留 $K$ 个原位点、纯粗格、整图缩小比较。分离槽序、坐标冲突、重复内容；不以注意力增大直接判定“重复计数”。把 Bifocal 的图像支与完整图问双阶段系统分开，入口和各层两种预算分别对齐。[Bifocal v2 pp.8–9 §§4.2–4.4](https://arxiv.org/pdf/2610.18399v2#page=8) · [Foveated v2 pp.5–8 §§3.3–4.5](https://arxiv.org/pdf/2610.07729v2#page=5)
- **并入的 I2 前置诊断。** 对纯截频且未加 PE 的正交变换，$\|Y_{small}\|_F=\|P_bX\|_F$，故每点 RMS 比为 $\sqrt{L/K_b}$，相对原始 $X$ 尚须乘低频保留能量比例的平方根。常量输入给出逐值比例；一般输入只保证上述整体关系。先用原生冻结权重固定所有输入只开关尺度，再固定内容、物理槽数、序列顺序、整数网格及文本起点，只换缩图 ID / 原图整数采样中心；将文本偏移另作单因子。用同样 $L$ 个原格位置的 $X$ 对 $P_bX$ 单测截频损失，按非方图高宽比分层。已适配 Fourier 权重只作自身接口参照。Braco 的 polar PE 在小 iDCT 前相加，直接把比例套到其最终令牌会混入学习参数。[Fourier 固定实现](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/compress.py#L48-L52) · [Braco 固定实现](https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/src/braco/compressor.py#L318-L348)

**Top-3 CPW Δ 矩阵。** “明确空白”仅指所核版本的相应实验或算子。论文陈述为 `primary-paper`，Δ 为本课题判读。

| 最近论文 | P 问题 | M 机制 | E 边界与既有结论 | 剩余 Δ |
|---|---|---|---|---|
| Bifocal | 已覆盖冻结模型、局部细节和布局 | 已覆盖离散原槽＋粗池化，已选点从粗格 donor 中扣除，位置取加权质心；部分重叠于抗重复 | Fig.3 同位置分离局部池化内容与全局均值；Table 4 的无问题支路同样保留粗细两组，第二阶段仍读问题 | 用 DCT 与池化互换**同一批**细槽，检验算子特有的缺失证据。粗细拼接和显著 patch 本身已覆盖。[v2 pp.5–6、8–9、12](https://arxiv.org/pdf/2610.18399v2#page=6) |
| Braco | 已覆盖固定总数下的频率主干＋空间补槽 | 已定义原格正交残差；实际空间分支在 $X$ 上做可学习稀疏池化 | p.9 Fig.5a 比较同九槽分配，Fig.5c 在训练后的 16 槽比较 Spatial/Haar 和 iDCT 替换；p.20 Table 4 列每档设置 | 固定冻结宿主，残差决定**取哪个原位**，并与池化选址互换。只证明混合优于纯粗属已覆盖。[v2 pp.9、18、20](https://arxiv.org/pdf/2609.35232v2#page=18) |
| ApET | 已覆盖免训、用近似误差保护细节 | 特征空间中用少数基 token 拟合，其误差驱动排序，随后合并 donor；部分重叠于 I1 的残差评分 | Qwen 行按平均处理比例计；只要高误差原槽有用已有直接竞争证据 | 比较同主干同预算下的特征子空间误差与原图二维低通误差，以及裸 $X_i$ 与合并锚的差别。[CVPR 2026 pp.3–4 Fig.3、p.6 Table 3](https://openaccess.thecvf.com/content/CVPR2026/papers/Ma_ApET_Approximation-Error_Guided_Token_Compression_for_Efficient_VLMs_CVPR_2026_paper.pdf#page=4) |

**三项裁决。** ① 单篇覆盖：上述论文尚未直接给出冻结宿主上 DCT/池化主干 × 两种选址图的配对结果。**公开构想已经撞车**：Lacuna 的遥感研究提案明确写出低通网格、残差挑窗口、背景纹理归一化、原特征/残差内容和空间对照；它训练投影与模型，页面给出计划，未提供该实验结果。作者团队 Datasent 的工程报告也已在 Qwen2-VL merger 后按失真在 tile 级择优保真，使用 LoRA，且讨论 DocVQA 的位置失配。Lacuna 自述由系统生成研究假设，页面首次发表日未核。两份网页只用于核实公开披露，均不计作论文。另有 FlashCache 已在完整 prefill 后对一维视觉 KV 做低通、重建并按原位 MSE 留槽，不能把残差排名本身列为原创。[FlashCache v2 pp.4–5 Fig.3、Eqs.6–12](https://arxiv.org/pdf/2511.16786v2#page=4) ② 去黑话 Diff：泛称“首次低通＋残差补槽”撤回；换数据集、加缩放、关闭训练都不足以重立。③ 非平凡摩擦：同一高误差点既可能是被粗格抹去的字，也可能是纹理或已在粗槽中可读的内容；交叉选址、同锚与背景干预给出不同预测。仅保留这项可推翻方法选择的原则性增量 **L3**，未立 L4/L5。若只剩已有组合，降 L2。[Lacuna，Research Program / Baselines](https://lacuna.tiptreesystems.com/hypothesis/keeping-the-high-frequencies-where-small-objects-live-residual-band-visual-db3b8193ca0d30c6) · [提案生成说明 §5](https://lacuna.tiptreesystems.com/how-lacuna-is-made) · [Datasent，The hybrid policy / What we learned on DocVQA](https://huggingface.co/blog/datas3nt/vlm-benchmarking)

## I2 · 冻结接口校准

**status: dropped** · 独立 L2；尺度、位置与全格截频诊断已并入 I1。原判断“拆出频域崩溃三项因果份额” → 正交尺度只给出 RMS 恒等式，原粗格与新粗格还同时改变带宽；Foveated 已实现跨尺度混排、粗格左上角位置与原图文本续接，CAR 已同步 Qwen3 DeepStack 原槽索引 → 现有对手未单篇等效覆盖所有受控诊断（单篇测试），但把左上角换成中心、补缩放及同步支路的独立 Diff 很小，尚缺独立的跨尺度失效修复（摩擦测试）。若补尺度解释主要恢复，直接归入接口对照。多图 SIEVE 也已针对 Qwen 粗格构造 M-RoPE，其 InternVL3 一维位置消融只能作为邻近证据。[SIEVE v1 pp.11–12 Apps.B.2–3、p.18 Tables S6–7](https://arxiv.org/pdf/2611.00351#page=11) 重新立项的门槛是在固定尺度、内容和序列的干预下，展示可复现的独立定位误差及超出已有位置策略的修复机制。[Fourier v1 p.12 Fig.4，单图样例](https://arxiv.org/pdf/2508.06038v1#page=12) · [Foveated v2 p.6 §3.4](https://arxiv.org/pdf/2610.07729v2#page=6) · [CAR v1 pp.25–26 App. C.5](https://arxiv.org/pdf/2611.29489v1#page=25)

## I3 · 固定总槽下，按各档可补回的误差分配粗细槽

**status: redteamed** · L3 · `method`，附属于混合表示 · [F3 的既有证据](literature/LITERATURE.md#阶段-4已确立证据与可检验缺口)

**P × M × E。** 同一张图、同一冻结宿主与固定物理 $K$，对不同矩形低频窗 $b$ 比较 $K_b+K_r=K$ 的可行整数档。位置、输出和训练属性沿用 I1；只有配额随图像变，跨问题共用。令 $e_{bi}=\|X_i-(P_bX)_i\|_2^2$，$S_b$ 取 $e_{bi}$ 最大的 $K_r$ 个位置。$J_b=\sum_{i\notin S_b}e_{bi}$ 是在原格用低通填未选点、用原特征覆盖已选点的理想重建误差；冻结 LLM 实际接收粗格和带坐标原槽，对任务质量的预测要另验。固定截止频率、只换配比会过算局部价值：扩大低频窗也会改变每个细槽所补的内容。图表或 OCR 的类别名不能代替逐图的误差集中度；集中于很少几个点也可能意味着只需很少局部槽。

**红队、成本与止损。**

1. 先在开发图像锁定各档、最佳单一静态配比和任务混合权重；在隔离图上比较固定折中、全部静态档、同边际配额分布的打乱路由及逐图路由。分别算逐题事后最优、每图多问共用一档的事后最优和可部署路由，平局保留并列或按任务分报告距最优的损失。若**图级**上界相对锁定静态档都缺乏实用余量，撤 I3。上界有余量但精确 $J$ 的选档不优于打乱/静态，放弃由残差预测任务效用；同图异问反转只限定图像路由的上限。
2. **精确成本。** 一次 DCT 和频带平方和可给各档未加权总尾能量 $E_b$；扣去空间 top-$K_r$ 必须知道能量**落在哪里**。频谱幅度相同、符号不同即可改变局部峰值。精确多档参照需逐档合成原格残差或取得等价空间信息，另加逐点归约、排序、访存。若加权，连总量也依赖位置，选点须按 $w_i e_{bi}$ 排序。初稿“单次能量前缀和即可精确选档、低于 2 ms”撤回。
3. **避免多档全图 iDCT 的可证伪实现边界。** 可以用一次固定的 AvgPool＋插值残差算空间参考图，排序后记 $F(r)$ 为得分前 $r$ 个点所占能量份额。路由阶段仅比较 $\widetilde J_b=E_b[1-F(K-K_b)]$；选定一个频窗后只对胜出档做一次原格 iDCT，按该档真残差输出细槽。参考图总能量为零时回到开发集静态档。这是**近似**，不同频窗可改变热点排序和集中度。与精确多档 $J$ 比较选档后悔值，再与任务 oracle 比较答案净收益；失真和任务两层分别失败。时间须含 DCT、参考图/排序、选档、胜出档两种尺寸的重建、索引与动态组批。对照同 $K$ 的静态实现分账，按同质量、相同生成长度核首问及多问摊销；可满足的实际毫秒界尚无测量，外文 +1.8 ms 只作其自身的参照。

**Top-3 CPW Δ 矩阵。**

| 最近论文 | P 问题 | M 机制 | E 边界与既有结论 | 剩余 Δ |
|---|---|---|---|---|
| CondenseVLM | 已覆盖免训、逐图在同一 $K$ 下切两类槽 | 已覆盖两个通道的覆盖与失真边际收益，逐槽竞争；对应 faithful/context | Table 14 扫静态，Table 15 比路由，动态在 RefCOCO 低于 0% 静态，付 +1.8 ms | 低频截止变化会重排所有局部槽；须证明对此重排建模比通用边际收益更值钱。[EMNLP 正式版 p.22 Eq.33、p.24 Tables 14–15](https://aclanthology.org/2026.emnlp-main.771.pdf#page=24) |
| PromPrune | 已覆盖逐样本、问题无关的全局覆盖/局部显著配额 | 特征矩阵谱熵定配额、显著选择与多样性选择均发原槽；没有低通粗格 | Table 4 动态总体优于取各基准平均配额的静态臂，TextVQA/SQA 小幅倒退；静态均值非开发集最佳档 | 用同一混合压缩器只换决策器，比谱熵、$J$、打乱与最佳静态。特征矩阵谱与空间 DCT 频率分开。[v1 pp.7–8 Eqs.4–6、p.12 Table 4](https://arxiv.org/pdf/2603.14892v1#page=12) |
| Foveated | 已覆盖固定总槽的全局/局部取舍，已测图像端选择 | 固定高保真区域大小，改变九格中哪一格；训练 selector；粗细原位替换 | p.7 Fig.3b/Table 1 的择区 oracle 是逐题上界，近等槽缩图赢 OCR；p.8 Table 2 去问题与同表完整重跑相近 | 同图固定配额与各图选**多少**细槽，另与可变区域选择比较。任务间翻转的几何解释待测。[v2 pp.7–8](https://arxiv.org/pdf/2610.07729v2#page=7) |

**三项裁决。** ① 在已核三篇里，没有一篇对同一二维频窗的剩余误差与分散局部回补联合选档并给冻结下游结论。② 单说“按图动态分全局/局部”已被 PromPrune 覆盖；只换谱统计量属 L2。③ 缩紧粗格会同时扩大可选的细槽数、改变各位置的效用，空间纹理又可能替代真证据。精确 $J$、单参考近似、最佳静态与两种任务上界能把这三类失败拆开。**独立通用路由判 L2；L3 仅留在 I1 内检验这种耦合及其低开销边界。** 查新中保留一项分歧（`open-disagreement`）：用残差替换既有路由分数，至多构成消融；将“低频窗一变，原本值得保留的空间位置也变”作为研究问题，才具备原则性增量。区分两者要在同压缩器上与 PromPrune 式谱熵、区域 Laplacian 和锁定静态档实测对照。Bifocal 11 月在审回复的镜像亦提示逐样本分配可能只有有限余量，官方修订稿未核，表内判断采用 arXiv v2。若图级 oracle 无余量，或者质量改善不能覆盖相对静态的路由延迟，保留该负结果，撤模块。空间异质性预测配额收益已有明确先例。[S²Prune v1 pp.4–5 Fig.5、§3.4](https://arxiv.org/pdf/2609.01224v1#page=4)

## I4 · 同锚正交回填

**status: dropped** · L2。原判断“donor 写坏保留下来的 VisPruner 强锚” → RESTORE 的 64 槽实现原样取 32 个强锚，从另外 544 槽里产生 32 个合并槽，再拼接。Table 11 的 12 格为 10 升、1 平、1 降，Table 12 已扫保留/合并比例 → 可检验的是合并支内部损失和强锚被挤掉的份额。单篇覆盖不完整；相对 RESTORE、CondenseVLM 与 Carry，去黑话后只余 donor 在锚向量正交补上的写入。欧氏正交仍可改变与下游 query 的点积，缺少足以解决该摩擦的机制或数量级收益。独立方法淘汰。评测保留相同锚、donor、路由权重、写入范数、总槽和注意力校正；另设满额原锚臂单测配额替换。[RESTORE v1 pp.13–14 Tables 11–12](https://arxiv.org/pdf/2606.01711v1#page=13) · [RESTORE 源码 L222–254](https://github.com/cvlab-yonsei/RESTORE/blob/38b952518ca5aa8f2e6e3770796cff8c7d32258e/tokenreduction/tore/vispruner/llava_arch_restore.py#L222-L254) · [Carry v1 p.7 Tables 3–5](https://arxiv.org/pdf/2611.25506v1#page=7)

## 共用判读口径与检索留痕

同一冻结宿主、图像/题 ID、像素、物理入口与实际逐层槽数、原图文本起点、缓存位置、提示、官方 scorer、解码和训练暴露分别匹配。无外部 OCR 提示；定位、真值计数、逐题软分、逐页转写分开。二元题报告 $n_{01}$（错→对）、$n_{10}$（对→错）、两端都对及都错；净变化分母为同一批全部题，修复率分母为参照错题，回退率分母为参照对题。按图像分开发/检验、成组给差值区间；是否有实用增量取决于事先锁定的等效界及区间。区间过宽保留未决。所有“加速”另测视觉编码、压缩、prefill、decode 与完整请求；本阶段无本地性能数字。

**检索日 2026-11-30，窗口 2025–2026-11。** 外部检索覆盖 arXiv、CVF、ACL Anthology、OpenReview/会议页及作者 GitHub；同题预印本、会议版与代码去重。以下为检索使用的同义词族，阶段 6 首次纳入的论文见[新增台账](literature/LITERATURE.md#segment-e-new-papers)。论文内空白只限所核正文和版本。

| ID | 检索组合 A | 检索组合 B |
|---|---|---|
| I1 | low-pass / DCT / coarse pooled grid + reconstruction error / high-frequency + native patch | mixed granularity / mixed resolution + pooled context + residual selection / approximation error + OCR |
| I2 | Qwen M-RoPE + support center / pooled grid / mixed scale / DeepStack | Fourier Compressor + zero-shot / scaling / magnitude / position IDs |
| I3 | adaptive budget / marginal gain + global coverage / local saliency + fixed token budget | residual energy / distortion + coarse-to-fine / low-frequency + spatial allocation / static ratio |
| I4 | orthogonal / residual donor + anchor merging / OCR degradation | RESTORE / VisPruner + anchor budget / compensation / projection |

<a id="segment-e-reading"></a>

## 段 E → 段 F 用户定向阅读与讨论检查点

阅读按下表每篇的算法、最强结果与限制定位。页码均为所链接 PDF 的一基页码。两项均待用户决定是否值得进入段 F。当前没有实验台、命令或运行结果。

| 候选 / 对手 | 核心算法 | 强项与失效边界 | 已核官方实现 |
|---|---|---|---|
| I1 · Bifocal | v2 pp.7–9 Fig.4、§4.3 Eq.10，粗格只聚合未选 patch | pp.5–6 Fig.3 隔离位置信息与局部内容；p.12 Table 4 无问题细槽搭粗格，grounding 改善而 DocVQA 可退化，224 是入口、128 是层均 | 固定网格 LLaVA 的 [coarse_pool / residual_pool L89–117](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/bifocal/selection.py#L89-L117)、[select_fine 至 select_tokens L140–177](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/bifocal/selection.py#L140-L177)；[PDF](https://arxiv.org/pdf/2610.18399v2#page=7) |
| I1 · Braco | v2 p.6 Eqs.12–13、p.18 Eqs.34、36–37，区分定义残差与实际池化内容 | p.9 Fig.5a、c 同预算比较混合和算子替换；p.20 Table 4 仅 25 槽主设置用 iDCT，逐预算训练 | [_spatial_residuals / _low_frequency_tokens L301–348](https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/src/braco/compressor.py#L301-L348)；[PDF](https://arxiv.org/pdf/2609.35232v2#page=9) |
| I1 · ApET | CVPR 正式版 pp.3–4 Fig.3、Eqs.4–5，线性近似误差选槽 | p.6 Table 3 看 Qwen 平均 10% 工作点及相对 dense 的损失；该表任务集中于通用感知，非等入口的无提示小字诊断 | [Qwen forward 选误差、注入基向量及 gather 位置 L158–199](https://github.com/Maqkccx/ApET/blob/70cc01b215f4d74c5661c699919fe3aeda48bed0/qwen/model/qwen2_5_vl_custom.py#L158-L199)、[LLaVA encode_images L198–250](https://github.com/Maqkccx/ApET/blob/70cc01b215f4d74c5661c699919fe3aeda48bed0/llava/model/llava_arch.py#L198-L250)；[PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Ma_ApET_Approximation-Error_Guided_Token_Compression_for_Efficient_VLMs_CVPR_2026_paper.pdf#page=4) |
| I3 · CondenseVLM | EMNLP 正式版 p.22 §E.4 Eq.33，归一化边际增益分槽 | p.24 Tables 14–15，动态相对固定 1% 在 GQA/ChartQA/OCRBench 为 +0.1/+1.7/+2.5（各表原单位），RefCOCO 比最佳静态低 0.1，额外 +1.8 ms | 截至检索日未定位作者公开核心实现。[PDF，印 17929、17931](https://aclanthology.org/2026.emnlp-main.771.pdf#page=24) |
| I3 · PromPrune | v1 pp.7–8 Fig.3、Eqs.4–6，谱熵分显著/覆盖配额 | p.12 Table 4 动态相对均值静态提升总体，TextVQA 和 SQA 各低 0.1；p.14 Table 6 的总 prefill 高于同槽 VisPruner、DivPrune | [encode_images_promprune L152–216](https://github.com/jayaylee/PromPrune/blob/289ad46b47839bbb2015df723fbff755151e542e/llava/model/llava_arch.py#L152-L216)；[PDF](https://arxiv.org/pdf/2603.14892v1#page=12) |
| I3 · Foveated | v2 pp.4–6 §§3.2–3.4、Eqs.1、3、5，粗格与九选一原位高分区 | p.7 Fig.3b/Table 1，ChartQA 赢近等槽缩图、OCRBench 输；p.8 Table 2 去问题版与同表完整重跑近似 | [FoveatedSelector.forward / cell_scores L80–132](https://github.com/DongHyun99/Foveated-Compression/blob/d3feaa6701f8b4ab815e8fcbc81f2bcfc28bc1c6/models/foveated_selector.py#L80-L132)、[layout_cells / build_tokens L157–213](https://github.com/DongHyun99/Foveated-Compression/blob/d3feaa6701f8b4ab815e8fcbc81f2bcfc28bc1c6/models/mixed_resolution.py#L157-L213)；[PDF](https://arxiv.org/pdf/2610.07729v2#page=7) |
