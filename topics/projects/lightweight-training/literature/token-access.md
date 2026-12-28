# 同一组视觉token，文字读了什么、读了多少

2026-12-28 · Tier 1 · 机制诊断 · E001 开发阶段。**优先做 K3 的逐层份额交叉，再用同题异图交换轨迹检验答案是否随之移动。** 对核心视觉token 统一乘四已经有直接近邻。这里有价值的未知量，是为何开放同样数量的额外键，在两种选点下对可见性排序有相反作用。若两条路线只改变答 Yes 的倾向，终止这条机制解释。

## 现有证据能排除什么

**local-measurement**　只取 gpu41 已登记的 dev1、dev2。均用 Qwen2.5-VL-7B，单张正常参考 16 个视觉token。以下结果使用不同提示和批次，不跨表作差。

- [K1 审计、命令和原始证据](../experiments/E001-routing-adaptation/records/KEY-ACCESS-AUDIT.md#k1-正式读数)及[效应表](../experiments/E001-routing-adaptation/results/key_access_effects.csv)固定待检 64 个视觉token、原位置、B4 四问。图内全开时，在后缀从核心 16 个开放到全部 64 个键，192 件可见对 192 件阴性的 AUROC 在 wide 训练下，wide 选点变化 −.0272 [−.0525,−.0050]，DIV 变化 +.0852 [.0479,.1276]。Full 训练分别为 −.0413、+.0820。wide 的核心优先高偏离，DIV 的核心优先多样性。两路各用自己的原生子集，不能当成同一组 64 个位置。
- 后缀只读核心时，继续开放图内读取的四个区间均含零。wide 训练加 wide 选点的图内与后缀交互为 +.0567 [.0343,.0816]，图内上下文的作用可能依赖下游读取。核心仍可携带其它位置的信息，不能断言它们无用。同一组合从全开放换成后缀只读核心并乘四，AUROC 增 .0336，定位救 18 丢 10，正常与不可见各多误报 11、8 件。显式掩码端点对原生 64、16 各有 72、65 次首符号改变，分母均为 6,144。
- [O4 报告](../experiments/E001-routing-adaptation/REPORT.md#o4--排序与实际答对给出不同的低预算结论)及[八格交叉](../experiments/E001-routing-adaptation/records/BUDGET-CROSS.md)用 B1，wide MLP 专项训练和部署一起从 64 改到 16。两序平均的全体 AUROC 在 dev1、dev2 各增 .0114、.0580，限制到同产品、机位和参考后分别变 −.0435、+.1507。原序实际定位少 1、3 件，正常误报多 2、5 件。预算、训练和工作点都可能影响结果。

**协议边界**　截至 2026-12-28 10:29（上海），本次检索未见 K2、O5 已登记评分。仅采用 [K2](../experiments/E001-routing-adaptation/records/KEY-GAIN.md) 的真实 16 与 64、显式零、仅图内乘四、仅后缀乘四和两段乘四来区分长度与一般性增益。采用 [O5](../experiments/E001-routing-adaptation/records/SWAP-SCORE.md) 的同题换图与全倒序来排除固定题面偏好。O5 原协议含其它组，本提案须单独重建 dev1、dev2 分母。

## 最近工作和反证

**primary-paper**　2026-12-28 核对下列版本的全文 PDF，列出实际精读页，未做逐篇全读或代码复现。页码从文件第一页起算。查找覆盖 arXiv 的 visual token pruning / merging 与 multiplicity、attention mass、reallocation、residual interaction、attention knockout、activation patching，以及[复用索引](../../../../knowledge/research-reuse.md)、本专题[参考份额](query-reference-mass.md)、[分组预算](group-budget.md)、[题面控制](question-controls.md)和旧归档。以下限于所核版本，不作首创声明。

|直接对手或反例|能支持的环节与外推边界|
|---|---|
|[Token Merging: Your ViT But Faster](https://arxiv.org/pdf/2210.09461v3#page=3)，ICLR 2023，v3，PDF pp.3–5，式 1、§4.1 表 1f|ToMe 把合并规模的对数加到注意力得分。等键且可见范围相同，计数可恢复合并前的总权重。恢复输出还需要对应的值平均。不同位置、因果前缀或下一层表示分化后，不能由此推出复制四次和乘四等价。|
|[CAR: Reducing Decoder Output Shift in Visual Token Pruning via Coverage Selection and Attention Reallocation](https://arxiv.org/pdf/2611.29489v1#page=6)，2026 预印本 v1，PDF p.4 §2.1 式 5、pp.5–6 §2.3 式 11–12|最近的直接对手。分开图内摘要与组份额。在固定查询下若保留键占原组权重 ρ，乘 1/ρ 可精确补回组份额。按数量用 N/k 依赖交换性，高偏离选择可能系统性违背。动态逐查询补偿本身已有依据。|
|[StandIn: Restoring Position and Attention Mass in Training-Free Visual Token Pruning](https://arxiv.org/pdf/2612.00844v1#page=6)，2026 预印本 v1，PDF p.6 §3.5、p.18|用 100 张 COCO 训练图分三层组校准平均视觉份额，另处理位置。平均匹配不能保证同题两图的每个头按各自自然路径读取。|
|[Every Token Counts: Mass-Preserving Visual Token Compression for Video LLMs](https://arxiv.org/pdf/2612.10261v1#page=5)，2026 预印本 v1，PDF p.5 式 8、10，p.13 附录 A|同键时 log m 精确，异质簇需考虑查询方向上的协方差。首层近似复用到后层与每层真实轨迹有区别。视频簇的多重度也不能直接赋给未经合并的工业图像子集。|
|[From Token Importance to Conditional Removability: Rethinking Visual Token Pruning in Multimodal Large Language Models](https://arxiv.org/pdf/2609.26484v1#page=19)，2026 预印本 v1，PDF p.9 Stage 1、pp.18–20 补充 D-B 式 S2|CoRePrune 已分解删除残差之间的作用与共同重归一化。其 MME 诊断中选择会变，但对联合删除目标的贪心改进只有约 .3% 和 .2%，这两个数不代表答题增益。分解成立仍可能没有任务效应。|
|[See What You Are Told: Visual Attention Sink in Large Multimodal Models](https://arxiv.org/pdf/2503.03321v1#page=8)，ICLR 2025，v1，PDF pp.7–8 §5.1–5.2 图 5、式 4。[RAVE: Re-Allocating Visual Attention in Large Multimodal Models](https://arxiv.org/pdf/2605.18359v4#page=6)，v4 标注 EMNLP 2026 Main 接收，PDF pp.5–6 §5.1–5.3 式 8–9|VAR 把部分吸收位置的权重按比例分给视觉位置。RAVE 学习旋转前的查询键门控，可同时影响组内分配和总额。二者提示应保留逐头条件，无法单独识别本问题中的总份额效应。|
|[Pathways of Visual Information Flow in Vision-Language Models](https://arxiv.org/pdf/2607.03358v2#page=5)，NeurIPS 2026，v2，PDF p.4 式 4、p.5 §3 表 2、p.8 §4 表 4|Qwen3-VL-4B 的全部层文字状态替换后，合成定位 200 对和自然定位 1,770 对中，跟随文字侧的比例为 0.0% 和 89.9%。原文恢复分数只看两端都答对的图对，本实验保留全部异真值对。遮掉最后预测位的直接通路还可能引发其它通路替代。|
|[Which Computations Drive Visual-to-Text Transfer? A Causal Ledger for Vision-Language Models](https://arxiv.org/pdf/2611.38851v1#page=3)，2026 预印本 v1，PDF pp.3–4 图 2、式 1、§3.2|匹配图像、双向置换、在中间层恢复视觉状态并保留文字状态，给出了来源和方向检查。此处仅移交组份额，不能据此识别全部跨模态传输。|

[旧视觉 KV 归档](../../../archive/prefix-compatible-tiered-visual-kv/literature/02-METHODS-AND-VERDICT.md)已提出固定一层 Q、K、V 的分组 logsumexp 配平，并警告后层查询会漂移。[硬件稀疏归档](../../../archive/hardware-sparse-forcing-vtc/STATUS.md)保留了静态替代也能通过原检查的反例。因此只报告乘四、单层配平或画注意力热图均不足。上述近邻里尚未核到同一对工业图像上，同时交叉**允许读的子集、自然组份额轨迹、轨迹来源图**并核对实际翻答的证据。这个缺口支持局部机制检验，暂不支持另立压缩方法。

## 开发集判别实验

**workspace-inference，未验证**　首阶段沿用 [K3 运行前方案](../experiments/E001-routing-adaptation/records/KEY-SHARE.md)。冻结两份 A2 第 384 步 MLP，448²，正常参考 16、待检 64 个视觉token，图内均按原因果序，wide、DIV 各自保持相同输入和位置。只改待检结束标记起至最后有效提示位的后缀。无需新训练、缺陷掩码或标签，因果注意力约束始终有效。

1. **先录两条自然轨迹。** D 为完整组，C 为核心，O 为所有其它当前可见键，含正常参考及文字。对每层、每个查询头和每个真实后缀位置，用该端点旋转、缩放和因果约束后的得分计算 `r_M = LSE(M) − LSE(O)`，M 分别取 D、C。DD 与 CC 走各自的深层状态，CC 的份额未必逐处更低。
2. **逐层硬性配平。** 第一字母 G 指允许读取的待检组，第二字母 M 指轨迹。以当前分支状态重算组内加权平均值 `v_G, v_O`，输出 `sigmoid(r_M) v_G + (1−sigmoid(r_M)) v_O`。等价于屏蔽 D 中不属于 G 的键，给 G 加 `r_M + LSE_current(O) − LSE_current(G)`。DD 与 CC 自回放，CD、DC 双向交换。按查询头计算，不能对共享 KV 头先平均。实际配平只承诺 FP32 混合、转回 BF16 之前。
3. **按收窄到核心的方向报告。** 同份额比较 CD−DD 与 CC−DC，同集合比较 DC−DD 与 CC−CD。各取两项均值，相加应为 CC−DD。另报交互 CC−CD−DC+DD。若 wide 与 DIV 的反向集中在前两项，优先检查核心和其它内容竞争。若集中在份额项，应先检验轨迹是否携带本图信息。下游文字状态、参考与文字之间的分配仍会变，不能把任一差值解释为孤立视觉向量的贡献。
4. **数值反证先行。** B4 四问先核端点对 K1 dense、tail，自回放查逐头份额误差、题序、因果范围、选项差、首符号和救丢。差异达到待解释效应量时暂停归因。若结果依赖图内开放，可在同一限制图内读取条件下重录 inner、both 两端，禁止套用开放状态轨迹。全部分支保留 64 个待检视觉token 和视觉塔成本，另需端点前向、FP32 重算与存取轨迹，不报加速。

### 若允许读取的内容主导，先排除纯计数

复用 K1 的 offset，把核心成员标记在原序 64 个位置上循环移动 32 位。新组仍取 16 个真实键，在 DD 的同一逐头份额轨迹下和 CD 相比，另报与原核心的重叠度。若错位也达到相同方向与量级，优先保留缩小组内竞争或随机稀疏化的解释。只有原核心持续占优，才值得在真实 16 个视觉token 上研究选点。这个错位会同时改变内容、坐标及上下文，不能单凭输赢断定偏离强度有因果作用。

### 若份额主导，按同题图对交换注意力份额

只在前述交叉显示份额作用时继续。冻结 wide 训练，先只问可见性，改用 O5 逐题 B1，dev1、dev2 分别报告。两序、两种选点均先在相同 B1 算术重建端点和交叉，不能借用 B4 的轨迹或分数。若排序反向未复现，停在题面或算术敏感性。对同产品、机位、完全相同首参考、同一题面和菜单、相反真值的所有无序对做双向干预。逐词对齐后，保持接收图的键值、组内计算与可读集不动，仅把指定 M 的份额路径换成另一图对应路径。每对双向使用，轨迹边际分布按对保持。真值仅用于离线组对和评分，不进入模型。不同图复用次数要列出。

令 i 可见、j 阴性，s 为两序平均 Yes−No。主量为 `[s_i(自身) − s_j(自身)] − [s_i(对方) − s_j(对方)]`。正值说明互换后区分变弱。再分别报两图分数向供图真值移动的比例、实际两序均对的救丢、同条件并列计半的排序，以及正常与不可见两类误报。若只压缩分差且没有方向性翻答，保留不匹配扰动解释。补同真值配对作参照，保持同样条件并报告覆盖，不能假定其扰动幅度相等。最后才分别只交换末个提示位、只交换更早后缀和全后缀，检查直接读取与文字中继是否相互替代。

同一产品内全部工件和图对整体重抽 2,000 次，给出 95% 分位区间、工件数、产品数、配对数和单件最大复用次数。可见性以外的类型和象限留作复验，须换成各题两个真实语义的分差，另报去空与实际首选。**即使跟随供图，也只说明这套冻结系统可通过该轨迹改变回答。** 轨迹由完整输入产生，可能本身编码答案。使用异图轨迹依赖另一张待检图，限开发集诊断，不得转述成单参考部署能力。
