# D115j 保持布局的方向干预

按 [R115](records/R115.md) 解释固定位置下原读出分离和报警变化。统计核仅接收原始模型读出，不能核实最近正常行、方向、范数、位置、掩码或运行成本。对应证据由前向与验收层独立核对。

## 输入与配对

[angular_stats.py](angular_stats.py) 的 `analyze(data, seed=42, reps=2000)` 接收开发 A 和独立正常校准的完整逐图列表。每行有 id、dataset、product、group_id、role、label、tiny、scores。要求两角色产品齐全、同组不跨产品和角色、图号唯一，校准全正常。scores 给十个有限的 Yes 减 No 原分。全量 12,221 张的名单、顺序映射与读出来源由调用方验签。

布局 A 的原臂为 A192，布局 U 为 uniform。每个布局各有 out、in、shift、double 四个方向，记作 `a115_A_out` 等。每布局先做四个方向各减原布局，再做 out 减 in、out 减 shift、double 减 out，共十四对。每对前者为 candidate，后者为 reference。只在相同布局内作差。

## 估计量

对图 i 定义 Δᵢ 为候选分减对照分。对 tiny 微小异常、other 其余异常、anomaly 全异常各自独立取有该类且有正常 A 图的产品集合。每产品在该类内对 Δᵢ 按图求均值，减去同产品正常 A 图的均值，再对共同产品等权平均。正常 A 图估计背景分移，正常校准图只用于定阈。若所有图同幅平移，原分交互为零。点值对 FP64 逐图差取精确有理均值，以免判读删产品变号时把相消误认为微弱正负。

报警统计覆盖全库，按图合并，各类别使用自身分母。对每产品每臂取相应正常校准分第 n − ⌊n/20⌋ 小，严格大于才报警。每对用三条判决区分干预和校准来源。

| 记号 | 分数 | 阈值 |
|---|---|---|
| ref | 对照 | 对照 |
| fixed | 候选 | 对照 |
| own | 候选 | 候选 |

对原布局时，fixed 采用 A192 或 uniform 的原线。out 对 in 时，fixed 采用 in 的线，与 [paired.py](paired.py) 的 fixed_threshold 含义一致。每轮都重估对照线。保持同线比较不等于始终使用首次样本的数值。own 减 ref 等于 fixed 减 ref 加 own 减 fixed，逐图得失可能相互抵消。正常组中正百分点差表示误报增加，救回数始终按纠正错误计。

按 [STATS](STATS.md) 的库名、产品名与图号顺序，用 SeedSequence(42) 分出 A 和校准两个独立随机流。复用 [swap_effects.py](swap_effects.py) 的组权重与阈值。完整产品按组内类别组成分层，整组有放回重抽 2,000 次，所有臂共用索引。缺某类的产品仍消耗原有抽样流。原分交互冻结原共同产品集合，任一所需分母为空时不替换产品。每次重抽先计算差，再取有效重抽的 2.5% 和 97.5% 线性分位。空分母留空。内存以单产品权重、判决矩阵和库内累加向量为主。

## 输出与核对

返回 TABLES 所列四张表，均为可序列化行列表。前三表以 dataset、layout、candidate、reference、kind 为键。

- **raw** 列 products 产品总数、common 共同产品数、n 与 normal 两类在共同集合的图数，defect_change 和 normal_change 为两类产品等权平均分移。point 为二者之差，lo、hi、valid、reps 给区间、有效次数及计划次数。
- **leave_one** 仅在原共同集合依次去掉 omitted 产品，保留 remaining 个产品。point 为重算交互，reversed 标严格反向，to_zero 标由非零变零。删后无共同支持时三项留空。
- **alarms** 在上述三类外加 normal。n 为全库该类图数，ref_hits、fixed_hits、own_hits 为三列报警数。ref_pp、own_pp 和对应的 ref_lo、ref_hi、own_lo、own_hi 为百分数及其区间。point、lo、hi 为 own 减 ref 的百分点差及区间，fixed、fixed_lo、fixed_hi 为 fixed 减 ref 的百分点差及区间，cal_pp 为 own 减 fixed。上述分母一致，共用 valid 和 reps。rescued、lost 计 own 相对 ref 的救回与丢失，加 fixed_ 前缀计 fixed 相对 ref，加 cal_ 前缀计 own 相对 fixed。
- **cuts** 每 dataset、product、arm 列原样本 cut、校准图数 cal_n、严格越线数 cal_fp 和同分数 cal_ties。

外层核 S115 时，将 tiny、anomaly、normal 分别对到 tiny_recall、recall、fpr。逐对核分子、质量区间、配对差、固定对照阈差与救回丢失。other 单列，不将两个召回率直接相减。

**主预言**要求 A 布局 out 相对原布局、in、shift 的微小原分交互在两库均为正，且各自重校准后每对微小检出有净增，全异常差不低于 −2 点、误报差不高于 +1 点。原分交互区间含零或删产品变号应标不稳。原分交互未通过不能用 U 或双倍剂量替换原预言。原分分离增加也不能代替实际检出或时延证据。

[合成测试](test_angular_stats.py) 覆盖共同支持、产品等权、整体平移、严格同分、分离增加但检出下降、删产品反向以及多产品多库混合组。按正式次数调用 paired.quality 作交叉核对，并独立按配对权重复算原分区间。Tier 2 静态交付，未执行。
