# R110　换成正常内容后，同图报警变化还在吗

Tier 2 静态准备。代码及合成测试 unverified。[carrier_contrast.py](carrier_contrast.py) 只接收开发 A 与独立正常校准的内存结果。每张原图有 R69 布局 R 和 merger-only 布局 M，均为 192 行。Q 使用本图原内容，D0、D1 换成同产品固定正常支持图的内容，沿用本图各自布局。两供体分别取预定顺序的首张、末张。上层须锁定原始读出、供体角色与顺序、门、布局、行序和位置对应。

**解释边界**　D 没有继承原图缺陷。D 上的方向仅说明原图某个报警变化能否在其布局承载正常内容时重现。复现可能来自布局泄露图像信息、位置与正常内容的交互、共同校准等因素。它不代表供体检出异常。反过来，消失也可能来自替换后打分分布改变。两供体是固定对照，不能外推到随机正常图总体。Q 与 D 的差不能单独识别语言模型读取缺陷的因果作用。

## 接口

evaluate(items, *, seed=42, reps=2000) 接受原始字典序列，每图一条，返回按 TABLES 命名的五张行字典表。输入含 id、group_id、role、dataset、product、label、tiny、branch、same_layout、qR、qM、d0R、d0M、d1R、d1M。branch 是 R69 的 L/H。same_layout 是布尔值，为真时三个内容各自的 R、M 原始分差必须精确相等。不同布局也容许同分。拒绝重复 ID、组跨产品或角色、校准含异常、产品集合不齐、非有限分与未知角色。无逐图 ID 输出。

## 主对比与阈值

各库按图合并，分别报告 normal、tiny、other 和 anomaly。最后一项为 tiny 与 other 的并集，不能再次加总。六个原始读出均为 Yes 减 No。按产品、内容和布局分别用独立正常校准图取第 n−⌊n/20⌋ 小分，严格大于相应阈值才报警。

| mode | R 与 M 的计算 | unit |
|---|---|---|
| score | 两个原始分直接相减 | score，模型原分差 |
| own | Q、D0、D1 各自两种布局独立重定阈值，再相减二元报警 | pp，报警率百分点 |
| common_M | 每种内容内部共用该内容的 M 阈值 | pp |
| q_cuts | D 的 R、M 分别沿用 Q 的 R、M 阈值，Q 保持 own | pp |

contrasts 每库、类别、供体和模式报告图数 n、独立组数 groups，以及 q=Q(R−M)、d=D(R−M)、delta=q−d 的均值。报警量乘 100。原始方向为增加分数或报警；fav_q、fav_d、fav_delta 另将正常方向反转，正号沿原图有利方向。正常的区间反号并交换上下界。score、own 用 [STATS](STATS.md) 的 2,000 次组重抽，按 seed 42 分出 A 和校准两条独立流，按库、产品、ID 排序，复用 paired.weights 和 paired.thresholds。六个读出共用每次的同一组索引，重定各自产品阈值，在抽内相减后取有效抽的 2.5% 和 97.5% 线性分位数。共同供体、已拟合的门和布局固定。列名后缀 _lo、_hi，valid 为有效次数。两项诊断仅给原点，reps 为 0，valid 与区间留空。分母为零时点留空。有效数不足和区间退化需单列解释。

## 精确复现与反向

transitions 在每库与类别内同时给分支和同布局的联合细分及边际。branch 和 same_layout **均为星号** 的行是全体汇总。各供体单列，每行是一张九格表。对同一张原图，令 e=(2y−1)×(R 报警−M 报警)。正、负、零分别记 rescue、loss、tie。前一个词是 Q，后一个词是 D。tie 只表示布局间报警相同，不区分两者同报或同不报。

- 直接报告用 mode=own、q_policy=own。rescue_rescue 与 rescue_loss 分别为 Q 救回在 D 下精确复现和反向的数量，分母 q_rescued。对应的 loss_loss 与 loss_rescue 分母为 q_lost。原图改变时，由方向已能唯一恢复 R、M 两个报警位。九格和必须等于 n，q_tied 与两个改变分母同列。d_positive 和 d_negative 为供体的同向定义边际。
- both_rescue、both_loss 为两供体同时精确复现原事件。both_reverse_rescue、both_reverse_loss 为两供体同时反向。两供体行重复显示这些交集，不可相加。
- 只改供体阈值时始终取 q_policy=own，再比较 mode=common_M、q_cuts。own_match_rescue、own_match_loss 锁定原 Q 和本供体 own 同向的样本。retained_rescue、retained_loss 仅计其中在新阈值规则下仍精确同向的同一批图。另列 mode=common_M、q_policy=common_M，同时剔除两边各自布局阈值差，直接对应 contrasts 的 common_M。不要将其变化后的分母替代原图真实事件。
- 同布局若仍出现 own 翻转，来源只能是同内容下两个布局的全产品阈值不同。此处 common_M 必须无翻转。q_cuts 仍容许因两个 Q 阈值不同而翻转。若原始复现大多在共用阈值时消失，阈值解释不可排除。即便两种诊断都复现，仍须检查供体一致性和产品集中度。

products 列逐产品三项点值。leave_product 按原图数加权删除一类产品，报剩余 n、groups、原始 original 和删后 q、d、delta 及有利方向。reversal 只计 delta 严格异号，非零变零另列 to_zero。thresholds 报各产品、内容两条原精度阈值 r、m、差值、同分和严格超线数，以及校准图数、组数与同布局数。

[test_carrier_contrast.py](test_carrier_contrast.py) 使用合成九格、纯阈值反向、正常符号、两供体交集、删产品反转，以及逐次展开组和排序的独立区间核验。未执行。
