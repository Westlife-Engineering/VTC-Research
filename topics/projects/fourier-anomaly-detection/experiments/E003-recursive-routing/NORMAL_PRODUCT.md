# D136　正常报警重合度能否预判整产品可替换性

[D135](PRODUCT_CEILING.md) 使用已知 A 答案枚举整产品替换上界。D136 检验一条只看正常校准读出的产品排序，在相同产品名额下和反向排序及均匀抽取产品比较。上界和排序是不同问题。这里的抽样区间未校正开发观察对研究假设的影响。

## 输入、排序和隔离

[normal_product.analyze(rows, seed=42, reps=2000, stop=...)](normal_product.py) 输入为同图对齐的字典列表，有 id、group_id、dataset、product、role、label、tiny、timed 和三种有限原分。r 是 R69 语言读出，x 是 pool69 双峰原分，p 是 P61。每个库内产品都有 A 和独立正常 calibration，校准图不参与测速。组不能跨库、产品或角色拆分，测速标记也须整组一致。调用方核完整名单、来源和逐图读出。

对每个产品、每个读出，在 n 张正常校准图上取第 `n − n // 20` 小值，严格大于才报。用**同一批校准图**的 r、x 报警交集数 I 与并集数 U 定义 J=I/U，U=0 时 J=0。排序用整数有理数，CSV 中 jaccard 是展示值。空并集和两个非空但不重合的集合均得零。小校准集、尾部并列都可产生大量零，不能把零直接解释为不兼容。

每库按产品名的 Python 字符串顺序编号。产品数 m 决定名额 k=⌈m/4⌉，正序 forward 按 J 降序，反序 reverse 按 J 升序。两者同分均先取名字较小的产品，因此可有重叠，甚至完全相同。恰选前 k 个产品的全部图用 x，其余产品用 r。选择只接收校准的交并数和固定产品顺序。A 的输入分数、标签、分支、图数、测速构成和 P61 均不参与选择。各产品一律采用相应原读出自己的阈值。正式库 12 个产品取 3 个，15 个产品取 4 个。实际名册由上层核验，统计核也允许合成小库。

## 配对与区间

按 [STATS](STATS.md) 和 [swap_effects](swap_effects.py) 的顺序，在库、产品、角色内按 id 排序。由 SeedSequence(42) 生成 A 和校准两个独立随机流，实物组按正常、微小、其他异常的组内组成分层，同一组各图共用抽中次数。按产品名顺序消耗两路权重。第零列保留原样本，另做 2,000 次有放回配对重抽。

每次按校准图的实际重数重估三臂阈值，用同次校准组权重计算 I、U。若同一正常组被抽到多次，各副本都计入交并数。重排全库产品，重新执行两种分派，名额保持不变。每次都将该轮的阈值和分派作用于同一次 A 重抽，先合并库内图像计数，再按图求率。区间是有分母各轮的 2.5%、97.5% 线性分位。空分母的率与区间留空。产品集合固定，区间不涵盖换产品、换支持库或推断新域的风险。

## 报表

返回 `TABLES` 里五个列表。按库分列。质量与正确率是百分数，差值为百分点，J 和重抽频率为 0 至 1 之间的比例。各表以原样本报告点值。

- **products** 每产品的 bit 从 0 开始。A、positive、normal、tiny、timed 和 r、x、p 的 tp、tiny_tp、fp 同 D135。cal_n 和各臂的 cut、cal_fp 为校准分母、切点和报警量。intersection、union、jaccard 是 r 与 x 的校准重叠。forward、reverse 各有 rank（1 起）、selected（0 或 1）、draws、frequency，后两项不含第零列。rx_disagree、rp_disagree、xp_disagree 分别给对应两臂的 A 报警分歧图数，any_disagree 为至少一对分歧的图数。rx 另给 tiny、positive、normal 分歧，其中微小是全异常子集。
- **allocation** 每种排序各一行。mask 是产品位掩码，names 是按原名排序的 JSON 数组字符串。saved_A、saved_timed 是相应产品内的 A、测速图数，每图只计一次。相同 k 不保证相同图数，省图数不能换算为新路径的端到端时延。
- **quality** r、x、p、forward、reverse 各自给 tiny_recall、recall、fpr 三端点的 n、报警分子 count、point、lo、hi 和 valid。
- **pairs** 给 forward 减 reverse，以及两种排序各减 r、p 的三端点差。rescued、lost 表示对照错误改对和原本正确改错，正常图的救回指消除误报。先按同图统计报警不一致数，再用正确数净差还原两个方向，逐轮核计数恒等关系。两向张数区间分别加 `_lo`、`_hi`，与该端点差共用有分母次数 valid。FPR 的正差意味着误报增加。
- **random** 参考 uniform_k 是给定当前 A 和校准抽样下，所有 m 选 k 种产品集合的等概率期望。总正确数 C = TP + 正常图数 − FP，微小只在 TP 中计一次。每个产品恰有 k/m 的入选概率，所以期望正确数为 `expected_num / m`，其中 `expected_num = (m−k) C_r + k C_x`。对排序给出 correct、expected_correct、accuracy、expected_accuracy。正确率差按 `100 × delta_num / delta_den` 计算，`delta_num = m × correct − expected_num`，`delta_den = m × n`，保留整数供复查。每轮与同轮条件期望作差求区间，不另抽随机子集。此区间不描述某个随机子集自身的离散程度，也不保证每项质量同时守线。

正常尾部重叠不提供异常读出的同图等价证明。两种方向可能由少数产品、校准并列或名称决胜驱动。全量 A 观察不能直接证明未见验证合格，分配节省也不代表实际速度。

[合成测试](test_normal_product.py) 以 [paired.weights](paired.py) 产生整组权重，逐轮显式复制校准与 A 图，独立核对阈值、交并、名额、选择频率、两向转移与均匀子集的正确率差。另覆盖空并集、平局、两库名额、隔离和非法输入。Tier 3 与来源复核等合并的 14 项测试通过。记录见 `$R/logs/tail-136-03.log` 和[收尾复核](records/CLOSE-REVIEW.md)。
