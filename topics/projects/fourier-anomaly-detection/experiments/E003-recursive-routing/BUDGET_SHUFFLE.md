# R109　固定动作后的等预算随机化

Tier 2 静态准备，未运行。[模块](budget_shuffle.py) 只处理调用方已逐图验签的两列真实分数。它不加载数据或模型，也不接触其他分区。研究问题是在每层 72 行与 192 行的总数不变时，把短预算给原 H 支是否比随机分配更好。反向给原 L 支另用自己的同额对照。两个方向的总成本通常不同。

## 调用与固定条件

```python
import budget_shuffle
tables = budget_shuffle.evaluate(items, draws=999, seed=42)
```

`items` 是 A 和 calibration 的完整逐图字典列表。每行需有非空字符串 id、dataset、product、role、group_id、branch，整数 label（0 或 1）、布尔 tiny、有限实数 short 与 long。两列是该图原动作在 72、192 行的真实读出；分派 L、H、原有固定系数和所用动作不能因预算变化。调用方负责核对清单完整性、图像、来源、轨迹、实际执行量与读出身份。模块拒绝重复 ID、跨产品或角色的同组、缺少另一角色的产品和非正常校准。它不能从两个数值验证上游身份。

每产品按 `k=n−n//20` 取校准原分第 k 小值，严格大于才报警，同分不拆。真实方向为 H_short、L_short，固定参考为 all_short、all_long。即使两图换预算，取的仍是各自原动作的分数。全短和全长不参与置换。

## 随机化和核验

1. 使用 NumPy PCG64。库名、产品名字典序，先 A 再 calibration，按实物组大小升序。层内按 group_id 排序，组内按 id 排序。每组形成按 ID 对齐的布尔预算向量，H 为短，L 为长。不使用分数、标签、是否微小或组标签构成决定置换。
2. 每层每次对组序号独立无放回置换，允许自配、固定点和重复抽到同一种分配。每批至多 128 次，逐层用 `Generator.permuted(..., axis=1)`。每条预算向量整体移动，逐个组内位置核对短图数，另验整层和角色预算。第二方向逐位取补，两个方向严格配对。仅一个组或所有组预算向量相同的层保留原分母。不同向量即使短图总数相同，交换后仍可改变组内分配。
3. 同一次抽取产生三个结果。A 表示只换 A 的预算，原校准阈不动。calibration 表示只换校准预算、重定阈后对原 A 分数重报。both 共用这两份置换，换 A 预算并套同一次随机校准阈。两种单侧影响相加不保证等于联合影响。对所有分数使用 FP64 比较，随机阈由每次分配后真实校准分的顺序统计量得到。
4. 预算指每图进入后续读出的视觉行数。只固定每个库、产品、角色、实物组大小层的该项总数，不能据此推断等时延、等显存或等检索量。特别是 H 和 L 之间的短预算分配发生变化，动作和步数成本可能有交互。

## 返回表

所有值均为可用 `json.dumps(..., allow_nan=False)` 序列化的字典列表。调用方应另外记录 seed、draws、输入和程序签名。

| 表 | 行与主要字段 |
|---|---|
| actual | 库 × 四方向。n、cal_n、short_A、short_calibration、tokens_A、tokens_calibration、cal_fp、cal_ties、tiny、positive、normal、tiny_tp、tp、fp、products |
| products | 同上按产品分列，加 product 和 cut，保留每产品真实阈值 |
| strata | 库 × 产品 × role × size。groups、n、vectors、movable、fixed_reason、H_short 和 L_short 短图数、相应 tokens 总量、unchanged_draws、moved_mean 改变图数均值和 moved_groups_mean 改变组数均值 |
| metrics | 库 × 真实方向 × shuffle × metric。n 为对应分母，observed 与 random_mean、random_q025、random_median、random_q975 均按分子张数。observed_minus_mean 为原分子减随机均值，误报减少时为负 |
| net | 同库同方向同次置换的三个方向一致后的百分点差等权平均，metric 为 equal_net，另给 tiny、positive、normal 分母 |
| leave_one | 四项 metric 各删去整个 omitted 产品后的 benefit_pp、全库 full_benefit_pp、是否严格反向 reversed。每次仅减该产品同抽观测，其他产品的分配和阈值保持不变 |

metrics 的 tiny_recall、recall 分别计微小和全部异常命中，fpr 计正常误报。rescue_mean 是真实正确、随机错误的平均张数，loss_mean 相反。每抽验证两者之差等于对应分子差乘方向符号，前两项为 +1，误报为 −1。除以分母再乘 100 得到有利于真实分配为正的百分点差。

metrics 和 net 共用 benefit_pp（均值）、benefit_q025_pp、benefit_median_pp、benefit_q975_pp。等权量在每次抽取内先以分母最小公倍数合成整数差，再求尾部、均值和分位。微小包含在全异常内，两项并不独立。净值仅作诊断，各库各项仍分别守线。若分母为空保留零分子，相关比例、尾部和等权结果留空。

尾部取含并列的单边比例，加一修正，分母为 draws+1。p_random_le、p_random_ge 直接比较随机分子和观测分子。p_true_better 计有向收益 ≤ 0 的抽次，p_true_worse 计 ≥ 0，tied_draws 两边都包含。随机分位数只取模拟结果，使用线性插值。它们描述固定观测条件下的错配分布，不能读作新样本置信区间或随机试验的因果结论。

valid_omissions 和 reversed_omissions 计有效删类和严格变号次数；跨过零才算反向。counter_omitted 选对原方向最不利的删除，原均值非负取删后均值最小，原均值为负取最大，同值按产品名。counter_benefit_pp 给该均值。没有有效删除时产品和值留空。

[合成测试](test_budget_shuffle.py) 用人工读出逐抽复算两方向和三种随机化，核预算向量、混合组、平局、严格阈、空分母、删类反向、身份拒收和 JSON 兼容。未运行命令（unverified）为 `"$PY" -B -m unittest -v test_budget_shuffle`。
