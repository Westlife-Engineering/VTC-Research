# DINO69 · 单层首查和按需融合

[分树](../results/lateexit/TREE.md) · [结果](../results/lateexit/REPORT.md) · [运行索引](../results/lateexit/runs.md)

使用 E001 目录的 `./run`。记录索引中的每个 Run 收据给出实际入口、模型、清单、运行环境和父项顺序。逐件分数、交付、受试清单与完整日志只留在仓外。仅六个已用产品的开发与训练正常，不读取独立校准和留出角色。

## 复算

- [collect.py](collect.py) 依次读 D62b 按编号 0–7 的八组逐件分数和覆盖、D62c 总表以及 D62d2 同图双层结果。复核每折同一参考集、同一批工件、其余 56 件训练正常的相同次序和固定路径原判。对每个门槛计算实际动作与同额置换的条件期望，利用 [D33](../validationcost/law.py) 的共同候选联合概率核对固定全读与按需的逐件翻转。
- [compare.py](compare.py) 先平均八库，再在六品内按正常、微小、其余异常分层配对重抽 4,096 次。每件在所有策略下使用同一重抽次数。主区间限 R30。只在训练正常候选分组和当前开发件条件下作比较。
- [envelope.py](envelope.py) 从 D62e 固定臂逐件计时估计额外开销的容许上限。只拼接首库使用 T16 最高分对齐、原门槛的动作，核每件借用记录的报警与位置过半，计完整首查重复付费时的点积。此步不执行新服务。
- [export.py](export.py) 在 E001 执行 `python3 -B -m lateexit.export`，逐份核验收据、源码副本、产物摘要与 SHA-256 后导出选定汇总表。失败运行同样保留。各折完整表在对应 Run 的 folds.csv。

## 在线执行接口

[branch.py](branch.py) 的 `train_gate(x, y, mode, radius=1.)` 接受两组长度 46 的未标准化分数，前 16 个给训练最高分和总体标准差，其余 30 个按最终规则打分后取第二高为门。模式为 neg、band 和 always。训练、定门槛期间要付两层完整计算。

`First(tower, route)` 建立首段 CUDA graph。每次上传单图后首段返回首层的展开后输出、第 3 块特征、未展开的压缩序列及当前图展开所用的缓存。`front.tail(12)` 捕获续算，必须在首段捕获后建立，执行时使用同一工件刚产生的压缩状态。服务逐件串行，不能在一次请求的首段和末段之间插入另一图。

`decision(actor, image, front, tail, early, late, gate, forced=None)` 需要 D62e 的 Actor，early 和 late 为已有路径对象，后者持有两套字段库。front 的前两项必须分别为当前首读和 B3，tail 返回末读。第一层查库取联合库的第一个成员。停止时复用首查的两个位置并按需补查邻域，续查时按原 D62e 重新求联合上界和真距离。位置使用交付层自有的原分标准化与留品 VH。此函数使用 784 输入和相同 far32 交付。D69 首查保留 392 格，D68e 通过替换前段与后段支持其他宽度。forced 只在预先分配动作的诊断臂指定。

[live.py](live.py) 同进程同卡真实建库、拟合和测量，父项取 D62e 原始四项。静态用 [D62e 服务](../reexpand/blend_live.py)。同数错配按产品固定种子置换，正反顺序取同一动作。每个产品的支持、16 件拟合和 30 件定门槛均现场重新编码，逐项与离线密算检查。动态只是调用同塔最后一层，不重新编码 RGB。

[audit.py](audit.py) 再查同卡独占、逐次执行顺序、首末分、边界、两峰和真距离邻域、位移、重复输出、像素及计算量。用所有密算分数独立重定门并核二元等价。额外查库工作完整计入。复杂度表的轮数指最后一次查库，actions 表的 rounds 再加上实际续算时首查支付的轮数。

## 表字段

- [fixed.csv](../results/lateexit/fixed.csv) 固定臂与 [summary.csv](../results/lateexit/summary.csv) 主表按工件数计。`max`、`avg` 为训练最高分或均值对齐。`original`、`refit` 指沿用全读门槛和按有界分数重算。`half` 为微小报警且覆盖过半，`micro` 为微小报警，`fp` 为误报，`tp` 为全部异常报警。`calls` 指付费续算个数，另以 normal、tiny、positive 计分组个数。`calls1` 是异常占比 1% 且类内分布不变的续查概率。
- 原始两侧交付共同保持同一份额的截止候选。`recut + bound + location` 等于有界按需相对原全读的过半差。先换门槛，再限制报警分数，最后强阳切换位置。`deep_half` 假定报警仍按限定分数但强阳也付末层定位费用。`loc_gain`、`loc_loss` 为强阳使用首读位置相对末读位置的过半得失。`disagree` 为同一条门槛下强制有界引起的报警翻转数。
- `shuffled` 与 `balanced` 分别为同品、同品且首读过门与否两个层内等量置换的过半期望，首读过门与否使用当前策略的同一门槛。两者不重新拟合置换后的混合门槛。`shuf_fp` 和 `bal_fp` 为各自误报。`vs_*` 为当前路径减参照的过半差。
- [paired.csv](../results/lateexit/paired.csv) 中 half、micro、fp、tp 为相对全读的差，calls、normal、tiny 为实际续查量，location 是强阳早读位置效应。每列的 lo、hi 为条件重抽的 2.5% 与 97.5% 分位。[products.csv](../results/lateexit/products.csv) 留 R30 和最高分归一的分品数。按臂精确重构的门槛和动作存原始运行。

## 随机门槛与动作匹配

[randomized.py](randomized.py) 使用逐件复算 Run。以同品、同库、同规则的开发平均续查率作为独立随机票据概率。另列每库六品合并的统一续查率。同品的每份候选按独立票据选首分或末分，之后在 56 中无放回抽 30，取第二高。对每个待测分数，计算全池中有多少分数大于或等于它。两路都满足者固定，只有一路满足的两组分别遵循二项分布。卷积后按超几何概率求被抽中的达标件数最多为 1 的概率。算法用含重复值的六件小例子穷举验算，并复核真实池上 p=0 和 1 的退化情况。

[tickets.csv](../results/lateexit/tickets.csv) 和 [tickets_paired.csv](../results/lateexit/tickets_paired.csv) 中 chosen 指有界分数重定门，original 沿用全读门。shuffle 和 shuffle_old 是对应当次同数置换，保留各自门槛。tickets_old、tickets_same 使用按品匹配的期望续查率，依次沿用原始全读门或 chosen 门。tickets_refit 为独立票据下重设门槛，uniform_refit 另将每库各产品的概率统一。区间比较按原件配对，条件于为匹配负荷所用的概率。票据的概率取自整个已见开发批，不应直接用于部署。

## D68d/e · 三种折叠时序

[比较报告](../results/lateexit/SCHEDULE.md)。[schedules.py](schedules.py) 依次读 D68b、D69a 汇集、D68a 八库，沿用相同条件概率。主表字段同上，config 0、1、4 对应 294→98、392→98 和常 294。schedule_pairs.csv 中 self 和 full 指各自的首读和全读，map10、map11 指相同折叠下 10+11、11+12 两张距离图平均。fixed392、map392 为常 392 的 B11 和 11+12。exit392 用 D69 同一首层、同模式、同定门规则。shuffle、balanced、tickets 依次为逐次同品同量、再分首分过门与否、独立随机票据并重新定门。表内差为当前臂减所列基准。

[budget.py](budget.py) 依次读 D68d1、D68c-audit、D69c-audit 的固定与强制全读日志。schedule_timing.csv 中 first 表示层号，first_ms 为对应单层均时，room_* 为打平某固定路径时一次续查最多可新增的毫秒数。mixed 为直接拼接，stress 和 proxy_* 为逐次追加不同毫秒开销的推算。prior1 只重加权全批正负例。

[contract.py](contract.py) 实现 D68 的一至两级不可逆折叠。它沿用 D69 的服务接口，前两项返回 B11 展开和 B3，其余为紧凑序列、各次折叠的存档及逆排用索引。tail 只在首个 CUDA graph 已执行且未被下个请求覆盖时可续算。[schedule_live.py](schedule_live.py) 现场建库和测量，父项前四个沿用 D68c 的顺序，实际包括 D68a 第 0 组、D43a 第 0 组、672 原生成组、D62a 第 0 组。switch、constant、anchor、wide 分别为 294→98、常 294、常 392、392→98。map 和 map10 表示 11+12 与 10+11 两层距离图平均。

[schedule_audit.py](schedule_audit.py) 验证逐项交付和计算量，独立核动作打乱、真实建库和定门分、逐件动作及 SHA-256 对应的实际像素表。[anchors.py](anchors.py) 在此复核后读 D68d1 和 D69a，计算相邻固定路径的 R30 差值。supports.csv 与 contrasts.csv 导出时带 schedule_live_ 前缀。observed 为现场门槛，first_bank 为首库的 R30 积分，bank_shift 为首库期望减全部八库期望，threshold_shift 为现场减首库期望。*_pos 为八库中差值为正的库数。
