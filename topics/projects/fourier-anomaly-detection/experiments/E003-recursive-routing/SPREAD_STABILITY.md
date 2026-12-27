# D65 · 正常支持分数的尺度与单张删除敏感性

Tier 2 静态实现，执行未验证。[预设](records/D65.md) · [代码](spread_stability.py) · [合成测试](test_spread_stability.py) · [D54 单删](DROP_REFERENCE.md) · [G60 等价变换](AFFINE_GATE.md)

## 可复用接口

`spread(values, pair)` 和 `cut(values, pair)` 接受有限 FP64 NumPy 数组，最后一轴是同产品的 n 个支持查询分数，n 至少为 2。前面的轴独立计算，返回保留前面各轴的数组，一维输入返回标量。pair 取 Python 布尔值。

- False 使用 median(|Fᵢ−median(F)|)。
- True 使用 median(|Fᵢ−Fⱼ|, i<j)/√2。供体身份各异而分数相同的零差仍计入。偶数项沿用 NumPy 中间两数平均。32 张支持有 496 对，12 张有 66 对。
- 两者的 cut 都是 median(F)+1.255×1.4826×spread。末端没有尺度下限，不移动阈值或调节系数。门使用 F≥cut。常数分数时所有样本等于门限，均判高。
- 对同分布独立高斯变量，差值的标准差为原变量的 √2 倍，此因子使两种总体尺度同量。真实支持留一查询共用参考，成对差也共享端点，不具备相互独立的样本解释。有限样本没有相同母分派率或相同统计稳定性的保证。

[affine_gate.pools](affine_gate.py) 的 r60_rpb 在 merger 距离上按 8、16、24 顺序累加各层乘以支持 MAD 比 s₀/sᵢ 的距离。F 为 5 倍最大值加 11 倍次大值再加 576 格均值。r60_uen 各层同权，F 为最大和次大各乘 8 后相加。两者均先在同格合成。使用原 G60 逐层 FP64 加法和权重，查询批量用分区取前两数，按原浮点顺序汇总。

## 删除对照

冻结产品所有 n 个支持查询。每次只在三个中层同时删同一张正常参考，原始 merger、LF、UB 不改。原供体当查询时仍排除自身整图，可用 n−1 张中层参考，其余查询可用 n−2 张。每次按原方法重估层比及两种末端尺度。每个背景和尺度的未删门分别作自己的母版本。

- Q0WN 保持 A、校准的逐层距离原样，只换删除后的拟合，含相应层比与末端截断。uen 不读取层比，故此条件的查询分数 F 固定。
- Q1WN 查询也从中层检索库删除同一供体，使用与 Q0WN 相同的新拟合。按每个供体、同一张图分别比较 MAD 和成对尺度相对各自母门的翻转，另看两母门先前是否一致。
- 每个背景、尺度、条件与供体均单独用独立正常校准读出定产品报警线，另固定该背景和尺度自己未删时的线。报警严格大于阈值。门限和 LM 报警阈是两个不同量。仅从同图 R01 真实 LF、UB 中选已验证动作。没有新增语言模型输入、质量样本或测速主张。

## 验收与输出

`config()` 返回 study.py 的 CPU analysis 配置。父级 R01、G06、D09、Q09、D54、G17、G60。核对 D54 的支持图、原始和单删拟合签名，并由其原有计算重建四角 20,256 条 effects。对 rpb+mad 的 Q0WN、Q1WN 再逐图复核 D54 的 fit、both 及对应分组的阈值、救丢。核对两背景原始 MAD 门与 G60 的支持统计、未删查询分数、截断、分派、动作、实际读出与图签名。每产品第一张 A 和校准图逐供体直接重算两背景新查询分数。

| 文件 | 读取方式 |
|---|---|
| cuts.csv | 每供体和每种背景、尺度的原截断、新截断、有符号变化、绝对变化及归一化的绝对变化。common_mad 只取对应背景未删时的 MAD，供两种尺度共用。parent_support_high 与 support_high 只用于拟合诊断。 |
| effects.csv | 每产品、供体、背景、尺度、分母和删除条件的变化。parent_high、high 为未删与单删的高侧图数。changed、up、down 相对各自未删门。set_changed 与 score_changed 分开计数。threshold 与 parent_threshold 是 LM 报警线。fixed_ 按原线，其他报警列按新线。rescued、lost 数改对、改错，正常图少报警为改对。threshold_only 为固定原线未翻转但重校准后翻转，threshold_reversed 反向。 |
| overlap.csv | 逐供体的 gate、fixed 和 alarm 三事件。mad_parent、pair_parent 为对应母事件的阳性数。parent_disagree 数两母不同的图。mad_only、pair_only、both、neither 互斥，分别为仅 MAD 翻转、仅成对尺度翻转、都翻转、都未翻转。same_parent_* 仅在母事件相同的图中计翻转。 |
| products.csv | 按 kind 对应前三张表，在产品内汇总。images、groups 和母事件计数只取一次。其他翻转数按供体×图加总，分母是 donor_images。zero_* 为无该变化的供体数。阈值变化量按原始 MAD 归一后逐供体求均值、中位数与最大值。 |
| summary.json、audit.json | 历史核验范围、公式系数、输入凭据和输出哈希。 |

size 包含 A、normal、anomaly、tiny、other、calibration 和 combined。combined 合并 A 与校准，仅用于判定整个观测范围有无变动，不能作为质量指标。空分母不当成零变化。母事件相同的原图分母为 images−parent_disagree，跨供体时再乘 n。假如稳定性改进仅来自几乎所有图都走同一侧，需结合未删门高侧比例和两母一致子集的变化解释。

预算为 CPU 4 核、目标约 4 分钟、内存 4 GB、输出预留 1 GB。每产品单独拟合，查询时两种门共享一次单删距离重建，保留布尔分派和 D54 所需的紧凑核验量。资源与执行时间未测。
