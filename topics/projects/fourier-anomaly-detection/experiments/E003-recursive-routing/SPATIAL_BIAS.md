# D89 原始选格的空间分布与贪心轨迹

Tier 2 静态实现。调用 `spatial_bias.config()` 生成 study.py 所需配置。决策记录为 [D89](records/D89.md)。本模块无训练、调参、重新路由或新前向，仅读取已验收的 A 与独立正常校准预测、清单及对应评分表。

## 可检验的问题

D81 的角度差来自正常支持图整图留一。这里检查 LF 在另一批实际查询中是否也更常换掉顶部两行。两批查询不同，不能逐格建立角度差与换格的因果关系。D81 的 origin 对应 R74 vote_quota 的支持选行规则。其 reverse 和互补混合臂没有在本分析重放。其他干预用于观察区域差异是否普遍出现，不能把各臂都视为同一种角度扰动。

父为 R19 的 c18_p_j，各臂同一去均值门，H 使用 j12_joint。低侧用以下实际记录，每臂都同父配对。

| 来源 | 保留的低侧对照 |
| --- | --- |
| R27 | r27_full1、r27_zero |
| R71 | r71_direction |
| R74 | r74_vote、r74_random、r74_vote_quota、r74_random_quota |
| R79 | r79_mixed8、r79_raw8、r79_mixed4 |
| R46 | r46_raw_only，直接使用残差距离，同时去掉异常权重与覆盖 |

## 核验边界

- 通过 study.info 和 study.path_for 核对登记、收据、源预测文件和 S27、S71、S74、S79、S46 的评分来源。每臂清单与角色完全对齐，拒绝外来、缺失、重复 ID 或错误来源。R19 的图像与查询签名、四场和 Gram 哈希、门信号与动作均配对核对。R27、R71、R74、R79 另从 R19 轨迹重算 original_sha，R46 核对父名和实际设置。
- 原始 24×24 坐标按 24r+c 编号。worker 的 order 是真实贪心顺序，selected 是其去重升序版本，也是交给 LM 的原号顺序。两者都核满 192 格。掩码格数、命中及覆盖按清单重建。同集时核对位置哈希、YES/NO、分数和掩码证据。H 同时要求选集和顺序不动。
- 先在产品全体校准图上按臂重算升序第 n−⌊n/20⌋ 个分数，用严格大于判警，再按 L/H 拆分。one_side.verify 同时核产品与分库的 A 三端点、双向翻转及固定父阈差。校准表的报警是同批拟合内统计，不能解释为独立误报率。

## 输出

`dataset, product, role, size, candidate, reference` 定义分组。product=ALL 汇总本库，size=all 合并本角色尺度。A 另列 normal、tiny、other。产品级空间表合并尺度，产品级报警表仍保留尺度。表按图计，groups 为出现的原始组数。分层可能共享组，不能简单累加 groups。空层和零次事件省略。

### axes.csv

仅 L。行和列 index 从 0 到 23。band 的 top2、bottom2 为第 0–1 与 22–23 行，left2、right2 为对称列。每带每图 48 格。带、行、列是同一网格的不同汇总，不能跨种类相加。

- `ref_selected, selected` 为父臂与候选选中数。先比两带 `changed/cells`，changed 是 removed 与 added 之和。再分开比 `removed/ref_selected` 与 `added/available`，available 为父臂原未选格数。分母为零时该比值无定义。若换格差只与基准入选机会同向，应限制对位置敏感性的归因。
- `ref_first/images` 为父臂首格落在该区域的比例，和该区父臂全部选格份额 `ref_selected/(192×images)` 对照，同时逐产品看方向。父臂统计在不同对照中重复，不能叠加。first 为候选首格。
- `ref_div, div` 计首次分歧两侧各自选中的格。ref_div_removed 和 div_added 仅计该格最终也不在对方集合。ref_exit、exit 为两侧各自最早离开对方最终集合的格。mask、ref_hit、hit、removed_hit、added_hit 按缺陷格计，原始面积加权覆盖另见 flows。

### paths.csv

仅 L。event 取 ref_div、div、ref_exit、exit，step 从 1 到 192，region 取 top2、bottom2、middle。前两项共享首次顺序不等的步数，各记录自己当步的位置。后两项分别沿自己的真实轨迹寻找首个不属于对方终集的格，步数可以不同。同序无事件，纯换序只有前两项。每一事件类型独立计图，不能把各事件的 images 相加当作独立样本。

- 设首分歧 d，两侧退出步 u、v。lag_sum 累加 min(u,v)−d，分母为 set_change。immediate 是有换格且延迟为零的图数，immediate_displaced 为这些图最终换出的格数之和。displaced 始终为父臂终集单向换出数，每图至多 192。
- 按首次分歧所在区域分别比较立即退出比例、延迟和最终换出数。on_mask 计事件格落入缺陷的图次。rescued、lost 及其 fixed 版本为同一事件组的整图报警变化。路径只描述已发生的差异，不能证明先分歧的格造成后续放大。

### flows.csv、thresholds.csv

flows 按 L/H 列出父阈下的原报警 ref_alarm、候选沿用父阈的 fixed_alarm、各臂重校准的 alarm。rescued/lost 相对父臂，fixed 前缀沿用父阈，threshold 前缀从候选固定阈到候选重校准。异常以检出为正确，正常以不报警为正确。H 的报警改变只能来自产品阈值。ref_coverage_sum 和 coverage_sum 为逐图掩码面积覆盖比例之和，分母为 masks。无掩码时不定义覆盖率。

zone=all 为完整分支，L 另按最终集合对称差落入上下带与否分成 top_only、bottom_only、both、neither，其他行可以同时变化。neither 含终集未动与只换中部格。分组属于事后描述，不构成随机干预。thresholds 保留各产品阈值、同分、报警及分支计数。

summary.json 保存检查数、表行数及分库上下带摘要。audit.json 保存输入登记、收据、清单和本次输出指纹。预留 300 MB，按来源逐批加载，不输出逐图轨迹。

## 合成检查

`python -B -m unittest test_spatial_bias` 为 **unverified**。合成测试含行列与位图独立对照、先换序后换格、两侧退出不同步、固定父阈救回被重校准抵消、H 同分换警、身份或门证据漂移。
