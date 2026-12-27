# DINO63 · 代表位置与层内空隙

[研究分树](../results/represent/TREE.md) · [报告](../results/represent/REPORT.md) · [命令与收据](../results/represent/runs.md)

从 [E001](../README.md) 目录使用 `./run`。工作集仅限六品现有训练正常、开发及 G02。所有运行用相同 D29 训练正常清单及 S/14 版本，复核时遵循收据中的父项顺序与源码快照。

- [geometry.py](geometry.py) 以 D59d、D43a 首组、D29 正常池、D43b 首组为父。D43a 第 3 块的原始排序给查询保留格，参考取各自排除自身的实际保留位置。核均值与奇偶模板的参考保留格相同。先计 56² 个活跃点阵上的空间邻接与空隙，再看分数。
- [dense.py](dense.py) 输入几何 Run 及参数 `98` 或 `392`。只在同一图内共享前 3 块的实际计算，覆盖当前图的优先级和代表相位。每个模板每个相位各自编码参考和查询，按需读取同相库与同一模板另一相位的参考库。计算完整距离，重建全部末层位置。原版第 0 相位回归 D43a。
- [score.py](score.py) 输入对应密算 Run。均值参照取自 D43a 同一额度。用留品 VH、原远距交付、T16、R30 和 R30c。按每条路径保存证据及配对翻转。第 0 相位另存稠密真值供服务复验。[join.py](join.py) 输入 98 与 392 评分 Run，合并每个工件四个相位下的事件概率，再按品、正常、微小及其他异常做配对重抽。每个相位均使用独立拟合的设置。
- [live.py](live.py) 接两批评分 Run，固定各档、各模板的第 0 相位，用 [D37 服务](../reexpand/service.py) 在线构建完整参考与拟合。实时计算 B3 择格、折叠、恢复、查询双峰和位移，阳性返回有序像素。[audit.py](audit.py) 以服务和汇合为父，逐请求核真值、计算量与设备，独立构造复核像素，并核全体 T16 统计。
- 在 E001 执行 `python3 -B -m represent.export` 校验 [索引](../results/represent/index.txt) 中的 Run 收据、源码及产物，仅导出汇总 CSV，逐件证据留在仓外。

## 字段和解释

- `parity`、`same`、`cross`、`latin`、`random`、`mean` 分别为原奇偶、同角、交换行列的奇偶、拉丁、随机和均值。小格内四个位置按行编号 0–3。模板与 0、1、2、3 逐格异或，生成四种全局变换。`paired` 对查询和参考使用相同变换，`opposite` 在建库时将变换再异或 3。均值没有相位。
- `averages.csv` 中的图像指标是每条路线自己的结果。`common_half + left_half - right_half` 按原参照减当前路径计算。匹配时参照是相同全局相位的原奇偶，均值参照是原奇偶相位 0。错配时参照是相同模板的同相匹配。各项 `*_up`、`*_down` 也按当前路径切回参照的方向计算。`first_moved` 和 `second_moved` 按原双峰格序号判断。
- `contrasts.csv` 和 `products.csv` 的符号为当前路径减所列参照。`parity` 指四相平均相对原奇偶四相平均，`parity0` 为单次相位 0 相对原奇偶 0，`mean` 为相对同档均值。`quota_interaction` 为 392 档与 98 档上相对原奇偶的变化之差。`mismatch_interaction` 为相对原奇偶的错配效应差。正值表示事件增加，误报增加是不利方向。
- `micro`、`fp`、`tp` 分别按 213 微小异常、231 正常、275 全异常计数。`half` 为报警且交付区域覆盖至少一半微小标注的件数，`pure` 取消报警要求，`cover` 为 213 微小件的平均覆盖率，未报警记零。`m14` 和 `m14_half` 以开发正常抽 14 件的最高值计算产品等权的微小报警率和过半率，用于比较排序。G02 只核另一个异常视角的分数，不充当正常件。

## 事后稳定性

[stability.py](stability.py) 输入 98 和 392 两档的评分 Run、D43a 首组。稠密未压缩第 11 块双峰所在粗格的 B3 排名只用于分层。交叉门槛用每条路线自身 T16 均值、总体标准差归一化。就实际报警翻转，在两种替换顺序下各把一票投给改变判定的那一步，分数和门槛各自的票取均值。这是依赖所选尺度的记账。记录每件一条的四相配对均值到仓外 observed.npz。

- [retention.csv](../results/represent/retention.csv) 中 first、second、both、neither 为原生双峰所在的粗格进入保留集的件数。first98、mid、tail 按原生首峰所在粗格的 B3 降序名次分为 1–98、99–392、393–784。both98 和 neither392 分别为两峰均进前 98 和均未进前 392，另行分层，与上述人群有重叠。
- [stability.csv](../results/represent/stability.csv) 按组给事件数，先在工件内平均相位对。within 比较同模板四相的六种无序配对，vs_parity 比较同相的原奇偶和当前模板。first、pair 为首峰格变化、无序双峰集合变化，outside、between、inside 依次为首峰变动的两端均在保留区外、一内一外、均在保留区内。raw_first、kept_first 是两端分别为原生首峰和进入保留区的平均件数。raw_flip 只一端与原生首峰重合，raw_vs_new 另要求另一端也非原生次峰。
- flips、pure、half 为报警、纯位置过半、报警且过半的双向翻转数。half = both + only，分两侧都报警和只有一侧报警。flips = score + threshold，对应标准分和门槛归因。first_static_flip、pair_static_flip 是首峰不动或双峰集合不变却报警翻转，half_static、common_static 为集合不变时的 half、both。score_gap 和 gate_gap 为标准分和门槛绝对差总和。delta_* 为后者减前者的有符号变化，within 固定小相位在前，仅供复核。所有模板路径只用匹配参考。
- [shifts.csv](../results/represent/shifts.csv) 各项为 392 相对 98 的事件数差。区间是按品和类别配对重抽的 2.5%、97.5% 分位，组内人数随重抽而变。

[factor.py](factor.py) 以两档评分、D43a 原八和 D63c 为父。每个模板分别取相位 0 与 3、1 与 2 两个方阵，各自比较平行边与对角，在方阵内部作方差分解，再平均方阵。原始边证据另存在仓外 squares.npz。固定一侧指模板相位及内容，报警门槛跟随各路径完全重拟合。

- [edges.csv](../results/represent/edges.csv) 沿用稳定性字段。query、reference 各为只改变该侧的两条平行边均值，matched、opposite 为匹配和错配条件下两侧一起变化。
- [factorial.csv](../results/represent/factorial.csv) 的 difference 为只改查询减只改参考的翻转件数。var_q、var_r、var_i 为两种相位各占一半、查询与参考独立切换时的主效应和交互方差，total 为其和。均在给定正常抽样、工件、相位对后求方差，再对门槛和方阵平均、对工件求和。
- [anchor.csv](../results/represent/anchor.csv) 单查第 0 相位同角与原奇偶的 T16 正常翻转，gain 表示新增误报，loss 表示消除误报。分数与门槛按两种互换顺序各记一半。

## 查询与参考采用不同的编码方式

[asymmetric.py](asymmetric.py) 以 D43a 当前支持组为父，首组另接 D63a 的 98 格密算。M98、M392、全图和原奇偶四相共 7 条查询路径，每次将同一个查询结果分别查四套离线库，原奇偶另查各自原配库，共 32 组。每次从真实 RGB 按各自路径算出特征。每种库同一 8 张，每张 3,136 个 384 维单精度单位向量。A98 在四相各自展开并归一后逐参考、逐位置平均，再归一入库。

[change.py](change.py) 输入不对称建库的稠密 Run，原八时另接 D63a 两个评分 Run。重新拟合每条路径的 VH 标准化以及报警门槛，逐件核原配方案。原始查询与参考路径名为 m98、m392、full、p0–p3。p98 对四相的事件取等权平均，a98 只用于参考。self 均指和查询完全相同的编码器。分析按 506 个工件配对重抽并分品计算共同报警和单边报警。G02 与开发微小用同一套打分，不作误报估计。

- [banks.csv](../results/represent/banks.csv) 为每条配对本身的质量，配对项的方向沿用 D63a，原配减新库。
- [changes.csv](../results/represent/changes.csv) 和 [bybank.csv](../results/represent/bybank.csv) 为当前库减同一查询的原配。common 为两侧共同报警时过半件数差。new_only、original_only 为仅新库、仅原配报警且过半的件数。三者按 common + new_only − original_only 汇合。gain、loss 为实际过半增减件数。p98 报各相位收益的范围，其余路径的相位范围为空。

## 同一查询只在报警后换库

[second.py](second.py) 输入 D63e 评分和 D43b 原八。报警固定使用原配路线的逐件概率，交付取另一库在同一查询上的纯位置覆盖。因定位不依赖门槛候选，二者相乘即为共同条件下的事件概率。使用同一工件、同一选相后再平均。M196、P196（第 0 相位）和 M392 固定参照直接按 D43b 重算所列门槛，并以 M392 逐件回归。

- [second.csv](../results/represent/second.csv) 与 [second_products.csv](../results/represent/second_products.csv) 以 query 表示原配，bank 表示定位库。extra 为额外查库件数期望，lookups 含原先 506 次。gain、loss 为固定报警下的过半得失，delta 为增减之差。
- [vsfixed.csv](../results/represent/vsfixed.csv) 为当前组合减所示固定档，带 _baseline 后缀的是固定档本身。过半和报警的区间均为同件配对重抽。未测两库服务，不可代入其他常驻库和交付方式的时间。
