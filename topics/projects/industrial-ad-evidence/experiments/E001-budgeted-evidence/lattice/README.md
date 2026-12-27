# DINO59 · 末层采样密度

[设计分树](../results/lattice/TREE.md) · [报告](../results/lattice/REPORT.md) · [各 Run 完整命令](../results/lattice/runs.md)

从 [E001](../README.md) 目录用 `./run` 调度，执行模型为锁定的 DINOv2-S/14。每次只加载六品开发、G02 和授权的训练正常资料。复核已完成 Run 以相应收据中的源码快照、父项和清单为准。

- [phase.py](phase.py) 取 D37e 原生、均值压缩和 D54a2 首组。沿用原场，按候选限制重选两峰，接原网格邻域中位超额重心。逐件复核旧场、原峰位以及未删候选时的 D54a2 重心。输出相位、均值、差值。相位编号为 7 倍删去的行余数加上删去的列余数，−1 代表不删。
- [keys.py](keys.py) 前两父为 D59a 与当前 D37e 档。分别执行 `native` 和 `compressed`。末层完整点积后先按坐标模 7 的余数组合取最大值，再在允许的 36 组上取最大。这个分解保留相似度值，不需要重算 49 次键查询。原八参考的全场回归，末层删参考的定位邻域只用当前允许的键。仓外保存逐件分数、候选、邻域、按双峰对去重的 B3 向量及索引。
- [keyscore.py](keyscore.py) 对应上述各自一父。以两种无训练定位和 VH 重算 T16，保存按相位和定位方式分组的逐件结果。[keyjoin.py](keyjoin.py) 取两批汇合。每件先平均 49 相位，再按品及类别配对抽样。每个相位是全体共用的固定选择。
- [filter.py](filter.py) 按 `native`、`mean`、`phase` 分 Run。父项为 D59b 汇合、D29 正常池、D43a 首组、D53a 原生 672、D59b 末层计算两批。最后一项 `phase` 指层内保留固定奇偶相位的代表向量，与末层删行删列的 49 相位不同。预滤为 1024→672→784 的 PIL 双三次。与 1024→784 相比同时改变采样次数、舍入和纹理。
- [filterscore.py](filterscore.py) 输入当次 GPU Run 和 D53c-events。三种门槛沿用 [D53c 配对](../nativerange/events.py)，位置统一用各品对应的留一品 VH 头。原生 672 复用 D53a。输出 `*.items` 的轴为末层相位、门槛、开发件、统计量，`*.points` 为末层相位、开发件、双中心。[filterjoin.py](filterjoin.py) 按完整、均值、层内相位三份归并。
- 完成后用 `python3 -B -m lattice.export` 按 [index.txt](../results/lattice/index.txt) 验证代码与产物散列，导出汇总，原始结果只放仓外。

## 字段与符号

`heads.csv` 的 `contrast` 是当前方案，`contrasts.csv` 的 `contrast` 是相对差。后缀 `-full` 减去该编码的未删位版本，`-anchor` 减原生 672，`-native` 减同删位的完整 784。`joint-shift` 指两侧同步减去两侧错相位。`interaction` 为同步减去只删查询和只删参考，再加未删。正值说明左侧该项更高，误报以更低为优。含 `_lo` 和 `_hi` 的字段是按品、正常、微小及其他异常分层重抽同件后的 2.5% 与 97.5% 分位，`_min` 和 `_max` 是相位范围。`positive` 和 `negative` 在差值表中按产品过半净差的符号计数。

`half` 是微小件报警且覆盖至少一半标注的件数，`pure` 为撤掉报警门的过半件数，`cover` 是未报按零的 213 件平均覆盖率，`micro` 是微小报警数，`tp` 是全异常报警数，`fp` 是正常误报数。`m14` 和 `m14_half` 是开发正常抽 14 件最大分时按品等权的微小报警和过半比例。首峰和双峰格内命中 `first_patch`、`any_patch` 不要求报警。不同网格的格面积不同，不能用它们替代相同 2,048 像素交付的主指标。

D59c 的 `raw` 指原图，`both` 指两次采样后按现图择位，`fixed` 指两次采样后只沿用原图 B3 排名。`query_fixed` 和 `support_fixed` 表示只在对应一侧沿用原图排名。层内所有受试 784 压缩路线都保留 392 格。`layer=joint` 另在末层对两侧同步删位。`common_half + left_half - right_half` 是该末层条件下原图减当前模式的过半差。差值表的 `resample` 则是两次采样减直接采样。`rgb` 固定两侧排名，`select_query` 与 `select_support` 各只解除一侧固定，`select_both` 同时解除两侧，`interaction` 是解除两侧后的额外变化。带 `-thin` 后缀为末层删位减完整，`phaseXresample` 是层内相位与均值对二次采样的反应差。

[交叉复核](crosscheck.py) 逐产品比较 D43b 的图像判定和纯定位，并核原生、均值在全格与同步删位下和 D59b 对应头逐件同值。预滤的逐品汇总只导出原图、固定选择区、两侧重选和主要差值。完整字段见归档 Run。D59a 的 `near_new` 记录重选后图分反而升高的微小工件。

## D59d

[pattern.py](pattern.py) 以 D59a 为首父，沿用相同的图分和位置算法。模板 `axis` 回归原整行列，`stagger`、`mirror` 为交错删位的两个方向，`balanced` 取两者均值，`random` 为每块固定删 13 点再作 49 个共同循环位移。`balanced` 的最小和最大值按位移先取两个方向均值。所有模板的允许竞争位置留在 Run 的 `masks.npz`，逐件位置留在各品存档。差值按当前模板减 `baseline`，重抽前先平均每件的所有相位。
