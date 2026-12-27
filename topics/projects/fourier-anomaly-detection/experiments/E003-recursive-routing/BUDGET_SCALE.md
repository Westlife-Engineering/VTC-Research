# D125　以产品内高侧正常均移解释 H 短的变化

Tier 2 静态实现，未运行。[事后预设及反例](records/D125.md) 承认已看过 [S109](results/S109/pairs.csv) 与 [D124](results/D124/compact.csv)。本轮只问既有前向的分数能否由一个刚性平移近似解释。合成格不能进入系统选择。

## 四角与估计

[budget_scale.evaluate](budget_scale.py) 接受与 [D109j](BUDGET_VALUE.md) 相同的内存行。用原 R69 的 L/H 分派。Y 是 192 行的实际 Yes 减 No，Z 在 H 为同动作前 72 行的实际分差，在 L 仍为 Y。独立正常校准中只用同一产品 H 图的成对 Z−Y，按图取算术平均 Δ。I 取原 H 指示。A 与正常校准都用当次同一产品的同一 Δ。

| 名称 | 原分与变换 |
|---|---|
| parent | Y |
| shift | Y + IΔ |
| centered | Z − IΔ |
| actual | Z |

在每个产品内，校准 H 对 Δ 与混合阈都有影响。留出单张或单个实物组来计算其专属偏移会改变 H 内的校准排序。本轮联合拟合一个平移和一个阈，不把校准图当验证图。若 H 校准为空，记录估计缺失，算法回退到 Δ=0。这时 shift 等于 parent，centered 等于 actual，四格不能据此识别机制。

**精确比较。** 将每个已记录的二进制原分用 `as_integer_ratio()` 转成有理数。分母都是二的幂，产品内取其中最大者 U 作共同单位，任意原分等于整数 x 除以 U。对当前校准重抽，设 H 的总重数为 n，H 的整数差加权和为 S。分母统一为 U × max(n,1)。比较键为 max(n,1) × x，按格对 H 加 S 或减 S。变换对同支斜率为一，严格保留同支顺序与同分。跨支恰好相等也保留。整数绝对值上界取最大整数原分绝对值乘三倍最大校准图数，可能超 int64 时改用 Python 整数。排序、平局和严格超阈都直接比较整数。显示的 Δ 和阈值才转回浮点，不能用展示值重新判同分。

**共同抽样。** [paired.py](paired.py) 的两路独立随机流按产品和组标签组成分层，A 与校准各整组抽 2,000 次，seed 42，同抽内各角共用权重，每次重算 Δ、四个混合阈和全部任务率。每个角在该产品全部独立正常校准图中取第 n−⌊n/20⌋ 小，此处 n 是 L 和 H 合计图数，严格大于才报警。以 96 抽为内存分块。报告配对差的 2.5%、97.5% 分位与有效次数，仅反映当前开发材料的抽样波动。

## 表与读法

- **rank.csv** 分库、全异常或微小对正常、total/LL/LH/HL/HH。每产品先以该格双倍胜分除以两倍产品总图对数，再对合资格产品等权，乘 100。先异常支，后正常支。胜分含一半平局。每抽按整数键排序，以并列块两端正常重数的前缀和求双倍胜分。使用 [D124 的宏贡献](BUDGET_RANK.md)，不能解释为 HH 内部的条件 AUROC。LL 四角相同，HH 中 shift 与 parent 相同，centered 与 actual 相同。这是代数核验。总量接近仍可能来自跨支一增一减。
- **task.csv** 分库、policy=own 各自重定阈或 fixed 共享当次父阈、branch=all/L/H，每项以该支的该类图数为分母。微小与全异常报召回，正常报误报率。绝对计数见 `*_alarms`。`*_rescued` 和 `*_lost` 都是相对 parent 的错转对与对转错，正常的救回指误报消失。`shift_same_rescued/lost` 表示与实际变化同图同方向的次数，`centered_same_rescued/lost` 表示扣除后仍在的次数。`actual_shift_disagree` 是两角报警不一致的总数。L 原分固定，仅能通过阈变化改判。
- 两表中四角为绝对值。变化用百分点，`actual_delta`、`shift_delta` 和 `centered_delta` 分别减 parent。`residual` 是 actual 减 shift，`interaction` 是 residual 减 centered_delta。交互可来自排序或判警的非线性，不代表单图两因素协同。主结果含回退，`missing_h` 是原样本缺 H 校准的产品数，`empty_draws` 是库内任一产品缺 H 的抽数。`supported_*` 仅给所有产品均有 H 的抽次上三种合成相关差的区间与有效数，原样本有缺项时留空。不能把有效抽少的结果当稳健。
- **fits.csv** 各产品 H 的校准图数与组数、空抽数、Δ 和区间、四角混合阈和与父阈的差。`delta` 仅在有支持时估计，`applied_delta` 为含回退的执行值。`cut_residual` 取实际阈减纯移阈。仅 H 正常的第 95 百分位变动减 Δ 为 `h95_excess`，少于 20 张时它依赖最大值。两实测角的 ties 指产品全部校准图恰等于对应阈的个数。
- **flows.csv** 按产品、原分支、normal/tiny/other、阈策略及四位报警码计 A 图数。bits 按字符串读取，顺序 parent、shift、centered、actual，1 表报警。固定父阈下 L 只允许 0000 或 1111。
- **leave_product.csv** 为每次删一产品的贡献或各自重定阈下全体任务差。保留分母口径，用精确有理数判断严格异号和变零。没有剩余支持时留空。逐图、逐抽信息不导出。

## 登记、核回与测试

采用 `budget_scale.config(name="D125")`，父 R01、R69、R109、S109、D109j、D124，预留 100 MB。[study.py](study.py) 验收来源及回执。复用 [D109j 输入](budget_effects.py)，核 D124 样本与父链，核回 S109 两实测角的原阈和任务读出、双向得失、两种阈的配对差及区间。核 D124 两个尺度全部格子的实测宏贡献与差区间。逐抽与 paired 原阈和实测 AUROC 核对。表间浮点汇总核对容差 1e−10，不用于原分比较。`summary.json` 留运行端，登记后导出五表与 source.json。

[合成测试](test_budget_scale.py) 用 Fraction 显式重复原图，逐格枚举胜负，含非二进制均移、极小浮点、重复组、无支持、同分、固定线与重校准异向机制，以及对 S109 与 D124 核验路径的回归。以下命令均为 unverified，仅供已有调度、锁与时间规则下执行。

```bash
"$PY" -B -m unittest test_budget_scale
"$PY" -B study.py configs/D125.json
"$PY" -B budget_scale.py export D125
```
