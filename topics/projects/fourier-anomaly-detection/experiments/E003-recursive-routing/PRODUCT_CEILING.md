# D135　整产品切换读出的事后上界

[统计核](product_ceiling.py)只问一个问题。若已知道开发 A 的答案，哪些产品可以全部改用 R69 的双峰原分读出，最多能有多少图跳过选格和语言模型？枚举按库独立进行。一个产品的正常、微小和其他异常图必须一起改，不能根据单图标签、分支、时延或是否在测速样本中分别选择。

## 输入与核验范围

`analyze(rows, stop=lambda: None)` 接受每库每产品唯一一行。dataset、product 为非空字符串，其余以下字段均为非负整数。

- positive、normal、tiny 是该产品 A 的总异常、正常、微小异常图数，tiny 包含在 positive 内。timed 是 A 中进入配对测速的**图数**，同图正反两遍只数一次。
- r 是原 R69 语言读出，x 是同一路径的 pool69 双峰分数，p 是 P61。每个前缀配 `_tp`、`_tiny_tp`、`_fp` 表示该产品使用各自独立正常校准阈值后的实际报警数。p 只提供参照。
- 核内检查产品标识不重复、计数类型、范围和微小与其他异常分子的嵌套。调用者核验产品完整性、同图来源、报警阈值、逐图转移、测速名单和真实成本边界。仅凭三项分子不能复原同图救丢。

## 精确枚举和三种约束

按产品名的 Python 字符串升序编号，首项对应 bit 0。库内有 m 个产品就遍历全部 2^m 个整数掩码，含全 r 和全 x。每个置位产品采用 x，其余采用 r。对任一报警分子，组合计数为 r 总数加所选产品的 x−r 计数和。产品互斥，每个掩码唯一对应一套分派，所以枚举穷尽该限制下的结果。每个产品只用一种既定读出，其独立正常校准阈值不需要跨产品混合重拟。

令 P、T、N 为库内 positive、tiny、normal 总数。三种规则分别计算。

- **guard** 对 r 和 p 同时守线。全异常 TP 至少为 `max(r_tp,p_tp) − (2P // 100)`，微小 TP 至少为 `max(r_tiny_tp,p_tiny_tp) − (2T // 100)`，FP 至多为 `min(r_fp,p_fp) + (N // 100)`。各整数容差独立向下取整，等号可过。三项不可相加、互换、按产品分别取整或用另一库补偿。
- **exact** 三项库内总数各自不劣于 r，允许跨产品抵消。
- **local** 每个置位产品三项分别不劣于自身 r。它蕴含 exact。两者均不额外检查 p，故未必满足 guard。

每个子集的 saved_A 是所选产品 positive 与 normal 数之和，saved_timed 是其中 timed 之和。只对可行集合做以下三个独立最大化。max_A 首先最大化 saved_A，max_timed 首先最大化 saved_timed，max_A_quarter 要求 `4 × saved_timed ≥ timed` 后再最大化 saved_A。并列先选另一省量较大者，再依次选微小 TP 多、全异常 TP 多、FP 少、掩码整数小者。两个目标可能对应不同子集，报告时应保留同一行的省量、质量和见证。

## 输出

`TABLES` 中四表按 dataset、rule 分列。率与频率取 0 至 1 的比例，零分母留空。所有门槛和并列选择只用整数。

1. **summary** 给产品数 products、各分母、三臂原计数、组合通过线 min_tp/min_tiny_tp/max_fp（local 没有单一库级通过线）、全部 total、可行 feasible 及比例 fraction。quarter 是可行且覆盖测速图至少四分之一的集合数，half 要严格过半，使用 `2 × saved_timed > timed`。best_A_count 仅按第一目标 saved_A 最大取全部并列集合。
2. **witness** 每个 objective 一行。names 为排序后的 JSON 数组字符串，mask 是整数，k 为置位数。给 saved_A、saved_timed、各自的 `_fraction`，以及 tp、tiny_tp、fp、recall、tiny_recall 和 fpr。max_A_quarter 的 total 与 feasible 先限于满足四分之一条件的集合。无可行解时见证各项为空。可行的空集有 mask=0、names=`[]` 和零省量。若库内 timed 为零，quarter、half 及条件目标的计数和见证均留空。
3. **by_k** 按所选产品数 k（含 0）列组合数 total、feasible、fraction、quarter、half。分母为 m 选 k。各 k 的计数可加回 summary。
4. **frequency** 每产品给 bit 位次、可行集中出现次数 included 与 frequency，以及所有并列最大 saved_A 集中的 best_A_included 与 best_A_frequency。分母分别是 feasible 和 best_A_count。出现频率按满足要求的子集等计，仅描述组合空间。

这是使用已知标签和固定测速构成的开发集诊断。即使有可行组合，也不能由此确定新产品动作、预测未见收益或替代另行隔离的选择器。省量只计可跳过相应阶段的图数，仍需产生双峰原分。它不能换算为端到端时延、分位数或实测提速。可行性仅检查既定三项计数，没有区间、同图无损或其他系统资格保证。

[合成测试](test_product_ceiling.py) 另以组合枚举、整产品直接选臂和有理数率差核对，并覆盖独立最优、容差与覆盖边界、并列、补偿、缺分母、不可行和中断。Tier 3 与来源复核等合并的 8 项测试通过。记录见 `$R/logs/tail-135-02.log` 和[收尾复核](records/CLOSE-REVIEW.md)。
