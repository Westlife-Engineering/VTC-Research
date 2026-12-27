# D124　按异常图和正常图的原分支拆解 AUROC

Tier 2 静态实现，未运行。问题和判据见[事后分析预设](records/D124.md)。只处理已验收的开发 A 读出。[R109](records/R109.md) 的压缩判据和 [D109j](BUDGET_VALUE.md) 的任务终点保留原结论。

## 输入与方向

[budget_rank.py](budget_rank.py) 的 `evaluate(items)` 接受 D109j 内存行，按 ID 排序，验证分区、实物组、产品、分支及两种预算下实际动作的原分。正式程序用 [budget_effects.inputs](budget_effects.py) 查验 R01 的 LF、UB 长读出，R69 的分派和实测长读出，R109 的两种实测短读出。沿用已验 S109 的轨迹、前缀和位置证据。每张图的 72 和 192 都使用对应动作自己的前向。未计算新分数或重新选格。

五个比较均为表中前者减后者，正值表示缩短后的排序更好。H、L 分层始终取 R69 原门，固定动作也相同。

| candidate | reference | 实际改变 |
|---|---|---|
| b109_H_short | r69_mad | 只截 H 的 UB，主项 |
| b109_L_short | r69_mad | 只截 L 的 LF |
| b109_short | r69_mad | 两支都截 |
| b109_L72 | X_RO_2_FO | 全部强制 LF，72 对 192 |
| b109_H72 | X_OO_8_FO | 全部强制 UB，72 对 192 |

## 分解与推断

每产品每个异常与每个正常组成图对。用未舍入的原始 Yes 减 No，定义胜分为异常分更高取 1，相同取 1/2，更低取 0。`kind=all` 包括全部异常，`tiny` 只把微小异常与同一批正常配对。每格首字母为异常分支，末字母为正常分支。`cell=total` 为全部图对。

设产品 p 的总对数为 N(p)，格 c 有 n(p,c) 对，候选和参考在该格的胜分总差为 d(p,c)。全体有正负例的产品集合为 P，有该格的为 P(c)。

- `point` 为宏 AUROC 贡献，在 P 内对 100 × d(p,c) / N(p) 取均值，单位百分点。`candidate_pp` 与 `reference_pp` 使用同一分母。`weight_pct` 为 100 × n(p,c) / N(p) 的均值。四格贡献相加为 total，权重相加为 100%。总对数非零但该格空时，贡献为零。
- `conditional_point` 为格内变化，在 P(c) 内对 100 × d(p,c) / n(p,c) 取均值。空格不进入这个均值。分母和产品范围都可能改变，四格条件值不能相加。即使有支持，权重均值乘条件均值通常也不等于贡献。
- `rank_XY` 为原样本图对数，X 为参考下的胜负，Y 为候选下的胜负。L、T、W 在这九列里指异常分更低、相同、更高。`rank_LW` 是严格改善，`rank_WL` 是严格恶化。`strict_pp` 用每产品这两类对数之差替代 d(p,c)，沿用贡献的产品权重，预设的净严格改善看该列大于零。`tie_pp` 是其余变化，含产生与打破并列，每次净值半分。两项之和为 point。九列与 pairs 都是直接加对数，不能把这些对视为独立观测或用总对数加权替代产品宏平均。
- `total_products/eligible/supported/sparse` 依次为全部产品数、可形成总对的产品数、有该格的产品数、该格有对但异常或正常仅一组的产品数。逐产品另列该格两边图数和组数。某侧样本不足时，即使权重很小也可能出现很大的条件变化。

固定 [paired.weights](paired.py) 的 A 子流和原分层，seed 42、2,000 抽。按组整抽，再在每个产品内以两图重数之积作对权，重新算各格分子和分母。每次按原标签组合分层，保留有正负例的产品资格，允许某些分支抽不到样本。条件分析固定原 P(c)，任一原支持产品在该抽失去该格则整抽条件值无效。列 `lo/hi/valid/incomplete/degenerate` 和对应 conditional 字段，区间用有效抽的 2.5%、97.5% 分位。有效次数少、完全退化或稀疏时先看支持，不能由区间判等效。校准数据只作输入一致性检查，排序不使用报警阈。区间不计入事后选择、跨产品外推或新校准的误报风险。

## 验收与表

1. `summary.json` 记录父收据、样本签名、核回与行数。原始分数和图对不会落盘。经 study 检查 S109 的 audit 和 D109j 的 summary 与本轮父收据及清单一致，校验 S109 的 paired 版本。逐产品、分支和类别核回 D109j 的 A 图数、组数。
2. `compact.csv`、`products.csv` 分别为分库宏结果和逐产品结果。每个产品按 [paired.auc](paired.py) 重建各臂总量及四格胜分，并用原样本显式枚举复核。逐抽验证四格分母与双倍胜分和、未干预分支恒等、恒长短与固定动作在对应分支内恒等。全异常 total 对 S109 的原始 JSON 核双方点值、五对点差、上下界、有效抽数以及删产品点值，数值容差为 1e−10 点。微小 AUROC 是新增诊断。
3. `leave_product.csv` 列每次去掉同一产品后的贡献点值、反向和变零。用原始整数胜分的有理数判断正负。这里 `supported_before` 为删除前总对非空的产品数。compact 列 `drop_min/drop_max/drop_valid/reversed_products`。没有剩余合资格产品时留空。核「删除后始终为正」需有全部删除结果且 drop_min 大于零。
4. `budget_rank.config(name="D124")` 生成 [study.py](study.py) 的登记配置。分析和导出经既有调度、时间与锁规则执行，导出从已登记收据读取三表，并以 source.json 记录哈希。以下命令均为 unverified。

```bash
"$PY" -B -m unittest test_budget_rank
"$PY" -B study.py configs/D124.json
"$PY" -B budget_rank.py export D124
```

[合成测试](test_budget_rank.py) 包括纯分支平移、同分及相邻浮点、固定动作反例、不同图对数的产品等权、空格、删产品反号、共享组逐图展开，以及 paired 与 D109j 的一致性和故意篡改。
