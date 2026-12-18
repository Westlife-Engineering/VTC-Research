# P35　逐路径复验

gpu41 E006 独立工作树。原始回执与数组在 `$R`，完整运行输出在 `$R/extension/structure_pressure`。既有输出加 `--verify` 整轮重算。首次生成时去掉该参数。复核低风险、集中高风险、分散高风险的逐图动作需要 P31、P33、P34、P37 已签收的分数和位图。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/structure_pressure"
check_structure() { "$PY" -B -u ../operations/control.py run "$@" --verify; }
check_structure sp_positions.py
check_structure sp_index.py seal
for dataset in VisA MVTec KSDD2
do
    check_structure sp_index.py "$dataset"
    check_structure sp_bootstrap.py "$dataset" --workers 4
    check_structure sp_outcomes.py "$dataset" --workers 5
    check_structure sp_points.py "$dataset"
done
check_structure sp_results.py
check_structure sp_candidates.py
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```

## 坐标与结果

- `sp_positions.read(('loc','cuts','rates','slot','owner','line','mask','ends'))` 返回签收单与 8 个数组，位于登记 `structure-paths`。`loc` 对应原研究编号 0 至 3（P31、P33、P34、P37）、原始位置、P37 风险序号、集中指标序号（0 为 CP30、1 为 CP31）、P34 零基方向（2 为 RGD341，6 为 RGD093）、单删留 1 报及单删留 2 检 1 报。`cuts` 存 t 与 u，变点位置取右端闭值。`rates` 为原三库 24 项同抽计数。`slot` 将 255,860 个位置指向 59,693 种实际分流，`owner` 反查每种分流的首例。`mask` 逐路径存高风险与集中高风险两个大端位图，按 VisA、MVTec、KSDD2 各自先正常校准后测试，`ends` 是各段累计图数。
- `sp_index.read_index(d)` 对应 `structure-index-<d>`，每产品 `index` 前 24 列为参照，其他列按路径 × 19 角色展开。`codeXX` 与 `productXX` 对应当产品的不同原分组。角色见[方案](PLAN.md)及 `sp_index.mapping`。B 一律 3×3，A5 在本轮角色表专指 5×5 替代。`*_test` 只把测试侧换成 3×3，`*_cal` 只换校准侧。
- `structure-bootstrap-<d>` 按产品原分组保存原值和 2,000 次配对重抽的微小检出、误报与双倍 AUROC 分子，KSDD2 存 AP。`sp_outcomes.read(d)` 从 `structure-outcomes-<d>` 逐块验签。`observ` 及 `average` 最后一维是微小检出、误报、AUROC，KSDD2 仅最后的 AP 有意义。`vs24`、`over`、`under` 每行 250 字节大端位图，分别是该角色同时超过 24 项、W 超过该角色、该角色超过 W。`facets` 为检出、误报、AUROC、只因误报失败的次数。每次重抽内相同列、相同产品均使用共同样本。
- `sp_points.read(d)` 默认返回路径 × 角色的原样结果。`observed` 按微小检出、正常误报、全部检出、1/8 归并的含等号和严格报警对、AUROC、AP、等 5% FPR 微小召回、归并的三个排序值。单个 `productXX` 额外保存校准阈值，等 5% 召回在产品表内为未除分母的微小检出量。`against` 与 `against_delete` 为双方原样和逐产品单删三态，+1 表示 W 严格占优，−1 表示替代严格占优，0 含平局与冲突。`single_delete`、`anchor_delete` 是角色相对 24 项和 W 相对角色的最差单删余量，正数分别为多检数、少报数和 AUROC 增量。KSDD2 不做单删。
- `sp_results.read()` 从 `summary` 读取路径级 `counts`、`sets`、`point_sets`、`scores`。`counts` 尾轴依次为 vs24、over、under、W 同时胜过 24 与当前角色、反向同时胜、W 对 24 从败转胜和从胜转败。每个角色单独按三库全图 FP64 分数分组，`scores` 仅在同一列内标识等价关系。`sets` 是同抽内同时胜 24 项与指定组内所有替代角色的计数，组及角色由回执给出。`point_sets` 是同样规则原读数布尔值。证据摘要 `56a7f723abda9f9c2e080b0fa46b1a5c2c58964d8b8e63136b37dfd6855214f4`。

## 汇总表

`results/roles.csv` 给各角色对 24 项及相对 W 的统计。`plus_omit`、`plus_strong` 为原样过 24 且满足单删或强化条件，不含 12 种替代读法统过的要求。`balanced.csv` 按库分解，`joint.csv` 作集合交集，`delete.csv` 为单删对照。`components-*.csv` 记录仅改测试、仅改校准、同时改变、交互、均值平移和剩余量，符号一律新减旧，误报减少为负。`products.csv` 逐产品追溯，`cores.csv` 包含区间内全部路由在同次重抽的交并。`representatives.csv` 给每个目标的代表，先比三库最小值再比和及坐标。`extra_majorities.csv` 给逐库同抽同时胜过 24 项与三个静态动作的全部路线，另列仅替换测试侧的反事实三库过半者。

`labels` 以参数位置计，`routes` 和 `strong` 按实际分流计，`score` 取 W 的不同原分组首例。P31、P33、P34、P37 各自以标签计。`box296/297/298` 取 P34 三个余量矩形的去重路由，`prior297/298` 复查 P31 两段。`gain_wide/narrow/long` 覆盖 P37 同次整段检验。闭区间 [a,b] 包括所有与之相交的变点格，含右端在 b 之外但覆盖 b 的末格。
