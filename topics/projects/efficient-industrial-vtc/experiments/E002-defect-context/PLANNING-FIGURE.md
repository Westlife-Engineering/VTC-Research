# 锁后绘制样本量估计

图版从预锁定的聚合估计复绘。开始前取得独立登记的 `prelock.json` SHA-256，按 [预锁定规程](REVIEW.md) 复核登记。绘图读取预锁定文件及其绑定的 `design-primary-power.json`。启用时延图时，另读绑定的时延 `summary.json` 及该摘要绑定的 `planning.csv`。这些摘要登记的原始证据无需挂载。每张 PNG 的元数据保存输入 SHA-256。

## E002 主定位题

比较可见缺陷图中移除选中的缺陷格与移除等量匹配普通格后的严格定位正确率。两臂补入相同的新行。四格由 VisionSelector 与逐格 S0 各保留 192、72 行组成。Uniform 作流程和弱基线对照。基于设计组，对每格经验分布去中心，然后设定差值为 −5 个百分点。图的概率表示该假设下单批模拟支持预设负向的频率。 [冻结判据](review_hypotheses.json) · [四格共同抽样](POWER.md#四格共同抽样) · [生成程序](diagnostics/power_primary.py)

- 左侧原配额保留真实设计组的候选实物数。括号内为各格原配额的可比实物数／候选实物数。右侧按相同品类每类给定 4、8、16、32、64、128 件候选实物，可比数随抽样变化。平衡网格的某档恰好与原配额相同，两侧复用同一组 256 次外层模拟。网格推演复用每类已观察实物，点之间的连线用于读趋势。
- 类别内以实物共同重抽，每个抽中实物在四格沿用同一重复数并保持每格资格。每次外层模拟再做 2,000 次内层重抽，取双侧 95% 百分位区间。区间宽 ≤ `1e-10` 计退化。只有有效区间上界 < `−1e-10` 才支持预设方向。缺区间、零宽和跨零都留在分母。图上的 × 表示该格在全部外层模拟中都没有可用区间，联合项有任一此类格即标 ×。有区间仍可能观察到 0% 支持。实际效应分析在类别内固定已合格的实物分母，含重复抽样的扩样模拟用于定容。
- 联合点取同一次外层模拟中四格都通过的频率。原配额的短须及平衡网格联合线的阴影表示 Wilson 95% 蒙特卡洛区间。80% 是规划参考。图中的 −5 个百分点是假设效应，观察效应单独报告。设计批与复核批各须判断四格方向，八个区间的重复判定及正式验收样本量另需证据。

## E001 时延图

可选图按 16 个末位投影选格与预算、四种候选耗时情景和七档每类配额显示时延门槛通过概率。每个格需同次通过三项条件。候选／Full 的自然生成时延 P50 点估计 ≤ 0.90，Full／候选的 P50 比值 95% 区间下界 > 1，候选／Full 的 P95 比值 95% 区间上界 ≤ 1.05。每个配置单独与对应的 Full 比较。三种设定 P50 比值的情景将同一倍率作用于整组候选耗时，P95 同比例变化。色阶表示外层通过比例，白点对应 80% 参考线。时延与质量的联合验收另需估计。 [时延规划与限制](../E001-lightweight-routing/LATENCY-POWER.md) · [生成程序](../E001-lightweight-routing/real_eval/latency_power.py)

## gpu41 复绘

从本目录起步。`REVIEW_PRELOCK` 指向已生成的预锁定文件，`REVIEW_PRELOCK_SHA` 取独立登记值。输出目录需尚未存在且其父目录已存在。省略 `--timing` 只绘 E002。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export IVT_FONTS="$IVT_RUNS/provenance/plot-fonts"
planning_tmp=$(mktemp -d "$IVT_RUNS/tmp/planning-figures-XXXXXX")
export MPLCONFIGDIR="$planning_tmp/matplotlib"
taskset -c 105-106 "$PY" -B -m planning_figure \
  --prelock "$REVIEW_PRELOCK" --prelock-sha256 "$REVIEW_PRELOCK_SHA" \
  --fonts "$IVT_FONTS" --output "$planning_tmp/figures" --timing
```

输出为 `e002-primary-planning.png`，启用时延时另有 `e001-latency-planning.png`。同一环境下可用 `PYTHONWARNINGS=error taskset -c 105-106 "$PY" -B -m unittest discover -s tests -p test_planning_figure.py -v` 复验合成输入、锁绑定和 PNG 元数据。

2026-12-21 在 gpu41 读回[冻结文件](results/review-lock/prelock.json)并执行上述绘图，实际输出目录为 `$IVT_RUNS/E002/analysis/prelock-plots`。[E002 图](results/review-lock/e002-primary-planning.png) SHA-256 为 `a1e5ca4c86d6015870de37079e90b0355868f00d689df3459afdf2a095494a89`，[E001 图](../E001-lightweight-routing/results/real-time/power/e001-latency-planning.png) 为 `7766b6dc3c99d235259ad5a117de57b085bee0404e9c8d96fc760df4a04e8462`。已核验落盘摘要和两图版面。
