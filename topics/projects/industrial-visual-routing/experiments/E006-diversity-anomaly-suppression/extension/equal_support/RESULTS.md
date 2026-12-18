# P15　匹配换格数量与前六格保留差后，覆盖效应仍有多大

**local-measurement。** VisA 的 560 条实抽规则没有一条按原严格口径超过 AP192。把高低两侧的换格数和关键格保留差在每张图上的期望固定，VisA 多保留三层信号前六格的一侧仍有 **+3.19 至 +4.48 张**微小检出的期望增量，远低于 [P12](../moments/RESULTS.md) 未匹配强度的五种子差。收紧分布约束时，这个期望增量没有单调下降。处在不同强度的两轮不能直接相减做因果解释。

[完整比较 · gpu41](results/README.md#f1163) · [参数定义](results/inventory.csv) · [曲线 · gpu41](results/README.md#f1166) · [每项诊断对照 · gpu41](results/README.md#f1179) · [全部对照及区间索引](results/receipts.csv) · [换路与几何 · gpu41](results/README.md#f1172) · [统计边界](PLAN.md)

## 固定同图强度

[四组约束](MATH.md)共有 19 个候选端点，均排除 AP192。每次仍取一条 192 行真实回答。多留、少留相对同一张图均匀抽样的期望 U53 对称偏移。$s=1$ 是四个投影方向共同可行的最大比例。VisA 的 722 张微小图上，四组的前六格保留差均为 7.501 个百分点，组间平均换格数差小于 $10^{-9}$，两侧各换 100.958 格。表中期望通过对每个产品的离散校准阈值及各图端点分布求和得到，条件于本批图像、分数及候选集。五种子为分别校准的实际规则，区间按 56 个方向对照同时校正。它们不能覆盖未抽到的种子或多轮选择。

| VisA，s=1，静态多留减少留 | 期望微小检出差 | 期望误报差 | 期望 AUROC 差，百分点 | 微小掩码面积差，百分点 | 五种子微小检出差与 95% 同时区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| count | +3.98 | −0.14 | +0.349 | +5.41 | +5.8 [−8.6, 20.2] |
| mean | +3.27 | −0.22 | +0.199 | +5.57 | +5.0 [−9.4, 19.4] |
| moments | +4.48 | +0.18 | +0.163 | +5.62 | +7.8 [−6.6, 22.2] |
| cdf | +3.19 | +0.01 | +0.066 | +5.85 | −2.2 [−16.6, 12.2] |

在最严的 cdf 档，微小检出期望为 268.68 和 265.49 张。高侧依然低于 AP192 的 299 和 P3 的 367。仅保留正常偏移的差为 −0.61，去偏移后的差为 +2.47。两种对照各自重定阈值，差异不要求可加。五种子在该档实际平均保留差为 8.19 个百分点，实际高侧少换 0.59 格。具体抽取时，集合和阈值的波动可以使差值反号。[五种子方向差 · gpu41](results/README.md#f1168)和[解析期望 · gpu41](results/README.md#f1169)均保留。

![实际抽取与独立重抽的剂量曲线](results/figures/response.svg)

- VisA 最多检出的是 EQ0224，287 张且误报 57 次，宏 AUROC 76.38%。风险正反差由 count 到 cdf 的五种子 AUROC 变化为 −0.822 [−1.537, −0.106] 个百分点，见[最严减最宽 · gpu41](results/README.md#f1185)。解析期望同一差为约 −0.115 个百分点。逐图概率只随剂量线性变化且两侧对称，因此 AUROC 期望的两侧差按构造呈线性。不能由图中的直线推论更大剂量的表现。
- MVTec 仅 EQ0261 过线，70/13，宏 AUROC 89.77%，AP 95.13%，全阳性 783 张。AP192 为 69/17、89.74%、95.20%、825 张。它在 VisA 只有 266/51。cdf 最大剂量的五种子静态高低 AP 差 +0.473 [0.038, 0.907] 个百分点，高侧均值 94.87%，仍低于 AP192。
- KSDD2 无严格通过。cdf 最大剂量时，按 P3 风险正向相对反向的 AP 差为 +3.38 [0.72, 6.04] 个百分点，正向 43.69%，反向 40.31%。相同背景的半剂量、四分之三剂量依次为 +1.43、+2.53。全轮新增规则中，最高 AP 为 EQ0132 的 45.38%，同库 AP192 为 45.51%，P3 为 60.05%。只看正反方向会高估其用处。

## 可达范围

![换格数约束下的线性规划上界](results/figures/capacity.svg)

[全分区逐产品统计 · gpu41](results/README.md#f1160)显示，17,030 张图中全退化图为零。136,240 次 LP 均首遍通过校验，数值上界与原始目标的最大差小于 $3.77\times10^{-9}$，最大 U53 期望误差小于 $1.46\times10^{-16}$。下表为最严 cdf 约束下各测试图的前六格保留率差取均值，单位为百分点。

| 库 | 共同最大投影 | 单用该档投影 | 固定均匀中心 LP | 放开中心 LP |
| --- | ---: | ---: | ---: | ---: |
| VisA | 7.67 | 7.72 | 10.19 | 21.79 |
| MVTec | 6.98 | 7.05 | 9.20 | 20.07 |
| KSDD2 | 6.86 | 6.90 | 9.16 | 20.85 |

**workspace-inference。** P12 的较大差值有一部分可能来自更大覆盖差。这里保留差固定时，微小检出差仍存在，但未超过实际参考方案。LP 只给出可行的几何范围，对任务收益没有保证。下一种更强干预是在 AP192 的同一选集中直接替换给定数量的位置，控制补入图像、格数和移除前 AP 原分。概率方案仍可追踪到非均匀中心的 LP 边界，或检验风险与选格的相互作用。不能把任一数值当作可迁移的最佳参数。

## 验收和复验

[运行回执](results/inputs.csv)覆盖开发、校准和测试的 7 个分区，另有[3 次评估](results/receipts.csv)。按全量输入检查 561 列选路，识别 485 条新增选择，加上 P13 及以前共 14,910 种。零剂量的多次相同选路保留作回归，不作多次支持。[全体列的联合校正 · gpu41](results/README.md#f1181)按原比较族，完整分产品表、阈值、置信区间在相应 `$R/runs/<run>/report/`。全部 15 个小例、1,747 列 × 三库的复算与 sklearn 核对通过，分产品计 48,916 个分数列。新增 GPU 用量为零。

封存标识 `fce82d831b5fe57a874e7d00eb0913d28febb18c6a5c67b353931d1b97f8b9ef`。日志见 `$R/extension/equal_support/`。`assess-KSDD2-01` 在登记前因共享评估器需要独立 design 属性退出。增加 [assess_adapter.py](assess_adapter.py) 提供封存接口，保持数值函数和比较族不变。早先适配文件名与上游模块重名，`bounds-01` 已签收 7 个分区后复验导入失败。改名后 `bounds-02` 复验全部输入，`recheck-<库>-01` 从重抽到独立评分再验一遍，`publish-01` 汇总和逐字节复算均通过。以下命令代替方案的原评估入口。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/equal_support"
"$PY" -B ../operations/control.py run equal_replay.py replay --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B ../operations/control.py run lp_check.py --verify
for ds in VisA MVTec KSDD2
do
    "$PY" -B ../operations/control.py run assess_adapter.py "$ds" --workers 5 --verify
    PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B ../operations/control.py run assess_adapter.py "$ds" --mode audit
done
"$PY" -B ../operations/control.py run publish_equal.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```
