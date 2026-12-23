# E002 · 设计组与封存复核组判读图

两批完成后，从 [跨批判读](PANEL-TABLES.md#跨批核对) 取得 `decision_tables.py` 输出目录及已核定的 `summary.json` SHA-256。绘图入口核对摘要、判据、决策程序版本以及摘要所列 CSV 的字节数和 SHA-256。结果、分母、区间和判定均来自决策表。图中显示百分点，判定沿用决策表的原始精度。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export IVT_FONTS="$IVT_RUNS/provenance/plot-fonts"
plot_work="$(mktemp -d "$IVT_RUNS/tmp/e002-paired-figures.XXXXXX")"
export MPLCONFIGDIR="$plot_work/mpl"
p="$IVT_RUNS/E002/analysis"
taskset -c 105-106 "$PY" -B paired_figures.py \
  --decisions "$p/decisions" "$decisions_sha" \
  --fonts "$IVT_FONTS" --output "$p/paired-figures"
```

目标目录应为新路径，父目录须已存在。PNG 写入完整决策摘要哈希，`sources.json` 记录两张图的 SHA-256、实际用到的 CSV 摘要、判据和脚本版本及字体摘要。命令输出 `sources.json` 的 SHA-256 和原表的主判定。

- **`paired-deletion.png`** 从 `deletion` 比较移除已选缺陷格与移除等量匹配普通格的严格象限定位正确率。每图先对干预种子 42、43、44 等权，再按可比实物等权。每批共六格，各格列可比、可编辑和名册分母。两种学习起点各两档 K，占每批四格，两批合取共八格。Uniform 在下方单列为对照。横轴在两批共享刻度和零线。线段是品类内按实物重抽 2,000 次（种子 42）的双侧 95% 百分位区间，对照轴和条件见 [预锁判据](review_hypotheses.json)。稳定重放、较严匹配和设计组去重显示已有反向标记及缺测。其余敏感性及逐类别名册保留在原表。
- **`paired-normal-alarm.png`** 只画 `alarms` 的正常侧。逐格列 Full 和短集的阈值报警件数与同题分母、短集减 Full 的百分点差及原表按 +2 点界限作出的判定。实线为零，虚线为误报界限。正式验收仍按原表为未确定；可见图检出和严格生成读出见 [原决策表口径](PANEL-TABLES.md#跨批核对)。

两图均以空心菱形标记退化区间、空心圆标记有点估计但缺区间的格。无点估计时保留该格和分母。数值显示一位小数，区间状态和跨批合取直接取决策表。

## 回归验证

在同一 CPU 环境运行以下命令。测试由合成表走通实际决策 CSV 写入、完整性检查和双图输出，覆盖异向、触零、退化、缺区间、缺可比题、敏感性反向、对照误列、源文件改动、PNG 摘要和重复写入拒绝。

```bash
export TMPDIR="$plot_work"
taskset -c 105-106 "$PY" -B -m unittest discover -s tests -p test_paired_figures.py
```

## 真实两批

`local-measurement` · gpu41 · 2026-12-21。[两批输入清单](PANEL-TABLES.md#复核组与跨批登记) · [图源与摘要](results/paired-figures/sources.json)。四个主要定位比较满足冻结合取。逐格 S0 的 72 行档在两批都超出正常误报增量界限。192 行档设计未定、复核超界。全部正式质量条件仍未判定。

![可见定位的移除对照](results/paired-figures/paired-deletion.png)

![正常误报的两批比较](results/paired-figures/paired-normal-alarm.png)
