# P25 条件切换代表点的重校准与配对区间

[方案第 3 项](PLAN.md)使用三库已经签收的校准和测试分数。代表点由有向切换汇总提供。运行前将 UTF-8 CSV 保存为本目录的 `results/switch/representatives.csv`，列为 `code,signal,low,high,t`，可附来源列。输入为 1 至 36 行。每行代号唯一且与 24 个对照名不同。信号为 `P4`、`MS0740`、`MS0165`、`MS0924` 或 `mean4`。低、高端分别使用 P25 既定 86 个端点的原名。两端相同时记为静态。门限必须有限，三库共同使用，信号大于或等于门限时使用高端。原始 CSV（含附加列）存入证据目录。

## 指标与读法

按 [P25 静态端点协议](STATIC.md)取 302 列签收矩阵和 [P26 的 P23 五轴读取器](../host_frontier/hf_inputs.py)。逐库、逐分区检查样本顺序和两路共同对照分数，校准点需复现同批静态对照阈值，观测指标需复现 [P22 对照表](../pressure/results/grid/controls.csv)。对代表点与 24 个对照沿用原产品内整组、按组标签组成分层、校准和测试分流的 Seed 42 抽样。各库 2,000 抽。每抽每产品重新计算正常校准的第 `ceil(0.95 × n)` 个分数，测试严格超过阈值才报警。

- `quality.csv`、`by_product.csv`、`thresholds.csv` 保存完整观测点。重抽指标为微小检出、误报、总检出、宏 AUROC、宏 AP 与等 5% FPR 的插值微小召回。
- `paired.csv` 保存代表点对 AP192、逐个对照以及每抽逐指标最优 24 项的差，方向均为代表点减参考，误报的最优值取最小。同一抽的不同指标可以由不同对照给出最优值。报告 2.5%–97.5% 配对分位区间及同库、同指标、同比较族的 95% 最大中心误差区间。AP192 单列族也属于逐个对照的 24 项族。
- `control_passes.csv` 按库、代表点、对照给出观测通过与通过抽数。`group_passes.csv` 按库统计同一抽内对 AP192、原 12 项或全 24 项同时通过的次数。VisA 和 MVTec 要求微小检出严格增加、误报不增、宏 AUROC 不降（容差 10⁻¹⁴）。KSDD2 要求 AP 严格提高，观测与抽样内的近浮点并列用原始分数同分组的整数精确比较。
- `minimum_passes.csv` 保留三库各自同抽通过次数及其最小值，并给出观测点是否三库均过。最小值描述三库中胜次最少的一库。`representatives.csv` 列出实际应用的门限、方向和静态标记。

代表点来自同批样本上的切换扫描。区间和胜次描述给定代表点的条件不确定性，既有观察和选点过程限制其外推范围。

## 执行与复验

从 E006 实验目录加载运行时，从 gpu41 的 tmux 运行。三库校准和测试均签收后执行正式命令。正式命令待运行验证。

```bash
source ./runtime.sh
export RS="$E6/extension/residual_scale"
export PYTHONPATH="$E6/extension:$RS:$PYTHONPATH"

"$PY" -B -m unittest -v extension.residual_scale.test_rs_witness
"$PY" -B -u "$RS/rs_witness.py"
"$PY" -B -u "$RS/rs_witness.py" --verify
```

可用 `--representatives /path/to/representatives.csv` 指定同一格式的输入。复验读取同一 CSV 和源签收，重算所有抽样数组、阈值、对照胜负和汇总表，并核对文件 SHA-256。

轻量表格和根签收位于本目录 `results/witness/`。审核材料位于 `$R/extension/residual_scale/switch-witness/`，包含原始输入、`sources.json` 及各库的 `accepted.json`。每库 `draws.npy` 按指标 × 抽样 × 方法保存，`products.npy` 按产品 × 观测指标 × 方法，`passes.npy` 按抽样 × 代表点 × 对照保存，`cutoffs.npy` 按产品 × 方法。抽样索引 0 为观测，1–2000 为重抽。方法为 24 个对照，随后为输入顺序下的代表点。轴序、样本摘要、代码与上游签收哈希见收据。发布表格的签收与证据根签收为同一内容。
