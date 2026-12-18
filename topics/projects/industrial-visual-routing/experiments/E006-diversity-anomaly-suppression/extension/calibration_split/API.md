# P26d　复验和数据字典

在 E006 工作树的实验根目录，重算已登记的四套配对结果、16 种来源、汇总表和图。保持同一 CPU 环境。全量过程在 tmux 中执行。

```bash
source runtime.sh
cd "$E6/extension/calibration_split"
cpu_check() { "$PY" -B -u ../operations/control.py run "$@"; }
cpu_check cs_run.py check
for d in VisA MVTec KSDD2; do
    cpu_check cs_run.py "$d" --workers 6 --verify
    cpu_check cs_summary.py "$d" --verify
done
cpu_check cs_report.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```

原执行为 `cs_run.py smoke`、`cs_run.py seal`，各库运行和复验，再逐库统计及出表绘图。上列命令去掉 `--verify` 是生成入口，已有运行仅用校验模式。原始文件目录用 `$R/runs/$(cat "$R/control/calibration-split-$d-id")` 解析。先核对 `accepted.json`、分片 JSON 和 NPZ 的字节与摘要。运行时的输入、列序、校准、测试与抽样继承 P26c。列为 122 个对照与端点、1,506 个 W、1,488 个 Bm，详见各库 `accepted.json` 的 columns 和 products。W 是按风险在低端和高端两种实际压缩配置之间切换并取对应回答。Bm 只在同一批高风险图给低端回答加产品内两端的留一正常均值差，供解释使用。没有均值的 18 对在对 Bm 表中缺席。

## 运行目录

- `bootstrap/0000.npz` 起每 48 列一片。aggregate 的轴为 4 个抽样方式 × 6 指标 × 2,001 次 × 本片列，首行为原观察，随后为配对抽样。方式依序为 fixed、calibration_only、test_only、both。指标依序为微小检出、误报、全异常检出、宏 AUROC、宏 AP、5% 误报率处微小召回，计数与 0–1 原值。per_product 为产品 × 4 方式 × 前 3 指标 × 抽样 × 列。calibration_only 固定测试，test_only 固定阈值。
- `hybrid/0000.npz` 起每产品一份。eligible 为 1,488 对在 1,506 点中的零基行号，scenarios 轴为 1,488 × 16 来源组合 × 6 指标。产品内第六项为插值检出数，合并先求和再除以微小图总数。第 0 组全 Bm，按第 0 至 3 位分别把校准图、测试正常、测试微小异常、测试其他异常换为 W，15 为全 W。ties 同前两轴，末轴是测试三类在实际阈值的同分图数。shapley 为点 × 4 来源 × 6 项，按 24 种顺序分摊。counts 依次为校准数、测试正常、微小、其他异常。thresholds 对应 Bm、W，reference 各自存校准中严格低于和等于阈值的图数。
- `$R/extension/calibration_split/panels` 逐库 JSON 的 spec 列明轴名。effects 为 1,506 × 3 对手 × 4 方式 × 6 指标 × 9 个摘要。对手按 Bm、AP192、best24。passed 在前三轴上存同次过线数。spread 为点 × 对手 × 5 种波动来源 × 前 3 指标。缺 Bm 的位置填 NaN 或 −1。hybrid 和 attribution 合并 1,488 对的 16 种来源和 4 项贡献。product_delta 和 product_attribution 前置产品轴，产品内末指标为插值检出数。omitted 和 omitted_attribution 在去掉对应产品后用剩余的产品数和微小图数重算，KSDD2 无可删产品。

## 表

[cohorts](results/cohorts.csv) 使用 P26c 的点编号，cross 为在两库相对 Bm 的原样局部召回升、宏 AUROC 降的 1,319 个点，M33 为两项配对区间分别完全为正和完全为负的 33 个 MVTec 点。focus 为九个见证。每库有下列表格。

- `{Bm,AP192,best24}_{fixed,calibration_only,test_only,both}` 为 W 减对手。best24 按每次每项取最强，误报取最小值。observed 为原样差，p025 与 p975 为抽样分位区间，mean 与 std 用 2,000 次抽样，标准差分母为 2,000。pass 记录大于零次数，误报用不大于零，AUROC 允许低至 −10⁻¹⁴。reverse 为与原差符号严格相反的次数，zero 为差恰为零，tie_break 为原差为零时重抽打破平局的次数。以上各数不互斥。joint 对两库要求微小检出、误报和宏 AUROC 同时过线，对 KSDD2 只判 AP 严格增加。spread 列四模式的标准差和两侧交互差的标准差，后者是双抽差减两项单抽差再加固定差。
- sources、shapley 为 16 种组合及四项贡献，product_delta、omissions 为产品内及删除产品后 W−Bm 的差。groups 逐来源、分组汇总，excluded 空表示全库，near 只在摘要计数中合并绝对值不超过 10⁻¹² 的差。threshold_examples 保留校准同分块、两端产品的测试同分、误报率和六项。contribution_examples 给出相应产品逐项贡献。产品表沿用插值检出数。各库汇总和组表第六项均为比例。
- [draws](results/draws.csv) 按库、对手、模式列重抽通过率、各项通过和翻向率、标准差的跨点分布。详表按 [VisA · gpu41](results/README.md#dir-visa)、[MVTec · gpu41](results/README.md#dir-mvtec)、[KSDD2 · gpu41](results/README.md#dir-ksdd2) 分开。
