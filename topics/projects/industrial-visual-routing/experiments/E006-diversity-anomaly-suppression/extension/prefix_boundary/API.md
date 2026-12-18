# P54 复验与读数

先按 [原生](SCAN.md)、[逐产品和重抽](INDEX.md)完整复验。其余命令在 gpu41 的独立工作树中，均放入 tmux。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/prefix_boundary"
control=../operations/control.py
"$PY" -B -u "$control" run kb_report.py primary --verify
for d in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run kb_report.py common "$d" --verify
done
"$PY" -B -u "$control" run kb_report.py summary --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u kb_chart.py --verify
~~~

去掉 `--verify` 为首次发布，命令不得覆盖已有结果。日志与汇总存于 `$R/extension/prefix_boundary`，原生 `4c8e34a7322ef15ca95c5650da04a686f07c689ba0e73721b0346969b02539b6`，索引 `f55fe2e1692ab52dceb9366f730d55eecba229be7bebdf5f27721ded5c0a2aa3`，主表 `2e522db4e44f864d4370d030cea47b93a92e08571a1105da79bb53969873b491`，公共对照 `0e2449b1e1a9aa712d238a688193269bda4760a84bad71dd18d11c83c23aa53c`。日志 `test-01`、`seal-01`、`run-01/verify-01`、`index-*/points-*/paired-*/joint-*/prior-*`、`summary-01`、`common-*-01/slices-01`、`plots-01`。

- [坐标](results/paired/directions.csv)和[前缀](results/paired/signals.csv)区分选择差异 k 与原始风险。高侧 U 的两个固定端点已包含其他分支，退化为同一个回答时仍保留所有位置。`mask_index` 恒为零，实际 CP31 阈值为 `u`。`h` 与 `state` 为换位门整数，`t` 是风险阈值。`t_closed` 在单点表示 h，在跨度表为最后的 h。`score_code` 是三库校准和测试逐图 FP64 分数组合的编号。
- [各级统计](results/paired/scopes.csv)与 [两极性配对](results/paired/matched.csv)。`results/paired/over_half_deployable-*.csv` 含每个主过半位置的动作、门、分数身份和单删标记。[额外六静态](results/comparison/panels.csv) 在原样和重校准时与 24 项取同抽交集。`common/<库>/{observed,counts,bits}.npy` 存原样通过、主与公共胜次、公共 2,000 位大端位图，均按本库 `slots` 回映。主对照的单删和 12 读法等压力不变。
- [同背景固定端比较 · gpu41](results/README.md#f3793) 以两个固定端点各自判据的较大值为参照。`windows-*.csv` 在同背景和 h 下找每个 k 都过半的极大连续段，`length` 为长度，`strong` 为段内单删强余量数量，`intersection` 后缀要求同库同抽整段保持。`support*.csv` 固定 k 看 h。图由已签收的主过半明细、公共过半明细和峰值面板生成。
