# P19　证据与只读复算

[计划](PLAN.md) · [选择规则](KERNEL.md) · [正常几何](GEOMETRY.md) · [开发和正常留一](SUPPORT.md) · [结论](RESULTS.md)

生产指纹 `203666f26837c4283ac77dfb547ca9ab6c9687eed412816e47c75facd9e099a7`，统计指纹 `f51b002e7f58b431d8122aec6eee021d642fe6431e8d1140f0ec2669a323c9ae`。模型、打分、样本和环境沿用 E006。分片和独立的 GPU 会话见 [运行方法](RUNNER.md)。原始件由 `$R/control/<标签>-id` 指向 `$R/runs/<run>`，重建签收时需保留原始文件。表格和图件可以独立阅读。

## 结构

- `coverage-{smoke,dev,normal-all,cal-<库>,test-<库>}` 中 `scores.npy` 按 `accepted.json` 的 `arms` 排列，正常留一为 60 列，其他为 124 列。分数为原 Yes 与 No 对数概率之差。小试包含在开发矩阵前序凭据中，按 ID 对齐，不重复计数。正常 AP192 来源为 P1，校准切点在对应测试启动前冻结。
- `coverage-assessment-<库>` 下按 `accepted.json` 的 `config.arms` 顺序读 `batches/00000` 与 `00192` 并拼末轴。`draws.npy` 为 6 × 2,001 × 347，第一维为微小检出、误报、全检出、宏 AUROC、宏 AP 和等 5% 误报处微小召回。第二维先列原样本，再列 2,000 次配对重抽。`summary.npy` 按产品 × 10 × 347 保存微小检出、误报、全检出、等误报微小与全检出、AUROC、AP、微小、正常、异常图数。产品名见 `categories`。
- [evaluation](results/evaluation/) 分库导出原表。通过 `index.csv` 或 `gpu_reports/export_assess.py` 的 `read('P19', ds, key)` 读取分片。`quality` 看三库，`by_product` 分产品，`thresholds` 是实际校准。`_strict` 表示微小检出严格增加、误报不增加、宏 AUROC 不降，`_passes` 放宽后两项至误报最多多 9、AUROC 最多低 0.005。相对 AP192，`same_epsilon` 为两臂同步偏移 −10⁻⁶、0、10⁻⁶ 后严格通过的次数，`cross_epsilon` 为独立偏移 9 种组合，`omitted_strict` 为逐一同删产品后的通过次数。KSDD2 主比较单独用全异常 AP。`paired` 与 `transfers` 含每库 869 组比较，`interactions` 为完整 40 格的 39 项正交对比。`wc_` 栏位见 [机制](MEASURES.md)。
- [curves](results/curves/) 汇总图表和绘图数据，[support](results/support/) 保留开发及正常图分布。[pressure](results/pressure/) 对三库全部 60 臂再算 24 参照、21 项、前 12 项、ST 与 AN、AP192，检查每次同时通过与逐对手通过的交集完全相同。逐臂最小值取三个库里较低的次数。样本 0 和重抽结果分列。`weakest` 给出单项胜次最少的对照，平局按文件顺序。该部分是事后的统一对照。

## 在 E006 目录复验

CPU，只读，长任务在 tmux 中。原接受路径也可用 `wc_process.py verify` 串行检查。

```bash
set -e
source ./runtime.sh
cd "$E6/extension/spatial_coverage"
control="$E6/extension/operations/control.py"
export PYTHONPATH="$E6/extension:$PWD:$PYTHONPATH"
"$PY" -B "$control" run wc_assess.py check
for pair in 'smoke KSDD2' 'dev KSDD2' 'normal all' 'cal VisA' 'cal MVTec' 'cal KSDD2' 'test VisA' 'test MVTec' 'test KSDD2'
do
  read -r stage dataset <<< "$pair"
  "$PY" -B "$control" run ../operations/parallel_rows.py P19 16 verify "$stage" "$dataset"
done
"$PY" -B "$control" run wc_support.py --verify
for dataset in VisA MVTec KSDD2
do
  "$PY" -B "$control" run wc_assess.py "$dataset" --workers 6 --verify
  PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B "$control" run wc_assess.py "$dataset" --mode audit
  "$TP" -B ../gpu_reports/export_assess.py P19 "$dataset" --verify
done
"$PY" -B "$control" run wc_pressure.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -m extension.spatial_coverage.wc_curves --verify
```

监控与追溯目录为 `$R/extension/spatial_coverage`。查 `process-01`、`readback-02`、`assess-<库>-01`、`wc-support-01`、`plots-01` 和 `pressure-01`，调度器见 `$R/extension/operations/coverage-watch-01`。
