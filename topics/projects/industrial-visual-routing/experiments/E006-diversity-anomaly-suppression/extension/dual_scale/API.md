# P47 读数与复验

按[扫描](SCAN.md)和[索引](INDEX.md)分别复验原始枚举、完整位置的逐产品码本、校准、重抽和重合位图。在 gpu41 的 E006 工作树中继续。长任务均由 tmux 承载。仅用 CPU。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/dual_scale"
ops=../operations
"$PY" -B -u "$ops/action_inventory.py" P47 --verify
for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u "$ops/action_statics.py" P47 "$dataset" --workers 4 --verify
done
"$PY" -B -u "$ops/action_slices.py" P47 --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u "$ops/comparison_plots.py" P47 --verify
~~~

首次发布去掉 `--verify`。签收和日志位于 `$R/extension/dual_scale`。原生扫描 `85d98a4ebdb863a12cefa3f91379f5c614a9e324a30b6de418ec7cdcbce1e76a`。`action_summary.json` 的主表签名 `9be9fe6bfb2702e966cda11b5ee2aae1a83c3a1793df25491320395d5b565d9c`。`common_summary.json` 的公共参照签名 `a0006112b77a704c552167152e1fcf051a540e637fde7ca4251117bf955d097c`。图从同目录签收的公共对照表按文件散列校验，复验逐字节比较。

## 结果定位

- [风险](results/paired/signals.csv)、[集中度](results/paired/masks.csv)、[三支动作](results/paired/directions.csv)、[端点](results/paired/endpoints.csv)及[原始数量 · gpu41](results/README.md#f1111)。坐标均从零起，按风险、掩码、动作、风险门状态排序。风险映射在 `(t_open, t_closed]` 上恒定。低于阈值使用 L，否则按掩码选择 U 或 B。
- [主表](results/paired/panels.csv)给出从原样至重抽各级分母。[相同上游条件的动作替换](results/paired/matched.csv)含两侧独有结果。[逐对照](results/paired/controls.csv)和[连续区间 · gpu41](results/README.md#f1109)使用同一索引。`results/paired/over_half-*.csv` 保存所有主对照过半位置的风险、掩码、动作、原样与重抽指标。相同 `score_code` 表示三库校准与测试的逐图 FP64 分数全同。
- [公共参照](results/comparison/panels.csv)含 24 项与 24 加六项的分组最高值和坐标，两列分别选点。[代表位置](results/comparison/representatives.csv)同时给出两套数字。[同一三支动作换门 · gpu41](results/README.md#f1037)的差值从左到右。[保留区间](results/comparison/support.csv)按公共参照同次过半的连续状态分段。`worst` 为逐点最低胜次，`public_intersection` 要求整段在同一次抽样中都过关，逐库做逻辑与再取最低。[预定窗 · gpu41](results/README.md#f1039)计入原样未完整的失败状态，空白表示未满足计算条件。
- 静态参照全轮相同。分别是两种低档 X_RO_2_LR、X_RO_2_FO，两种集中动作 X_OO_8_FR、X_OO_8_FO，及 A5_side_3、A5_side_5。`common/<库>/counts.npy` 的第二列保存追加静态对照后的同次胜出数，`observed.npy` 为原样通过标记，`bits.npy` 使用大端位序存 2,000 位。同库先按索引 `slots` 回映再比较。额外六项仅在原样和每抽对照时加入，无重新定义原 24 项的 12 种读法等筛选。

首版索引签名后，历史 FP64 逐位核对测试被加强，导致三库索引校验均主动拒收。原始签名、失败运行标识和原因见 `index-rejected-01/`。原生扫描未变。第二次重签名 `3acfdbd1d393c450895f658a387bd4a5fae229f7d39b1ec80da6b8158cad7839` 后，从签收扫描重建三库，逐项复验。原生看 `run-01/verify-01`，索引至回查看末尾 `-02`，主表、公共比较及图看 `summary-01/common-*-01/slices-01/plots-01`。
