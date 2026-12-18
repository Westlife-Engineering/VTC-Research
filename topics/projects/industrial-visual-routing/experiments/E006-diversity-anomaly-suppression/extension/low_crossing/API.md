# P49 读数与复验

按[扫描](SCAN.md)和[索引](INDEX.md)分别复验原始枚举、完整位置的逐产品码本、校准、重抽和重合位图。在 gpu41 的 E006 工作树中继续。长任务均由 tmux 承载。仅用 CPU。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/low_crossing"
ops=../operations
"$PY" -B -u "$ops/expanded_actions.py" P49 --verify
for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u "$ops/action_statics.py" P49 "$dataset" --workers 4 --verify
done
"$PY" -B -u "$ops/action_slices.py" P49 --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u "$ops/comparison_plots.py" P49 --verify
~~~

首次发布去掉 `--verify`。签收和日志位于 `$R/extension/low_crossing`。原生扫描 `62fe12dff1918e5aaaa9f9106bc7e49079f318dbd7ba148bfed34676f51ad4e1`。`action_summary.json` 的主表签名 `4890b7f221cf1ab3c2da94279ba7209c516aacc63ead930a151d9cc041293602`。`common_summary.json` 的公共参照签名 `dc01998762a77c1cb234d6ddf43658cdbdf25f555a31607ba807c71932b6c00a`。图从同目录签收的公共对照表按文件散列校验，复验逐字节比较。

## 结果定位

- [风险](results/paired/signals.csv)、[集中度](results/paired/masks.csv)、[三支动作](results/paired/directions.csv)、[端点](results/paired/endpoints.csv)及[原始数量 · gpu41](results/README.md#f2635)。坐标均从零起，按风险、掩码、动作、风险门状态排序。风险映射在 `(t_open, t_closed]` 上恒定。低于阈值使用 L，否则按掩码选择 U 或 B。
- [主表](results/paired/scopes.csv)给出从原样至重抽各级分母。同门换动作 `matched*.csv`含两侧独有结果。[动作](results/paired/actions.csv)和连续区间 `spans*.csv`使用同一索引。`results/paired/over_half_*.csv` 保存所有主对照过半位置的风险、掩码、动作、单删余量标记与三库同抽计数。相同 `score_code` 表示三库校准与测试的逐图 FP64 分数全同。
- [公共参照](results/comparison/panels.csv)含 24 项与 24 加六项的分组最高值和坐标，两列分别选点。代表位置 `representatives*.csv`同时给出两套数字。公共过半区间 `support*.csv`按公共参照同次过半的连续状态分段。`worst` 为逐点最低胜次，`public_intersection` 要求整段在同一次抽样中都过关，逐库做逻辑与再取最低。预定窗 `windows*.csv`计入原样未完整的失败状态，空白表示未满足计算条件。
- 静态参照全轮相同。分别是两种低档 X_RO_2_LR、X_RO_2_FO，两种集中动作 X_OO_8_FR、X_OO_8_FO，及 A5_side_3、A5_side_5。`common/<库>/counts.npy` 的第二列保存追加静态对照后的同次胜出数，`observed.npy` 为原样通过标记，`bits.npy` 使用大端位序存 2,000 位。同库先按索引 `slots` 回映再比较。额外六项仅在原样和每抽对照时加入，无重新定义原 24 项的 12 种读法等筛选。

低档编号 0 至 159 为正常条件，160 至 175 为只变校准或测试的诊断。两类始终分开。[四路同门配对](CHANNELS.md)另用 `"$PY" -B -u ../operations/control.py run lc_channels.py --verify` 复验，签收 `2eaa79f858f2838ffea6515ab2f2b6ff89e51f05096867929329686428ba9b3f`。原生、索引及重抽、主表、公共对手、四路分解和制图的日志依次为 `run-01/verify-01`、`index-*/points-*/paired-*/joint-*/prior-*`、`summary-01`、`common-*-01/slices-01`、`channels-01` 和 `plots-01`。
