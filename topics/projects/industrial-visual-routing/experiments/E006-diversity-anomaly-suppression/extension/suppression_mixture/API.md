# P48 读数与复验

按[扫描](SCAN.md)和[索引](INDEX.md)分别复验原始枚举、完整位置的逐产品码本、校准、重抽和重合位图。在 gpu41 的 E006 工作树中继续。长任务均由 tmux 承载。仅用 CPU。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/suppression_mixture"
ops=../operations
"$PY" -B -u "$ops/expanded_actions.py" P48 --verify
for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u "$ops/action_statics.py" P48 "$dataset" --workers 4 --verify
done
"$PY" -B -u "$ops/action_slices.py" P48 --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u "$ops/comparison_plots.py" P48 --verify
~~~

首次发布去掉 `--verify`。签收和日志位于 `$R/extension/suppression_mixture`。原生扫描 `3963909351459cfb44304ad3b9a3c207005e38fab600bc2246e295ae04b2bf39`。`action_summary.json` 的主表签名 `f7dc72dbc40636415ec63b0f63ed418f138d868779ae48f9092880df3e2b8bf9`。`common_summary.json` 的公共参照签名 `f4a59d77cc5a885f16c0b83afe645b2cceb8c7d2a0754de412a4ff8c94db2c18`。图从同目录签收的公共对照表按文件散列校验，复验逐字节比较。

## 结果定位

- [风险](results/paired/signals.csv)、[集中度](results/paired/masks.csv)、[三支动作](results/paired/directions.csv)、[端点](results/paired/endpoints.csv)及[原始数量 · gpu41](results/README.md#f5138)。坐标均从零起，按风险、掩码、动作、风险门状态排序。风险映射在 `(t_open, t_closed]` 上恒定。低于阈值使用 L，否则按掩码选择 U 或 B。
- [主表](results/paired/scopes.csv)给出从原样至重抽各级分母。同门换动作 `matched*.csv`含两侧独有结果。[动作](results/paired/actions.csv)和连续区间 `spans*.csv`使用同一索引。`results/paired/over_half_*.csv` 保存所有主对照过半位置的风险、掩码、动作、单删余量标记与三库同抽计数。相同 `score_code` 表示三库校准与测试的逐图 FP64 分数全同。
- [公共参照](results/comparison/panels.csv)含 24 项与 24 加六项的分组最高值和坐标，两列分别选点。代表位置 `representatives*.csv`同时给出两套数字。公共过半区间 `support*.csv`按公共参照同次过半的连续状态分段。`worst` 为逐点最低胜次，`public_intersection` 要求整段在同一次抽样中都过关，逐库做逻辑与再取最低。预定窗 `windows*.csv`计入原样未完整的失败状态，空白表示未满足计算条件。
- 静态参照全轮相同。分别是两种低档 X_RO_2_LR、X_RO_2_FO，两种集中动作 X_OO_8_FR、X_OO_8_FO，及 A5_side_3、A5_side_5。`common/<库>/counts.npy` 的第二列保存追加静态对照后的同次胜出数，`observed.npy` 为原样通过标记，`bits.npy` 使用大端位序存 2,000 位。同库先按索引 `slots` 回映再比较。额外六项仅在原样和每抽对照时加入，无重新定义原 24 项的 12 种读法等筛选。

**原生复验修订。** [扫描](SCAN.md) 的最后两行 `sm_run.py run` 用 `sm_resume.py` 取代，其余参数不变。首次 `run-01` 的历史见证计数为 NumPy 整数，写 JSON 回执时失败。此前签收五片，MS0298 留下一份未签收数组。重启仅在元数据层断言计数为非负整数并无损转成 Python int。沿用已签收片，未签收数组按原字节核对，复核 13 片及历史对照。见 [适配器](sm_resume.py) 和 `run-02/verify-02`。索引、逐点、配对、核回和公共对照使用 `-02`，汇总和绘图使用 `-01`。CP47、48 的 38 门与 CP30 的 3 门数量不等。
