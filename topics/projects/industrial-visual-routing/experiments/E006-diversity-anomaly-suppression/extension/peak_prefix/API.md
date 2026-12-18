# P61 读数与复验

按[扫描](SCAN.md)和[索引](INDEX.md)分别复验原始枚举、完整位置的逐产品码本、校准、重抽和重合位图。在 gpu41 的 E006 工作树中继续。长任务均由 tmux 承载。仅用 CPU。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/peak_prefix"
ops=../operations
"$PY" -B -u "$ops/control.py" run "ppfx_report.py" primary --verify
for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u "$ops/control.py" run "ppfx_report.py" common "$dataset" --workers 4 --verify
done
"$PY" -B -u "$ops/control.py" run "ppfx_report.py" summary --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u "$ops/prefix_charts.py" P61 --verify
~~~

首次发布去掉 `--verify`。签收和日志位于 `$R/extension/peak_prefix`。原生扫描 `1273fc030e697deb224a6fcb4c8b36b3c5c354b477d33e02f988a2ef9608153b`。`action_summary.json` 的主表签名 `93136ef0bc5eba4cec78f2c797a265a807a0982ba533784780898a7f8d557ce8`。`common_summary.json` 的公共参照签名 `5dbb4b4d0cee81318bb449940790894dc95983214b940fb539e46c496865cbfb`。图从同目录签收的公共对照表按文件散列校验，复验逐字节比较。

## 结果定位

- [风险](results/paired/signals.csv)、[集中度](results/paired/masks.csv)、[三支动作](results/paired/directions.csv)、[端点](results/paired/endpoints.csv)及[原始数量 · gpu41](results/README.md#f3584)。坐标均从零起，按前缀 k、背景和方向、整数换位门 h 排序。`t` 是给定的风险门，`u` 是给定的集中度门，`t_closed` 是兼容列，记录 h。相邻状态指相邻 h。窗口表则固定 h 考察一个或连续三个 k。
- [主表](results/paired/scopes.csv)给出从原样至重抽各级分母。同门换动作 `matched*.csv`含两侧独有结果。[动作](results/paired/actions.csv)和连续实测位置 `spans*.csv`使用同一索引。`results/paired/over_half_*.csv` 保存所有主对照过半位置的风险、掩码、动作、单删余量标记与三库同抽计数。相同 `score_code` 表示三库校准与测试的逐图 FP64 分数全同。
- [公共参照](results/comparison/panels.csv)含 24 项与 24 加六项的分组最高值和坐标，两列分别选点。代表位置 `representatives*.csv`同时给出两套数字。公共过半的实测序列 `support*.csv`按公共参照同次过半的相邻实测状态分组。`worst` 为逐点最低胜次，`public_intersection` 要求整段在同一次抽样中都过关，逐库做逻辑与再取最低。预定窗 `windows*.csv`计入原样未完整的失败状态，空白表示未满足计算条件。
- 静态参照全轮相同。分别是两种低档 X_RO_2_LR、X_RO_2_FO，两种集中动作 X_OO_8_FR、X_OO_8_FO，及 A5_side_3、A5_side_5。`common/<库>/counts.npy` 的第二列保存追加静态对照后的同次胜出数，`observed.npy` 为原样通过标记，`bits.npy` 使用大端位序存 2,000 位。同库先按索引 `slots` 回映再比较。额外六项仅在原样和每抽对照时加入，无重新定义原 24 项的 12 种读法等筛选。

掩码 0 恒真，实际高侧门读取动作表。窗口记录 t_first、t_last 是被合并的实测 t 首尾。取 t_first=1.255 时仅合并 1.255 与 1.26。取 1.24 时还加入 1.24 与 1.27，不包括其他连续门。
