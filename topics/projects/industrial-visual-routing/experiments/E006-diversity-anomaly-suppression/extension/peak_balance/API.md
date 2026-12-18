# P57 读数与复验

按[扫描](SCAN.md)和[索引](INDEX.md)分别复验原始枚举、完整位置的逐产品码本、校准、重抽和重合位图。在 gpu41 的 E006 工作树中继续。长任务均由 tmux 承载。仅用 CPU。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/peak_balance"
ops=../operations
"$PY" -B -u "$ops/control.py" run "$ops/policy_report.py" P57 primary --verify
for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u "$ops/control.py" run "$ops/policy_report.py" P57 common "$dataset" --workers 4 --verify
done
"$PY" -B -u "$ops/control.py" run "$ops/policy_report.py" P57 summary --verify
"$PY" -B -u "$ops/control.py" run "$ops/policy_windows.py" P57 --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u "$ops/policy_charts.py" P57 --verify
~~~

首次发布去掉 `--verify`。签收和日志位于 `$R/extension/peak_balance`。原生扫描 `028e183d0281ff206d10d486bbd7c076373691b6a6c7b3629dc4ad8400512fd6`。`action_summary.json` 的主表签名 `ea7d0dbe4de83a7bc3a1beb79abf95f3460cae4cb1bf6746b847d666bfcdcb3b`。`common_summary.json` 的公共参照签名 `a98e82684c8625a95d100297b4cffc5bf54758317f0d98ea0a988fd32337c004`。图从同目录签收的公共对照表按文件散列校验，复验逐字节比较。

## 结果定位

- [风险](results/paired/signals.csv)、[集中度](results/paired/masks.csv)、[三支动作](results/paired/directions.csv)、[端点](results/paired/endpoints.csv)及[原始数量 · gpu41](results/README.md#f3421)。坐标均从零起，按风险、掩码、动作、风险门状态排序。风险映射在 `(t_open, t_closed]` 上恒定。低于阈值使用 L，否则按掩码选择 U 或 B。
- [主表](results/paired/scopes.csv)给出从原样至重抽各级分母。同门换动作 `matched*.csv`含两侧独有结果。[动作](results/paired/actions.csv)和连续区间 `spans*.csv`使用同一索引。`results/paired/over_half_*.csv` 保存所有主对照过半位置的风险、掩码、动作、单删余量标记与三库同抽计数。相同 `score_code` 表示三库校准与测试的逐图 FP64 分数全同。
- [公共参照](results/comparison/panels.csv)含 24 项与 24 加六项的分组最高值和坐标，两列分别选点。代表位置 `representatives*.csv`同时给出两套数字。公共过半区间 `support*.csv`按公共参照同次过半的连续状态分段。`worst` 为逐点最低胜次，`public_intersection` 要求整段在同一次抽样中都过关，逐库做逻辑与再取最低。预定窗 `windows*.csv`计入原样未完整的失败状态，空白表示未满足计算条件。
- 静态参照全轮相同。分别是两种低档 X_RO_2_LR、X_RO_2_FO，两种集中动作 X_OO_8_FR、X_OO_8_FO，及 A5_side_3、A5_side_5。`common/<库>/counts.npy` 的第二列保存追加静态对照后的同次胜出数，`observed.npy` 为原样通过标记，`bits.npy` 使用大端位序存 2,000 位。同库先按索引 `slots` 回映再比较。额外六项仅在原样和每抽对照时加入，无重新定义原 24 项的 12 种读法等筛选。

本轮方向列同时保留 P56 中的方向编号。宽度以 3 个高侧门联合考查。信号名称中 TW0008 表示 P39 的 TM0177。风险轴为按产品标准化后的连续数值，阈值按左开右闭取值。

## 宽度核算

[完整表 · gpu41](results/README.md#dir-breadth)中同名分块按数字后缀顺序合并。`widest` 对各严格胜次门槛求跨度最大的连续区间，`minimum_width` 在达到指定宽度的区间中取整段同时胜出的最高下限。每个位置必须原样完整通过并保有单删两检一报余量，公共版另要求原样胜公共静态。每个库内在所有实测状态取同一次重抽位图的交集，最后取三库最低胜次。两端无界的状态排除，所有有限区间按左开右闭处理。缺位会断开，表中保留未找到的规则。程序对相邻且三库位图完全相同的连续段压缩，按二进制分块求交。宽度达到要求后继续扩大区间不能增加交集，据此对每个左端找最早合格右端。相同最优值只保留一个见证。签收与逐字节复验均见 `breadth-01.log`，合成穷举见 [20 组对照](../operations/test_policy_windows.py)。不增加语言推理或新的搜索点。宽度读数是对已扫描坐标的事后稳健性分析。
