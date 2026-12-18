# P58 读数与复验

按[扫描](SCAN.md)和[索引](INDEX.md)分别复验原始枚举、完整位置的逐产品码本、校准、重抽和重合位图。在 gpu41 的 E006 工作树中继续。长任务均由 tmux 承载。仅用 CPU。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/linked_concentration"
ops=../operations
"$PY" -B -u "$ops/control.py" run lk_report.py primary --verify
for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u "$ops/control.py" run lk_report.py common "$dataset" --workers 4 --verify
done
"$PY" -B -u "$ops/control.py" run lk_report.py summary --verify
"$PY" -B -u "$ops/control.py" run "$ops/policy_windows.py" P58 --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u "$ops/policy_charts.py" P58 --verify
~~~

首次发布去掉 `--verify`。签收和日志位于 `$R/extension/linked_concentration`。原生扫描 `a5e408d35a9c9e7be1c5962ed1a98f1b5fdfc43a63d634dfc0737cb0c269d99d`。`action_summary.json` 的主表签名 `9c4e29e4229c56bc1f7c5f11c18c736b53b085d31f4337652c0cdebe017611cc`。`common_summary.json` 的公共参照签名 `25e852e2047fd3fc8fbc34199c69958fed6786a9f101ef246ef7723ff50c6328`。图从同目录签收的公共对照表按文件散列校验，复验逐字节比较。

## 结果定位

- [风险](results/paired/signals.csv)、[集中度](results/paired/masks.csv)、[三支动作](results/paired/directions.csv)、[端点](results/paired/endpoints.csv)及[原始数量 · gpu41](results/README.md#f2530)。坐标均从零起，按动作、CP31 状态排序。CP31 在 `(t_open, t_closed]` 上恒定。主风险 t 见动作列。通用输出 t_open、t_closed 为移动的集中度门 u 的下上界。
- [主表](results/paired/scopes.csv)给出从原样至重抽各级分母。同门换动作 `matched*.csv`含两侧独有结果。[动作](results/paired/actions.csv)和连续区间 `spans*.csv`使用同一索引。`results/paired/over_half_*.csv` 保存所有主对照过半位置的风险、掩码、动作、单删余量标记与三库同抽计数。相同 `score_code` 表示三库校准与测试的逐图 FP64 分数全同。
- [公共参照](results/comparison/panels.csv)含 24 项与 24 加六项的分组最高值和坐标，两列分别选点。代表位置 `representatives*.csv`同时给出两套数字。公共过半区间 `support*.csv`按公共参照同次过半的连续状态分段。`worst` 为逐点最低胜次，`public_intersection` 要求整段在同一次抽样中都过关，逐库做逻辑与再取最低。预定窗 `windows*.csv`计入原样未完整的失败状态，空白表示未满足计算条件。
- 静态参照全轮相同。分别是两种低档 X_RO_2_LR、X_RO_2_FO，两种集中动作 X_OO_8_FR、X_OO_8_FO，及 A5_side_3、A5_side_5。`common/<库>/counts.npy` 的第二列保存追加静态对照后的同次胜出数，`observed.npy` 为原样通过标记，`bits.npy` 使用大端位序存 2,000 位。同库先按索引 `slots` 回映再比较。额外六项仅在原样和每抽对照时加入，无重新定义原 24 项的 12 种读法等筛选。

移动轴为 CP31，方向列内的 t 是本轮给定的风险门。扫描首次请求 4 个进程，单轴上限 1，入口拒绝。改成单进程后 run-02 和 verify-02 成功，原方案未变。

## 宽度核算

[完整表 · gpu41](results/README.md#dir-breadth)中同名分块按数字后缀顺序合并。`widest` 对各严格胜次门槛求跨度最大的连续区间，`minimum_width` 在达到指定宽度的区间中取整段同时胜出的最高下限。每个位置必须原样完整通过并保有单删两检一报余量，公共版另要求原样胜公共静态。每个库内在所有实测状态取同一次重抽位图的交集，最后取三库最低胜次。两端无界的状态排除，所有有限区间按左开右闭处理。缺位会断开，表中保留未找到的规则。程序对相邻且三库位图完全相同的连续段压缩，按二进制分块求交。宽度达到要求后继续扩大区间不能增加交集，据此对每个左端找最早合格右端。相同最优值只保留一个见证。签收与逐字节复验均见 `breadth-01.log`，合成穷举见 [20 组对照](../operations/test_policy_windows.py)。不增加语言推理或新的搜索点。宽度读数是对已扫描坐标的事后稳健性分析。
