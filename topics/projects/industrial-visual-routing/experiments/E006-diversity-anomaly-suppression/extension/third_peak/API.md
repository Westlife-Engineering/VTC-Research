# P62 读数与复验

按[扫描](SCAN.md)和[索引](INDEX.md)分别复验原始枚举、完整位置的逐产品码本、校准、重抽和重合位图。在 gpu41 的 E006 工作树中继续。长任务均由 tmux 承载。仅用 CPU。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/third_peak"
ops=../operations
"$PY" -B -u "$ops/control.py" run tp_report.py primary --verify
for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u "$ops/control.py" run tp_report.py common "$dataset" --workers 4 --verify
done
"$PY" -B -u "$ops/control.py" run tp_report.py summary --verify
"$PY" -B -u "$ops/control.py" run tp_report.py breadth --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u tp_chart.py --verify
~~~

首次发布去掉 `--verify`。签收和日志位于 `$R/extension/third_peak`。原生扫描 `9aa77d74b8bb9ded579cf486bae017c2bc8f607f9ea2a9efc7dec970566ff328`。`action_summary.json` 的主表签名 `4c0bcb2f310cddaeff373b149fa4c98640247ac11aa9a877c600eed778bf3e38`。`common_summary.json` 的公共参照签名 `64e0a73e5bae157f06fd05e135327d1905df18d9b022ce8217a4f15f5a9b4c34`。图从同目录签收的公共对照表按文件散列校验，复验逐字节比较。

## 结果定位

- [风险](results/paired/signals.csv)、[集中度](results/paired/masks.csv)、[三支动作](results/paired/directions.csv)、[端点](results/paired/endpoints.csv)及[原始数量 · gpu41](results/README.md#f5500)。坐标均从零起，按风险、掩码、动作、风险门状态排序。风险映射在 `(t_open, t_closed]` 上恒定。低于阈值使用 L，否则按掩码选择 U 或 B。
- [主表](results/paired/scopes.csv)给出从原样至重抽各级分母。同门换动作 `matched*.csv`含两侧独有结果。[动作](results/paired/actions.csv)和连续区间 `spans*.csv`使用同一索引。`results/paired/over_half_*.csv` 保存所有主对照过半位置的风险、掩码、动作、单删余量标记与三库同抽计数。相同 `score_code` 表示三库校准与测试的逐图 FP64 分数全同。
- [公共参照](results/comparison/panels.csv)含 24 项与 24 加六项的分组最高值和坐标，两列分别选点。代表位置 `representatives*.csv`同时给出两套数字。公共过半区间 `support*.csv`按公共参照同次过半的连续状态分段。`worst` 为逐点最低胜次，`public_intersection` 要求整段在同一次抽样中都过关，逐库做逻辑与再取最低。预定窗 `windows*.csv`计入原样未完整的失败状态，空白表示未满足计算条件。
- 静态参照全轮相同。分别是两种低档 X_RO_2_LR、X_RO_2_FO，两种集中动作 X_OO_8_FR、X_OO_8_FO，及 A5_side_3、A5_side_5。`common/<库>/counts.npy` 的第二列保存追加静态对照后的同次胜出数，`observed.npy` 为原样通过标记，`bits.npy` 使用大端位序存 2,000 位。同库先按索引 `slots` 回映再比较。额外六项仅在原样和每抽对照时加入，无重新定义原 24 项的 12 种读法等筛选。

[扫描说明](SCAN.md) 中继承的生产命令在首次创建分片前因缺少 `_scope` 引用而退出。实际复验用 `"$PY" -B -u "$ops/control.py" run tp_dispatch.py --workers 8 --verify`。该[适配器](tp_dispatch.py)为同一运行命名空间补齐自引用，复核扫描锁后执行原函数。首轮 run-01 的错误和被阻止的 verify-01 已保留，run-02 及 verify-02 均通过。后续核回 15 个共同轴中所有位置及 P57 同名结果。[历史比对](INDEX.md)包括逐图分数与配对位图。

## 宽度核算

[完整表 · gpu41](results/README.md#dir-breadth)中同名分块按数字后缀顺序合并。`widest` 对各严格胜次门槛求跨度最大的连续区间，`minimum_width` 在达到指定宽度的区间中取整段同时胜出的最高下限。每个位置必须原样完整通过并保有单删两检一报余量，公共版另要求原样胜公共静态。每个库内在所有实测状态取同一次重抽位图的交集，最后取三库最低胜次。两端无界的状态排除，所有有限区间按左开右闭处理。缺位会断开，表中保留未找到的规则。程序对相邻且三库位图完全相同的连续段压缩，按二进制分块求交。宽度达到要求后继续扩大区间不能增加交集，据此对每个左端找最早合格右端。相同最优值只保留一个见证。签收与逐字节复验均见 `breadth-01.log`，合成穷举见 [20 组对照](../operations/test_policy_windows.py)。不增加语言推理或新的搜索点。宽度读数是对已扫描坐标的事后稳健性分析。
