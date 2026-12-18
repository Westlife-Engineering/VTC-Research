# P50 读数与复验

按[扫描](SCAN.md)和[索引](INDEX.md)分别复验原始枚举、完整位置的逐产品码本、校准、重抽和重合位图。在 gpu41 的 E006 工作树中继续。长任务均由 tmux 承载。仅用 CPU。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/tail_width"
ops=../operations
"$PY" -B -u "$ops/expanded_actions.py" P50 --verify
for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u "$ops/expanded_actions.py" P50 --common "$dataset" --workers 4 --verify
done
"$PY" -B -u "$ops/action_slices.py" P50 --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u "$ops/comparison_plots.py" P50 --verify
~~~

首次发布去掉 `--verify`。签收和日志位于 `$R/extension/tail_width`。原生扫描 `6b99517f2a1bf3fec6981a43da03ac9a9cc9098069a3f0a8ac8b7fb8901e213c`。`action_summary.json` 的主表签名 `9e78c0d6d45344e6a2b4a84e34932ecf14e7e3002d156965a28e5620a386d13e`。`common_summary.json` 的公共参照签名 `9053470181974d26bc6089ec6355833c839ee427e3c666dc8e44467c5f3f5e83`。图从同目录签收的公共对照表按文件散列校验，复验逐字节比较。

## 结果定位

- [风险 · gpu41](results/README.md#f5334)、[集中度](results/paired/masks.csv)、[三支动作](results/paired/directions.csv)、[端点](results/paired/endpoints.csv)及[原始数量 · gpu41](results/README.md#f5367)。坐标均从零起，按风险、掩码、动作、风险门状态排序。风险映射在 `(t_open, t_closed]` 上恒定。低于阈值使用 L，否则按掩码选择 U 或 B。
- [主表](results/paired/scopes.csv)给出从原样至重抽各级分母。同门换动作 `matched*.csv`含两侧独有结果。[动作](results/paired/actions.csv)和连续区间 `spans*.csv`使用同一索引。`results/paired/over_half_*.csv` 保存所有主对照过半位置的风险、掩码、动作、单删余量标记与三库同抽计数。相同 `score_code` 表示三库校准与测试的逐图 FP64 分数全同。
- [公共参照](results/comparison/panels.csv)含 24 项与 24 加六项的分组最高值和坐标，两列分别选点。代表位置 `representatives*.csv`同时给出两套数字。公共过半区间 `support*.csv`按公共参照同次过半的连续状态分段。`worst` 为逐点最低胜次，`public_intersection` 要求整段在同一次抽样中都过关，逐库做逻辑与再取最低。预定窗 `windows*.csv`计入原样未完整的失败状态，空白表示未满足计算条件。
- 静态参照全轮相同。分别是两种低档 X_RO_2_LR、X_RO_2_FO，两种集中动作 X_OO_8_FR、X_OO_8_FO，及 A5_side_3、A5_side_5。`common/<库>/counts.npy` 的第二列保存追加静态对照后的同次胜出数，`observed.npy` 为原样通过标记，`bits.npy` 使用大端位序存 2,000 位。同库先按索引 `slots` 回映再比较。额外六项仅在原样和每抽对照时加入，无重新定义原 24 项的 12 种读法等筛选。

`"$PY" -B -u ../operations/control.py run tw_parents.py --verify` 重建同 S、同 g 的 [1,080 组基准对照 · gpu41](results/README.md#f5368)与[逐图分数去重统计](results/parents/totals.csv)。日志 `parents-01`。过半数量在未完整时为零，峰值和配对峰值差在无完整位置时留空。公共参考没有过半者，因而没有公共支持区间与公共过半明细文件。P47 底层循环打印的 P47 标签按各轮目录、信号名和签名识别。
