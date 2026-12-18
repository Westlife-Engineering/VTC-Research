# P55 读数与复验

按[扫描](SCAN.md)和[索引](INDEX.md)分别复验原始枚举、完整位置的逐产品码本、校准、重抽和重合位图。在 gpu41 的 E006 工作树中继续。长任务均由 tmux 承载。仅用 CPU。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/joint_switch"
ops=../operations
"$PY" -B -u "$ops/control.py" run "$ops/policy_report.py" P55 primary --verify
for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u "$ops/control.py" run "$ops/policy_report.py" P55 common "$dataset" --workers 4 --verify
done
"$PY" -B -u "$ops/control.py" run "$ops/policy_report.py" P55 summary --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u "$ops/switch_plots.py" P55 --verify
~~~

首次发布去掉 `--verify`。签收和日志位于 `$R/extension/joint_switch`。原生扫描 `a4b271d79211812da3d8ed7b9db5ee6a5ec37da35098c8057449676e325cc7d3`。`action_summary.json` 的主表签名 `e0130422c78e77267f349cade0c4bffce07607ba599f3c816d69164183150a71`。`common_summary.json` 的公共参照签名 `c696e3103b3cca24fbe4bd692cc60a80d5691af610500fe9b45033bbb9e8abde`。图从同目录签收的公共对照表按文件散列校验，复验逐字节比较。

## 结果定位

- [风险](results/paired/signals.csv)、[集中度](results/paired/masks.csv)、[三支动作](results/paired/directions.csv)、[端点](results/paired/endpoints.csv)及[原始数量 · gpu41](results/README.md#f1860)。坐标均从零起，按风险、掩码、动作、风险门状态排序。风险在 45 个实测门上判断。`t_sample` 为实际读数，单点的 `t_closed` 为兼容列，与该值相等。相邻状态只表示离散顺序。低于阈值使用 L，否则按掩码选择 U 或 B。
- [主表](results/paired/scopes.csv)给出从原样至重抽各级分母。同门换动作 `matched*.csv`含两侧独有结果。[动作](results/paired/actions.csv)和连续实测位置 `spans*.csv`使用同一索引。`results/paired/over_half_*.csv` 保存所有主对照过半位置的风险、掩码、动作、单删余量标记与三库同抽计数。相同 `score_code` 表示三库校准与测试的逐图 FP64 分数全同。
- [公共参照](results/comparison/panels.csv)含 24 项与 24 加六项的分组最高值和坐标，两列分别选点。代表位置 `representatives*.csv`同时给出两套数字。公共过半的实测序列 `support*.csv`按公共参照同次过半的相邻实测状态分组。`worst` 为逐点最低胜次，`public_intersection` 要求整段在同一次抽样中都过关，逐库做逻辑与再取最低。预定窗 `windows*.csv`计入原样未完整的失败状态，空白表示未满足计算条件。
- 静态参照全轮相同。分别是两种低档 X_RO_2_LR、X_RO_2_FO，两种集中动作 X_OO_8_FR、X_OO_8_FO，及 A5_side_3、A5_side_5。`common/<库>/counts.npy` 的第二列保存追加静态对照后的同次胜出数，`observed.npy` 为原样通过标记，`bits.npy` 使用大端位序存 2,000 位。同库先按索引 `slots` 回映再比较。额外六项仅在原样和每抽对照时加入，无重新定义原 24 项的 12 种读法等筛选。

[同门四臂](results/comparison/same_mask_effects.csv) 仅在四臂均完整的共同支持上比较，顺序固定、仅变 L、仅变 U、两侧都变。交互量为最后一项减两种单改再加固定。`new` 为只有两侧都变才过半，`lost` 为前三者中有过半且最后未过半。使用原位置数，有重复对照臂。阈值宽度只能按离散门计。
