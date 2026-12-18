# P21f　对应关系与复验入口

Tier 3，gpu41 CPU。全部测试输入与方向沿用 [P21e](../stratum_swap/API.md)，见[计划](PLAN.md)。在独立工作树的 E006 目录运行，长命令放在 tmux。首次运行时先用 `ee_compute.py seal` 固定设计，计算与制表去掉 `--verify`。

```bash
set -e
source runtime.sh
cd "$E6/extension/exact_exchange"
ulimit -Sn 8192
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
exchange_check() { "$PY" -B -u ../operations/control.py run "$@"; }
exchange_check ee_compute.py test
exchange_check ee_compute.py smoke
exchange_check ee_report.py --smoke
exchange_check ee_compute.py check
exchange_check ee_compute.py run --workers 5 --verify
exchange_check ee_report.py --verify
"$PY" -B charts.py --verify
```

## 原始输入和坐标

设计摘要 `3890d0441dd30b39cfc3be7053a715c90cfeb5c5e5b68118e9c2b9ad22b91a82`。[方向](results/directions.csv)的 index 与 [图像 · gpu41](results/README.md#f1357)的 image 均从零开始。原 KSDD2 测试集 1,004 张，累计 49,362 个指派含不动的第 0 个。真值 0、1、2 分别对应正常、微小、其他异常。AP192 是比较用的压缩方案，分档值为它的 yes/no 分差。每种真值内以同分中秩划 1、2、4、8 档，exact 为原始分差相同。原风险分档和两端回答保持冻结。可动图为单图单组。所有交换都各移一张，保持各真值的高档人数不变。`assignments` 既保留高低图号，也列出五种匹配标志，同一交换可能在多种匹配内出现。

原生运行目录 `$R/runs/20261218T044716Z-gpu41-dd1ec310105e40f4952033627f1b199e`，签收与全部 CSV 哈希在 `$R/extension/exact_exchange/{protocol,accepted,tables}.json`。根下的 assignment 与 matching 按上述指派、匹配次序排列，condition_draws 是前轮仅异常重排且正常、微小均未改变的索引，condition_changes 为交换对数。`pieces/000` 至 `330` 是 331 个独立方向。

|数组|形状|顺序|
|---|---|---|
|metrics|49,362 × 2 × 3 × 3 × 2|指派、原分或 1/8 归并、L/U/W、高档/低档/全库、AP/AUROC|
|pairs|49,362 × 2 × 3 × 4|同前三轴，末轴为正负均高、均低、正高负低、正低负高对全库 AUROC 的贡献|
|flags|49,362 × 11|同指派。11 项按 high、low、both、whole、joint、high_ap、high_auc、low_ap、low_auc、whole_L、whole_U|
|conditional_flags|4,242 × 11|同前轮条件重排，147 次不分档及 4,095 次八档|

高档比 U 减 L，低档比 L 减 U。两种读分的 AP 和 AUROC 均严格高于另一端是该档通过，both 要求两档通过。whole 要求 W 的全库 AP 在两种读分下均胜两个端点。joint 取 both 和 whole 交集。差值在 $10^{-14}$ 内按同分处理。全库 AUROC 只供归因。`effects.csv` 先取方向组的**有符号均差**，其中逆向相消时不代表各方向差为零。

## 表的分母

- `groups.csv` 给出各匹配内所有交换，`strata.csv` 包括没有可配对象的层。`grid` 为五项网格仅改 λ 的 180 个有向组合，`scale` 是扩展 λ 的 150 个方向，`all` 合计 330 个。CT4411 单独计。`all_truth` 含三种真值。`observed` 为原方案通过方向数。higher、equal_count、lower 与其比较。any_loss 数有原胜方向退出的交换，equal_count_turnover 数总数相同但有替换的交换。
- `exchanges/<组>/<匹配>` 含原指派和该匹配下所有交换。joint 的通过、丢失、挽回按字节十六进制保存。从首字节最低位开始。grid、scale 和 CT4411 用 group_index，all 用 all_index。`direction_response`、`image_response` 分方向和图列出相同统计，`focus_images.csv` 抽出预定四图。
- `conditional_reference.csv` 与 `conditional_draws` 从前轮取多图重排，仅其他异常可能移动。该对照未固定只换一对。所有表共享同一测试图组，变化次数限于这些实测组合。
