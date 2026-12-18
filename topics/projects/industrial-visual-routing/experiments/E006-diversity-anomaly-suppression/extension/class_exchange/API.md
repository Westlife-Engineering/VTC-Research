# P28e 数据口径与复算

从独立工作树 E006 目录启动 tmux，通过签收校验入口重跑。去掉 `--verify` 为初次计算，`--smoke` 检查四个代表分区。全程 CPU，按原始测试图序复用 192 行的同一语言回答。

```bash
set -e
source runtime.sh
cd "$E6/extension/class_exchange"
"$PY" -B -m unittest test_ce_pairs
check_exchange() { "$PY" -B -u ../operations/control.py run "$@"; }
check_exchange ce_run.py --smoke
check_exchange ce_run.py --workers 8 --verify
check_exchange ce_summary.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```

[设计](PLAN.md) · [实测与判断](RESULTS.md)。以 [P28d](../tail_exchange/API.md) 的 H 和 W 为准。H 高风险内 W 按集中度选 U 或 L，G 全选 U。H 外二者均为 L。P28d 的测试图交换在每个可动块中随机排列较少一侧为锚点，平手用 L，再分别选另一侧未使用的近、远或随机候选。同风险并列时沿候选随机序。每个点、分区及 G 档设置用 42 派生随机流。KSDD2 图组在这里都是单图。

## 交换条件

|表中名称|可用交换|
|---|---|
|free|P28d 的原配对。在相同产品与 G 档中匹配，普通全换组不按 G 分档|
|target|锚点和 free 完全相同。对每个锚点，近和远必须选择与 free 的随机臂所选候选同真值的图。正常、微小、其他异常三类分开|
|normal、micro、other|双方真值相同。分别只在正常、微小、其他异常中重新定锚点|
|positive、all|前述严格同类配对的并集，分别合并两类异常与全部三类|
|same_volume|沿用 all 各方向的锚点和剂量，剔除所有锚点避免反向重复，在剩余的同 G 档对侧候选中放宽类别。保留每档实际换图数|

- G 档为 H 内按 G 原回答从低到高，以同分块左秩划分为 2、4、8、16、32、64 档，`all` 完全不分档，`equal` 为逐值相同。真值与 G 分数均不参与正式推理。每块可配对数的 1/8、1/4、1/2、全部为四档嵌套剂量，分块向上取整。严格配对随机流的派生键在原键后加 0x50323845 与原锚点方向，L 为 0，U 为 1。
- [位置及原分](results/sites.csv) 的 `distinct_routes` 在每个文件内去重。三种策略、四档剂量与多次抽样会出现相同指派。`method` 的 AP、AUROC 是换后减 W，正常、微小、其他异常数是 U 内各类别人数减 W 的对应人数。`contrast` 是左策略减右策略，但 `distance_gap` 是右风险距离减左风险距离，正值表示左侧配得更近。所有抽样按同一序号比较。`rounded` 为 1/8 归并后的指标。`interaction` 用共同交换的变化减两项单独改变之和。
- `changed` 计两个方向实际换过的图。`choices` 是逐步可选候选个数的均值，`same` 是与各自规则的随机对相同的比例。没有配对时两者为零。`route_hamming` 是两策略指派不同的图数。`farther` 为右距离更大的次数，`separated_route` 在此基础上要求不同指派。`above_G` 看原分 AP 胜 G，`above_both_G`、`above_both_W` 同时要求两种精度下胜相应参照，容差 10⁻¹⁴。
- 各点 511 次。`*_total` 等权 13 个中点，次数合计 6,643，另列的 CQ01855 不计入。`above_mean` 计各点内均差大于零的位置数，`below_mean` 反之。`above_lower`、`below_upper` 分别检查 2.5% 分位为正与 97.5% 分位为负。不用这些分位作筛选后显著性检验。[方法 · gpu41](results/README.md#f0430) · [配对差 · gpu41](results/README.md#f0426) · [交互 · gpu41](results/README.md#f0428)

## 原生证据

`$R/extension/class_exchange/assignments` 下 `protocol.json` 列出轴序和签收父项，112 个 `<位置>-<档>.npz` 存实际分配。`scores` 前四维为规则、近远随机、剂量与抽样，末维依次为原 AUROC、AP 和归并后的同两项。`original` 为 G、W。`classes` 末维为三类送入 U 的数量，`diag` 末维为风险距离、改图数、可选数、同配比例。`test_U` 末轴按图序低位优先压位，截到 1,004 图，`H`、`actual`、`bins`、`labels`、`risk` 为原高风险、原 U 分配、原 G 分档、标签与视觉风险。所有 U 集合在文件内按位精确去重再回填。两个 `accepted.json` 的 SHA-256 为

|目录|摘要|
|---|---|
|assignments|`89e5573355c6da8d45899e11d2c205089482c1f085b52dd1f5722d88b003511d`|
|summary|`980f50c833748498e7c678a2ece8764060552202332f3ef79eefc91d874d0692`|

第一次冒烟将带签收时间的父记录与无时间的协议载荷直接比较，签收检查拦截。保留父记录原始字节与哈希，改用生成该记录的 `fixed(..., True)` 复核除时间外的协议字段。第二次冒烟、正式计算、112 组逐数组重读、七张 CSV 及图形复算通过。
