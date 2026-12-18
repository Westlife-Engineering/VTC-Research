# P21g　低风险档 AP 的可复算分解

gpu41 CPU，Tier 3。E006 的 [P21f](../exact_exchange/API.md) 已签收。时间和原始读数以该轮相同 KSDD2 校准、测试、图组、精度、方向和图号为准。首次计算和制表去掉 `--verify`。在 E006 目录进入长任务 tmux 后运行。

```bash
set -e
source runtime.sh
cd "$E6/extension/exchange_precision"
ulimit -Sn 8192
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
check_precision() { "$PY" -B -u ../operations/control.py run "$@"; }
check_precision ep_compute.py test
check_precision ep_compute.py smoke --workers 2
check_precision ep_compute.py run --workers 4 --verify
check_precision test_ep_report.py
check_precision ep_report.py --verify
"$PY" -B charts.py --verify
```

原生目录 `$R/runs/20261218T052847Z-gpu41-e3aff2cf25a542d38dded1de454f9687`，协议 `4f6ac45d409d9153b6f572fa45dd51972cea42f01e0e97d25996172137b596ae`。[tables.json](results/tables.json) 给出 83 个 CSV 的哈希、原表和分母。校验根目录的 `protocol.json`、`accepted.json` 及分片回执。`ep_compute.open_run()` 返回根路径、签收、输入，`read_part(root, receipt, i)` 用 P21f 原方向号 i 取数。顺序见 [directions.csv](results/directions.csv)。`pieces/` 目录名为零基原编号补至三位。

1. 图像按 `queries.json`、`gate`、`truth`、`ap192` 排列。1,004 张图。高档原有 84 个正例、低档 26 个、全库 110 个。真值 0、1、2 表示正常、微小、其他异常。`assignment` 为原高档和低档的交换图号，第 0 行是不交换。其余 49,361 行各一次同真值交换，只用单图组。`matching` 标出 1、2、4、8 档与原始分差严格相同，匹配标准来自每种真值的 AP192 回答中秩。AP192 是一个压缩对照，AP 是平均精度。多列可同时成立。`index`、`prior`、`control` 沿用 P21f 全部 331 方向，`directions` 取其中 31 个原始联合通过者。
2. 每片 `scores` 是两种精度 × 1,004 × 两端。`metrics` 顺序为指派、精度（原分、八分之一）、L/U/W、原位交换后的高档/低档/全库、AP/AUROC。`margins` 顺序为指派、精度、五个差、两指标。五个差依次是高档 U−L、低档 L−U、全库 W 相对未交换 W、全库 W−L、W−U。`flags`、`lost` 取两种精度的共同条件，`precision_flags` 和 `precision_lost` 分精度，末轴是 high、low、both、whole、joint、high_ap、high_auc、low_ap、low_auc、whole_L、whole_U。高低各要求指定端 AP、AUROC 都严格更高，both 要求两档都满足，whole 要求 W 全库 AP 严格胜 L 和 U，joint 要求 both 和 whole。同分容差 $10^{-14}$。
3. `ap_terms` 顺序为指派、精度、五个分数、四个贡献。五个分数为高档 L、高档 U、低档 L、低档 U、全库 W。每个正例按所在同分块末的精度贡献 AP，四个贡献为进入图的贡献、离开图的贡献（正值记录）、两者净差、留在该档的正例贡献变化。全库 W 的直接项指两张交换图自身贡献的净变。`signed_ap` 形成高档 U−L、低档 L−U 和 W 的变化。AP 用实际正例数除算。`intermediate_ap` 的末轴分别先改原高图、先改原低图。`order_average` 则按原高图、原低图分别存两种先后顺序的平均边际贡献。编辑图的顺序归因含对其他图的影响，不等于该图本身的精度贡献。
4. `results/exits` 分开列互斥失格模式和各项失格，`effects` 包括连续差，`attribution` 为全体，`attribution_low_ap_lost` 仅取同一精度下低档 AP 失守的方向与交换，`leave_one_low` 是逐低档参与图删除。优先在原匹配集内给每对、每张原高图或每张原低图分配相同质量，再按条件取子集并归一。`without_557_958` 同时排除两图参与的交换，保持原始图像全集和初始指派。所有量按 0 至 1 存储，AP 差乘 100 得百分点。表中零支持对应未能估计。
