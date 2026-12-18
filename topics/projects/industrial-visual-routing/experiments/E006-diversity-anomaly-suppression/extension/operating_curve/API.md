# P26b　证据复算与数组

从 E006 目录加载 runtime.sh，在 extension/operating_curve 运行。操作只需 CPU。长计算置于 tmux。已有签收复算如下。

```bash
check_curve() { "$PY" -B -u ../operations/control.py run "$@"; }
check_curve oc_compute.py check
check_curve oc_compute.py run --workers 6 --verify
check_curve oc_report.py --verify
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
"$PY" -B charts.py --verify
```

首次先用 `oc_compute.py smoke` 与 `oc_compute.py seal`，其余命令去掉 `--verify`。正式签名 `$R/extension/operating_curve/protocol-v2.json`。日志位置在同目录。`$R/control/operating-curve-id` 指向 `$R/runs/<run>`，即独立复核中的 detail。顶层 accepted.json 绑定 27 份产品曲线、两库汇总与控制顺序。先前的 protocol.json 仅是首次封存尝试，未登记运行。

- `products/00..26.npz` 含 W、Bm 及压缩对照原曲线。按 results/products.csv 顺序，前 12 为 VisA，余 15 为 MVTec。`w` 为 1506 点 × 正反方向 × 两种精度 × 本库误报节点 × 左右极限；`bm` 的首轴限于下文 eligible。`ref` 为精度 × 24 对照 × 节点 × 左右极限。这里的值为插值微小检出数。
- `VisA.npz` 和 `MVTec.npz` 有相同的轴定义。`num/den` 是共同节点的分子、分母。`w/bm/ref` 此处为库内微小总数作分母的召回率。先按产品合计再除以 722 或 123。`eligible` 给出 1,488 个可作均值平移的点在 1,506 行 cases.csv 中从零起的行号。方向依次为正向与反向。精度依次为原始分和最近 1/8。对照按 accepted.json 的 controls。`qualify` 为全部点 × 方向 × 12 种读法均过 24 对照的逐读法布尔值。`ks_stage` 为 eligible × 方向 × 三档，沿用 P26 KSDD2 两档偏好、再要求高档 AP 单删、再要求所有单删，均检查两种精度。
- `*_read` 以 13 列替换节点与左右轴，依次为 p01、p025、p05、p075、p10、p20（1、2.5、5、7.5、10、20% 的右值），a01_10、a01_05、a025_075、a05_10、a10_20、a00_20、a00_100 为 7 个窗口的积分平均。`ref_index` 是精度 × 读数的最强固定对照序号。`ref_win` 在 W 的每个读数统计严格领先的对照数。`bm_min / ap_min / ref_min` 最后一轴为七个区间，取相对 Bm、AP192、全部对照的区间最小差。`bm_width / ap_width` 为超过 1e−12 的横轴长度占比。
- `product_gap` 在 Bm 读数之前增加库内产品轴，表示 W 减 Bm 的微小检出数，含单点与区间均值。`micro` 为微小图分母。`drop1 / drop2` 为删一、二产品后 W−Bm 最差微小召回率差，按实际剩余微小总数归一。`arg1 / arg2` 末尾一或二列为对应的库内产品索引，经 products 映射全局行号。并列留第一个组合。
- 汇总表的 stable 固定取正向原有 12 种读法通过且有 Bm 的 453 点，stable_delete 再取 KSDD2 全单删通过的 80 点。反向仅交换端点，分母、门限和分组不重新筛选。summary 为各指标单独的计数，joint 从左到右取累计交集。both 要求两精度，median 与 width 在此行取两精度中较小者再取中位数。diagnosis 的 main_joint 限附加交集，narrow 为两精度都在 1% 至 5% 整段胜 24 且正向属 stable 的点。各库四张全点表不含 Bm 时相关字段留空。focus、curves、contributions 保留原有五个代表和新增的交集见证。所有召回以 0 到 1 记，contributions 表为微小检出数差。
