# P33　全部通过位置的配对重算

[计划](PLAN.md) · [分析](RESULTS.md) · [可读表格](results/paired/) · [原动作和判定](../three_actions/API.md)

## 定位原始结果

索引定义 `8f73fdd2c9e7441bf63485cbe0ed01f54ea0eede3124775ef6c415bfcaaa48ca`。`$R/extension/tri_everywhere` 保存 `index.json`、`extract/`、`points/`、`paired_summary.json` 及轮次日志。`$R/control/<标签>-id` 指向 `$R/runs/<run>`。所有坐标从 0 计数，按 H、CP、方向、状态排序。每个 CP 实数区间左开右闭，按 `≥` 切分。

- `everywhere-index-<库>` 按产品记录 FP64 分数相等的端点代表。`codeNN.npy` 每行对应一个产品的校准加测试分数向量，以逐图端点编号编码。`index.npy` 前 24 列是参照，其余按全局位置寻址。`slots.npy` 把位置对应到去重后的库内列，`owners.npy` 给出首次位置。`offsets.npy` 的 118 个边界覆盖全部 117 个 H 与 CP 组合。不能把库内同分直接等同三库同分。
- `extract/` 保存每个组合的实际状态、完整通过行、阈值网格、余量和精度标记。`points/<库>` 按产品复算 13 项读数及第 14 项阈值。前七项是微小检出、误报、全检出、含等号微小检出和误报、更严微小检出和误报。后六项是 AUROC、AP、等 5% 微小召回及其 1/8 归并版。两主库另有单删各产品后的最小微小、误报、AUROC 余量。完整验证包括所有原生位置，先核对原分再重抽。
- `everywhere-bootstrap-<库>` 按产品、每批最多 2,048 种不同向量，都是 2,000 次 E006 重抽。两主库把微小检出、误报和二倍 ROC 分子依次写入 8、8、16 位，分母另存，逐块验证容量。KSDD2 保留每次 AP 的 FP64 值。`everywhere-joint-<库>` 按库内去重坐标存 `counts`、`against`、`mask`。依次为同时过 24、21、AP192，分别通过微小、误报、AUROC、只因误报未过、24 个单项中的最低胜次数。KSDD2 中间四项填 −1。另两张数组保存各自的 24 个胜次和同时通过的 250 字节位图，先高位。参照标签在 `accepted.json` 的 `spec.reference`。
- `panels.csv` 的 `distinct` 按三个库中全部实际分数去重。`strict` 指每库均严格超过 1,000 次，`strict_length` 是该方向相邻过半位置数，`full_radius` 是走到原完整通过段最近端点的状态数。`over_U`、`over_B`、`over_W2` 比较三种简化臂，`over_W2B` 仅在三项均已通过时测量，−1 表示未测。`drop_fp` 和 `drop_both` 是逐产品删除后的额外余量。`historical` 对照 P29c 和 P29 的每个重抽标签。输入映射、保留样本数、方法与端点的原始定义见 [P29](../three_actions/PLAN.md)。

## 后台只读复验

进入 E006 后从已签收件重算。大矩阵禁止写入 Git。分库可并行，原始读数不需要 GPU。

```bash
set -e
source ./runtime.sh
cd "$E6/extension/tri_everywhere"
run_cpu() { "$PY" -B -u ../operations/control.py run "$@"; }
run_cpu te_index.py seal --verify
run_cpu te_extract.py --workers 6 --verify
for d in VisA MVTec KSDD2
do
  run_cpu te_index.py "$d" --verify
  run_cpu te_points.py "$d" --workers 3 --verify
  run_cpu te_bootstrap.py "$d" --workers 3 --verify
  run_cpu te_joint.py "$d" --workers 4 --verify
done
run_cpu te_results.py --verify
PYTHONPATH="$R/expert/isolated:$E6/extension:$PYTHONPATH" "$PY" -B charts.py --verify
```

`te_index.py`、`te_extract.py` 与 P29 记录建立坐标映射。`te_population.py` 合并，`te_bridge.py` 核对旧标签，`te_results.py` 重排所有切片。需要追溯某条结果时取表中 `position`，用 `te_index.read_index(d, ['slots','index'])` 和 `te_joint.read(d, ('counts','mask','against'))` 各自返回的第二个值查库内列。
