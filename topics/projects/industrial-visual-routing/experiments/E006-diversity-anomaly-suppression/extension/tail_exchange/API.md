# P28d 数据说明与复验

[计划](PLAN.md) · [结果](RESULTS.md)。从 E006 目录的 tmux 会话运行，保持原始证据只读。下列命令去掉 `--verify` 为首次计算，签收后重算核对。

```bash
set -e
source runtime.sh
cd "$E6/extension/tail_exchange"
verify_exchange() { "$PY" -B -u ../operations/control.py run "$@"; }
"$PY" -B -m unittest test_tx_pairs test_tx_run test_tx_restore
verify_exchange tx_restore.py --verify
verify_exchange tx_run.py --workers 10 --verify
verify_exchange tx_summary.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```

沿用 [P28c](../tail_reassignment/API.md) 的 H、L、U 和实际改路 W。同一张图的回答来自实测的一个 192 行端点。G 在 H 内全用 U，H 外用 L。W 在 H 内额外看集中度。KSDD2 按 G 的回答分档及借助标签进行的还原只作离线归因。分数仍按正类回答与负类回答的原始差值计，每产品正常校准取升序第 ⌈0.95n⌉ 位，严格大于才报警。

## 文件和指标

- [位置](results/paired/inventory.csv) 给出 13 个区间中点及另列的 0.35。后者不进 13 个点的合计。[分层 · gpu41](results/README.md#f5208) 中 `size` 只计 H 内的组员，`changed_*` 同时计入两个交换方向。每块先配对最少的一侧，配对前缀向上取整。每个点每个库的分区与秩档独立派生随机源，策略间共享组次序。随机配对本身也约束剂量和产品。风险距离按参与的图数加权。
- [库和分组均值 · gpu41](results/README.md#f5213)、[逐产品 · gpu41](results/README.md#f5214)、[合计](results/summary/total.csv) 是换后减原 W。微小、误报、全异常、其他异常是图数。库级 AUROC 与 AP 对产品等权，同 5% 误报下的微小检出按全部微小数归一。产品级 `micro05` 为插值图数。`primary` 对两主库取 AUROC，对 KSDD2 取全异常 AP。`w_stronger_upper` 计 511 个差值的 97.5% 分位仍小于零的位置数。`retained` 在两主库表示删除该产品仍通过原分约束的次数。另可查[同抽样策略差 · gpu41](results/README.md#f5211)，方向为左列减 `against`。
- [联合表](results/summary/joint.csv) 按抽样序号在三个库取交集。`raw` 要求对全部 24 项本地压缩对照，两主库分别微小检出更多、误报不增、宏 AUROC 不降，KSDD2 的 AP 严格更高。`full` 还需 12 种读法、至少多检 2 少报 1 的余量、同误报率下的微小召回和 27 次产品单删通过。`over_G` 和 `over_W` 只对指定参照比较原分。两项共同通过次数另列。`calibration`、`test` 各只换一个分区，`both` 同时换。未指定档数时 `all` 指 H 内不按回答分档，剂量 `all` 指各块换完可配的组。
- [正常还原 · gpu41](results/README.md#f5210) 对不同状态完整列出有效图数、组合数、最差 AP 与增量的浮点和精确有理数、最差图组。同分整块计精度，最差并列按从 0 起图序的字典序取首项。相同的原分或 1/8 归并分数向量复用同一枚举。`group=better` 为 638 个不同状态。

## 原始分区

工作目录 `$R/extension/tail_exchange`，各子目录 `accepted.json` 文件的 SHA-256 如下。

|子目录|摘要|
|---|---|
|paired|`ba1d6cbe610297265dd847fbc068d535e9f61a1416a946d4fec955dd2fb6ac08`|
|restore|`7990297a144404ae6936e1a100e959dce0819bde660d99a52350610d81fe8aaf`|
|summary|`ef54504e05cf4d0e22a186f7b5c3fd41861550ea22ac882e32f9540b8755a95d`|

`paired/protocol.json` 列明 24 对照顺序、13 指标、四档剂量和六项条件。`paired/<库>/<位置>-<档>.npz` 有 140 个文件。`scores`、`products`、`flags`、`bits`、`omit` 前四轴依次为策略、剂量、抽样、分区场景。`scores` 是原读数，`products` 另按产品名排序，`flags` 按六条件，`bits` 是 24 对照原分位图，`omit` 是逐产品单删。`original`、`base_products`、`base_cuts` 首轴为 G 和 W。`cuts` 是交换校准后的产品阈值，单换测试用原 W 阈值。`cal_U`、`test_U` 是逐图低位优先压位，另外两列记录变更图数与平均风险距离。KSDD2 按 G 分档只动测试。`labels` 按原图序以 0、1、2 表示正常、微小、其他异常。
