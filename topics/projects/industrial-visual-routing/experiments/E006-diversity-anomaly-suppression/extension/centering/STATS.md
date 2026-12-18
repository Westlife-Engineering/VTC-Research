# P21 分库统计

`center_stats.py` 以 P21 的 `centering-grid-{ds}`、`centering-assess-{ds}` 双回执为输入。抽样批次按经签收的列顺序读取，逐批校验 SHA-256。使用现有 seed 42、2,000 次配对抽样以及每次抽样重新校准的指标。正式统计入口在 E006 的 `runtime.sh` 环境中按库运行。

```bash
XR="$E6/extension"
"$PY" -B "$XR/operations/control.py" run "$XR/centering/center_stats.py" VisA
"$PY" -B "$XR/operations/control.py" run "$XR/centering/center_stats.py" VisA --verify
```

`VisA` 可换成 `MVTec` 或 `KSDD2`。`--verify` 重算并逐文件校验，同样需要原始签收批次。正常执行也会校验已存在的同名产物。

## 文件与索引

每库轻量结果入口为 `results/stats/{ds}/accepted.json`。回执保存输入与输出 SHA-256、数组位置和每条轴的完整有序标签。大表位于工作树内 `.tmp/e006/extension/centering/statistics/{ds}/`，可用 `np.load(path, mmap_mode='r', allow_pickle=False)`。回执中的数组路径从工作树根目录起算。点估计、逐项和同时区间均保留 FP64。

| 文件 | 轴或内容 |
| --- | --- |
| `contrasts.npy` | 指标 × 对比 × 切换项 × 统计量。对比为 B−L、W−R、R−L、W−B、W−L、A−AP192、正常、其余、交互。统计量为点估计、逐项上下界、同时上下界。 |
| `points.npy` | 指标 × P21 全部原列，包含静态、W、B、R、A。 |
| `products.npy` | 产品 × 原始观测字段 × 全部原列。字段含微小、正常和异常样本数、微小及总体检出、误报、产品 AUROC/AP、插值 5% FPR 下的微小及总体检出。 |
| `cuts.npy` | 产品 × 全部原列，独立校准的观测阈值。 |
| `switch_columns.npy` | 切换项 × L/W/B/R/A/AP192。值是 P21 原列的零基索引。 |
| `normal_products.npy` | 产品 × 正常参考统计 × 切换项，含两端支持数、均值、95% 分位，以及均值差、高端减低端的 95% 分位差、同一图两端差值的总体标准差。 |
| `normal_points.npy` | 正常参考差值统计 × 切换项。三个逐产品诊断按库内产品等权计算。 |
| `omitted.npy` | 删除的产品 × 指标 × 全部原列。 |
| `omit_wins.npy` | 删除的产品 × 切换项 × W/B/R/A/L × L/AP192。 |
| `full_wins.npy` | 切换项 × W/B/R/A/L × L/AP192，使用完整产品集。 |
| `bands.csv` | 每库、每指标、每个对比的同时区间半径，以及可计算切换项数、缺失数和抽样次数。 |
| `wins_*.csv` | 原答 W 对 24 个压缩对照的本库 24 位胜负与计数。位顺序见回执的 `control` 轴。`p22_joint_mask` 是 P22 已有的三库联合 mask。 |
| `omissions_*.csv` | 每个切换项相对 L/AP192 的全库胜负与逐产品省略计数，另列可省略产品数。 |
| `normal_products.csv` | 产品正常参考样本数、本产品 `NORMAL_LOW/HIGH` 所指固定原列、受缺失影响的切换项数。 |
| `static.csv` | 233 个静态原列的六指标点估计，包含全图 D、两项专家和 24 个压缩对照。 |

布尔统计使用 0 和 1，缺失用 `-1`。原列映射的 `-1` 对应未定义的 B/R/A。P21 在 MVTec 的 12 个 I_12 缺失切换上保留 W、L、AP192 及 W−L 的点估计和区间，其他衍生对比在 NPY 表记为 `NaN`。正常参考逐产品诊断保留可用样本，跨产品汇总需要该切换项覆盖本库每个产品。CSV 中未定义的省略计数留空。KSDD2 只有一个产品，删除后没有评估集，全部省略轴为空。

## 复算

每个 metric 的第 0 行为观测，其余行为配对抽样。正常贡献逐 draw 计算 `((B-L)+(W-R))/2`，其余贡献为 `((R-L)+(W-B))/2`，交互为 `(W-R)-(B-L)`。逐项区间为抽样值的 2.5% 与 97.5% 线性分位；同时半径是同一库、指标、对比的所有可用切换项的绝对中心化误差逐 draw 最大值的 95% 线性分位。可用项的同时带使用共同半径。MVTec 的 W−L 家族为 11,186 项，其他家族为 11,174 项。

可用回执 `inputs` 中的 `centering-assess` 实际 run 的 `accepted.json` 找到分批 receipts。批次目录名按 P21 的 `config.block` 和原列零基起点编号，`draws.npy` 的轴为指标 × draw × 批次内列。用 `switch_columns.npy` 及 `derived_values` 可从这些批次重构任意切换的九个对比的逐 draw 值。

逐产品省略使用保留下来的产品及其原阈值。检出与误报直接合计，AUROC 与 AP 按产品等权，`micro_at_05` 由插值检出合计除以对应的微小样本合计。VisA/MVTec 胜负以微小检出严格提高、误报不增、宏 AUROC 不降为准，AUROC 容差沿用 P22 封存值。KSDD2 胜负以 AP 严格提高为准。与 P22 分库格表复核 W 的六项原分、24 位胜负和 W 相对 AP192 的产品省略计数，包含声明重复的 34 个 P8 标签的原分和胜负。KSDD2 的原答胜负同时核对 P22 的精确 AP 并列记录。
