# P5 正式评估出版表

[P5 方案](PLAN.md)登记了 12 个新端点。[统计与机制口径](ASSESSMENT.md)登记了 231 列联合评估、对照族及校准和测试切分。正式表由 [publish_static.py](publish_static.py) 从已经签收的 `static-assess-VisA`、`static-assess-MVTec`、`static-assess-KSDD2` 导出。早期的 [KSDD2 开发表 · gpu41](results/README.md#f0372)和[正常留出画像](results/profiles.csv)按各自切分保留。

## 发布与复验

在 E006 专用工作树的本目录运行。环境脚本会切回工作树根目录，后续命令使用绝对路径。

```bash
source ../../runtime.sh
"$PY" -B "$E6/extension/challengers/publish_static.py" --dataset VisA
"$PY" -B "$E6/extension/challengers/publish_static.py"
"$PY" -B "$E6/extension/challengers/publish_static.py" --verify
```

`--dataset` 可选 VisA、MVTec 或 KSDD2。每库写入 `results/evaluation/<dataset>/`，公用配置写入 `results/evaluation/inventory.csv`。三库一起出版时生成 `results/evaluation/cross.csv`。加 `--verify` 比对既有 CSV 的完整字节，选库时只复验该库与配置清单。缺少正式统计签收时退出。派生表都通过一致性检查后才开始写入，已有文件以哈希核对，每个新文件单独原子发布。单个出版 CSV 上限为 2,000,000 字节。

脚本核对统计、P5 生产和广网格封存。P5 校准首个任务应在统计封存之后，测试首个任务应在本库逐产品校准签收之后。校验每个生产配置、任务表、原始索引、回答分数矩阵、阈值和共享的 64 列。统计接收与父运行、配置、合并分数、校准内容以及两个重抽批次相互绑定。发布程序用原有统计实现复核签收的点值、区间和同图转移，读取已保存的 2,000 次重抽。独立 sklearn 核对通过 [评估入口](assess_static.py)的 `--mode audit` 运行，可逐产品复算正常阈值、计数、AP 和 AUROC。

```bash
p5="$E6/extension/challengers"
export PYTHONPATH="$p5:$E6/extension:$E6/extension/adaptive:$E6/extension/severity:$PYTHONPATH"
"$PY" -B "$p5/assess_static.py" VisA --mode audit
"$PY" -B "$p5/test_publish_static.py" -v
```

## 表的粒度

| 表 | 主键与含义 |
| --- | --- |
| `inventory.csv` | `arm`。原 64 项、广网格新增 155 项、P5 新增 12 项，保持封存列顺序。 |
| `<dataset>/comparison.csv` | `arm`。每库 231 行，含工作点、分母、宏排序分数、相对 AP192 的变化、阈值扰动，以及对原定参考的逐项判定。 |
| `cross.csv` | `arm`。同一套配置在三库的点值、相对各库 AP192 的差和判定。以库名为列前缀，各库独立保留原点值。 |
| `<dataset>/pairs.csv` | `group,arm,reference`。156 行，每行含六个指标的差、区间和同图四格计数。9 个常规参考各 12 行，专家热图 `relative` 36 行，`structure` 12 行。 |
| `<dataset>/interactions.csv` | `contrast,metric`。两项差上差各六个指标，列出四条臂和有向权重。 |
| `<dataset>/families.csv` | `group,metric`。报告族大小、同时区间半宽、有效重抽次数及同时区间严格落在零点两侧的项数。 |
| `<dataset>/by_product.csv`、`thresholds.csv` | `category,arm`。逐产品读出、相对本产品 AP192 的差和严格判定，以及各臂的校准值、排序位置、同分和校准误报。 |
| `<dataset>/leave_one_product.csv` | `omitted,arm`。逐次移除一个产品，在余下产品上重算宏 AP、宏 AUROC、报警数及相对 AP192 的严格判定。KSDD2 只有一个产品，此表不适用。 |
| `<dataset>/coverage.csv`、`localization.csv`、`checks.csv` | 按阳性或微小阳性报告 23 条路径的 32、64、192 格前缀覆盖。另列格定位及每产品与全库诊断。 |
| `<dataset>/receipts.csv` | 可按 `kind` 或 SHA-256 找到统计签收、重抽批次、原始评分、索引、配置、校准、机制缓存和完整签收表。 |

`scope`、`arm_scope` 和 `reference_scope` 记录对照边界。核对 192 格宿主比较时使用 `single_host_192`。三个 `external_map` 端点使用外部热图选格，之后仍读同一宿主的首次回答。`direct` 是 PatchCore224 或 AnomalyDINO672 的视觉分数，`full` 是 576 格输入的 D。[P3 直接视觉读出](../severity/RESULTS.md)另有报告，出版索引保留其原始分数路径。

`micro_tp` 和 `tp` 是严格大于逐产品校准阈值的检出数，`fp` 是误报数。`ap`、`auroc` 按产品等权汇总。`micro_at_05` 是 5% FPR 同点插值微小检出率，`micro_tp_at_05` 是其对应的期望检出数。阈值敏感性字段 `*_lower` 对应阈值减 10⁻⁶，`*_upper` 对应加 10⁻⁶。`same_epsilon` 计三个同步扰动级别中通过 AP192 严格判定的级别数，`cross_epsilon` 计九个独立扰动组合中的通过数。

`*_strict` 依序要求微小检出增加、误报不升、宏 AUROC 不降，浮点比较容差沿用统计器。`*_passes` 将误报上限放宽 +9、宏 AUROC 下限放宽 0.005。`dual` 同时满足 ST 与 AN 的该放宽判据。逐产品判定把宏 AUROC 条件换成该产品 AUROC。判定读取点估计。区间字段由每库每指标的同组配对重抽给出，正常校准独立重抽并重定阈值。AP192 的 12 个对照为主族。三个外部热图的 36 个对照共用 `relative` 族。差的方向为左臂减右臂，误报正差表示更多误报。四格计数中的 `plus` 和 `minus` 分别是左臂独有报警与右臂独有报警，`shared` 和 `neither` 为共同报警与共同静默。

覆盖表的 32 和 64 格只读 192 格选择序列的前缀。回答和 `tp_at192`、`gain`、`loss` 来自 192 格读出。救回与丢失相对 AP192 定义，面积差用最终 192 格及 10⁻¹⁰ 容差归类。格定位的 `usable` 是正负格都存在的图片数，空白表示该组无可计算 AUROC 的图片，或相应诊断没有有效数值。

## 回查单图

按库打开 `receipts.csv`。其中 `path`、`signed_by` 相对 `$R`，即本工作树 `.tmp/e006`。按 `sha256` 校验文件，沿 `signed_by` 读取上级签收。各阶段的 `*_index` 对应原图 ID，条目中有原始记录路径与记录哈希。各阶段的分数矩阵沿 E005 固定图片顺序，`*_accepted` 列出臂顺序与 `order` 指纹。核对产品阈值后可复算单图的严格大于判定，对覆盖或同图变化可继续回读选格序列。底层图片、原始逐图记录、分数矩阵和重抽数组保留在执行目录。
