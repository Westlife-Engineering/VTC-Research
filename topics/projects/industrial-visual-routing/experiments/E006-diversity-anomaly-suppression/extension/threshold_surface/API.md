# P34　全量记录与复验

gpu41 的 E006 独立工作树。$R 下的原始文件、编译物和重抽矩阵留在机内。以下按依赖列出复验流程，使用已签收文件。首次生成时去掉各处 `--verify`。原生扫描的协议号为 `3c7dc428e4d41d815b847425a3c6b6682afaaa6fea7cb612804b7757d8aaff57`，索引为 `dbcbd49351a26be0bb726c66dbfffc997458b94d41955062e88d2b64a1cdd160`。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/threshold_surface"
surface_recheck() { "$PY" -B -u ../operations/control.py run "$@" --verify; }
surface_recheck su_run.py seal
surface_recheck su_run.py run --workers 22
surface_recheck su_index.py seal
for dataset in VisA MVTec KSDD2
do
    surface_recheck su_index.py "$dataset"
    surface_recheck su_replay.py paired "$dataset" --workers 4
    surface_recheck su_replay.py joint "$dataset" --workers 4
    surface_recheck su_points.py "$dataset" --workers 3
done
surface_recheck su_ranges.py
surface_recheck su_results.py
surface_recheck su_intersection.py
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u charts.py --verify
```

## 数据顺序

- `su_run.open_grid()` 返回目录、回执和真实变点。按 `su_run.tasks(axes)` 顺序读取 `su_run.read(grid,job)`。每个 `surface/*/cells.npz` 以一个风险、最多 96 个连续 u 档为块，行顺序为局部 u、方向、t。`change` 给每段首位置，下一段之前值不变。`decisions` 低 24 位是逐对照三库同时胜出，上方三组 12 位为 AP192、旧 12 项和全部 24 项的各读法。`conditions` 按低位至高位为 all12、spare、iso、omit27、adverse、spare_iso、all12_iso_omit、spare_iso_omit、drop_fp、drop_both。仅原样通过 24 项才计算后续位。`counts` 按 [su_grid.FIELDS](su_grid.py) 分组。
- `u,line,state` 给完整通过的每个点。方向顺序为两类低和集中背景分别配 ST、1×1、3×3、5×5。每库 `_counts` 依次为微小检出、误报、全部检出、含等号微小检出与误报、严格微小检出与误报。`_rank` 为 AUROC、AP、等误报微小召回及其 1/8 归并版。主库 `_minimum` 对 24 项删任一产品后逐指标最小余量，三列为检出增加数、误报减少数和 AUROC 增量。置 1 的 `drop_both` 还要求单删均至少多检 2、少报 1。
- `su_index.read_index(dataset)` 的 `index` 每行一个产品，前 24 列对照，后接全部位置的产品分数组编号。`codeXX` 为每个产品唯一逐图分数的码本。`slots` 对应同库分数组，`owners` 为每组最早代表。`su_points.check(dataset)` 的产品表可还原每组原始读数。`su_replay.joint.read(dataset,['counts','against','mask'])` 为同库去重后 8 种计数、24 项单独计数及 2,000 次全部 24 项通过的 250 字节大端位图。按 `slots` 取回每个位置。重抽涵盖校准与测试，阈值逐次重算。
- `su_ranges.read()` 校验并内存映射 `$R/extension/threshold_surface/ranges`。`loc` 五列为风险序号 × 16,398 + u 序号、方向、t 序号、drop_fp、drop_both。风险顺序 MS0296、MS0297、MS0298。`route` 按所有图实际所用的动作去重，`score` 按三库全部产品逐图原分去重。`n_high` 与 `n_upper` 记录进入高风险与其中集中分支的图数。`weak` 为逐库同时超过 24 项的最少次数。`radius` 与 `strict_width` 为风险轴邻域诊断。阈值落在左开右闭区间。
- 公开表位于 [results/paired](results/paired/)。`rectangles` 算各点分别达标的最大矩形。`same_draw_tests` 计算原矩形同抽交集。`same_draw_rectangles` 重新求同抽合格的最大矩形。`over` 为严格大于的次数，分母均为 2,000。`method=area` 使用真实阈值面积，`cells` 使用状态数，`scaled_width` 使用 min(1,000Δu, 100Δt)。`majority-*.csv` 为全部严格过半位置。

原始日志在 `$R/extension/threshold_surface/*.log` 并有配套返回码。`box-tests-01` 的有限边界及顺序反例在 `box-tests-02` 通过。`ranges-01` 原要求所有位置都使用三支，实际有 180 个位置没有分散支，按实际动作合并后 `ranges-02` 通过。未改任何样本、读数或通过条件。
