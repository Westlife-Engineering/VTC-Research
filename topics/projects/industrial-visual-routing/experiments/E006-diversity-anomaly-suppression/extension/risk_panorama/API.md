# P27 文件、条件和复验

[设计](PLAN.md) · [重放设计](REPLAY.md) · [判断](RESULTS.md)

## 结果入口

- `results/signals.csv` 是 1,414 个信号，`first` 指向开发、校准、测试七个分区的视觉信号逐值完全相同的首个名字。family、field、level、value 和 threshold 依 [P9](../map_shape/PLAN.md) 解读。以本产品正常整图留一为参照，z≥t 时用高档，反之低档。`directions.csv` 是 550 个有向对，`row` 本轮零基位置，`index` 为 P26 全宿主零基位置，HF 编号为 index 加一。`opposite` 指本轮反向，`reverse` 指 P26 反向。公式端点详见 [155 项交叉](../PLAN.md) 与 [P26](../host_frontier/PLAN.md)。
- `results/panorama` 中 signals、directions 包括零成功者。每条线由信号和有向对定义，按共享门限的状态数计。`populations` 分信号族、输入场、预列子集及方向，`endpoints` 分低档、高档和已登记的公式变化项，空值另归一组。`histograms` 给出与每个对照同时在三库通过的状态数、原分赢的对照数分布、24 项全过后读法和删产品通过数的分布，以及同删某产品的失败数。`omission_intervals` 是三种删产品条件的所有连续区间。`sources` 为原生与精简分片的签收散列。
- `results/margins` 针对 24 项原分共同通过的各个子集。`overall` 取各列跨状态的最小、最大裕量，`*_range` 分信号，有通过者才记。`all12_iso_omit` 保留 1,953 个状态，`full` 进一步过报警余量者。各库检出用当臂减 24 者的最大值，误报用最小值减当臂，AUROC、AP、同 5% 微小召回用当臂减最大值。每种读法均用同读法的对照。`omit_` 先同删，再取每列最不利的产品。数值界限未必在同一对照或同一产品上达到。AP 近同分时整数检验决定是否过线，单看浮点差会误判。
- `results/segments/complete.csv` 每段取中点，`results/edges/curve.csv` 给出中点左右各 0.15 范围内的逐状态曲线。`changes.csv` 比对紧邻左右边界的内外两个状态，`images.csv` 给出这一步变更的校准或测试行，行号均从 0 起，校准图不报测试报警。`results/recheck/first` 是首批七个小数见证、扰动及反向，`complete` 是最终所有中点。`overview` 的 `best24` 表示单库在同次重抽中满足所有对照的比例。分库 `paired` 对照差沿用当臂减对方方向，误报差为负时更好。`retention`、`alerts`、`omissions` 或 `preference` 分别给出每对照胜负、逐组救回与丢失、同删裕度、KSDD2 档内偏好与单图影响。`Bm` 为低端原分加上仅在高档生效的同产品正常留一均差（高端减低端）。它仅用于分析。

## 分片与位序

从 `$R/control/risk-panorama-id` 读运行号，进入 `$R/runs/<运行号>`。`inputs.json` 固定原始来源和样本顺序。`signals/<信号>/axes.npz` 中 `joint` 和三库各自同名数组按升序存该轴各段右界（包括 +∞）。状态 j 是左开右闭 (z[j−1],z[j]]，第 0 项左界为 −∞。三库状态投影为 `np.searchsorted(库轴, shared, side='left')`。门限同值的图不拆开。

每个信号有 6 个数字编号的 NPZ。文件名即 `directions.csv` 行号起点，配套 JSON 给出 `first,stop`，末端不含。各库 `_counts` 为局部方向 × 本库状态 × 7，顺序为原微小检出、误报、全检出，归并含等号时微小检出和误报，归并严格时微小检出和误报。`_rank` 为局部方向 × 本库状态 × 6，先原始后归并，各有宏 AUROC、宏 AP、同 5% 微小召回率。归并取 `rint(8x)/8`。各库 `_first, _values` 为展平游程，方向在前。VisA、MVTec 五列是原始、归并严格、归并含等号的微小与误报联合判定，以及原始、归并 AUROC。KSDD2 两列是原始和归并 AP。每数低 24 位逐位对应 `$R/extension/risk_panorama/panels/accepted.json` 的 spec.controls 次序。

共享轴 `joint_first, joint_values` 同样从零开始，末个游程延伸至本块方向数乘共享轴长度。前 3 列分别对应 AP192、原 12、全 24，每列低 12 位依次为 3 种报警读法 × 2 种 AUROC 读法 × 2 种 KSDD2 AP 读法，最后一轴变得最快，原样在第 0 位。第 4 列为原样逐个对照通过位。`line,state` 存全部原分过 24 项的局部方向序号和共享轴状态序号。`diagnoses` 的 12 列按下段 raw 至 spare_iso_omit 排列。`VisA_held,MVTec_held` 是同删 12 或 15 个产品后的微小、误报、AUROC 裕量，产品按名称排序，`_retained` 是通过数。

`$R/extension/risk_panorama/panels/<信号>.npz` 的 counts、runs、width、longest 按 550 条有向对 × 19 个条件汇总。`segments` 每行为有向对、条件、首状态、尾状态，首尾均含。control、histogram、failed_omit、rules、retained 依上文 histograms 定义。顺序以签收件的 spec.panel 为准。

1. AP192、previous、raw 分别要求原始读法过 AP192、原 12 项、全 24 项。两大库微小检出严格增加、误报不增、宏 AUROC 不降，KSDD2 全异常 AP 严格增加。
2. all12 在 raw 上要求 12 种读法全部过 24 项。spare 再要求每种报警的微小检出至少多 2，误报至少少 1。iso 在 raw 上要求两库同 5% 误报微小召回都超过 24 项。omit27 在 raw 上要求两大库所有 27 次对称单删都通过。adverse 另外用最不利的归并报警对最有利的对照报警，专门查精度风险。
3. all12_iso、spare_iso、all12_omit、spare_omit、all12_iso_omit、spare_iso_omit 取名称中各条件交集，最后一个即本文完整交集。retain26、all12_26、spare_26、spare_iso_26 允许失败一次单删。host21 从原分 24 项中去掉 DINO192、PC_MAP_1、PC_MAP_5 作为补充。
4. 两次重放的 `panorama-{first,complete}-{raw,draw}-<库>` 按注册号取证。原始分、门、质量与删产品在 `values.npz`，重抽批次 `draws.npy` 按微小检出、误报、全检出、宏 AUROC、宏 AP、同 5% 微小召回 × 原样加 2,000 次重抽 × 列序保存。列序见相应 `accepted.json`。KSDD2 逐图删除在 `replay/<阶段>/ksdd2.npz`。

## 复验

从 E006 目录载入运行环境。CPU 长任务在 tmux 里顺序运行。P27 运行签名 `6be9b8c3ddb137d7f46a54f60a0f86618336a19baf66de443a2a48fe86943ba3`。首批及中点重放分别见 `draw-first-v2.json` 和 `draw-complete-v2.json`。

```bash
set -e
source runtime.sh
cd "$E6/extension/risk_panorama"
run_p27() { "$PY" -B -u ../operations/control.py run "$@"; }
run_p27 rp_compute.py run --workers 16 --verify
run_p27 rp_overlap.py --workers 4 --verify
run_p27 rp_summary.py reduce --workers 9 --verify
run_p27 rp_summary.py complete --verify
run_p27 rp_publish.py --verify
run_p27 rp_margins.py --workers 10 --verify
run_p27 rp_edges.py --verify
for section in first complete
do
  for dataset in VisA MVTec KSDD2
  do
    run_p27 rp_sample.py "$section" "$dataset" --workers 6 --verify
  done
  run_p27 rp_results.py "$section" --verify
done
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```
