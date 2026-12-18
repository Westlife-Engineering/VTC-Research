# P28 数据与复验

[设计](PLAN.md) · [重放](REPLAY.md) · [判断](RESULTS.md)

## 阅读顺序

- [gates](results/gates.csv) 用 P9 正常参考标准化的信号，H13 恒真。[signals](results/signals.csv) 分原 merger、正常中位数与 MAD 标准化的 merger、8/16/24 块及加入 merger 的均值。CP 是正部降序前 k 与前 m 的累积和比。[directions · gpu41](results/README.md#f0462) 的行号 row 在 1,274 对内从 0 起，HF 为 P26 编号。X 的 D 取原 O 或残差 R，A 取原 O、第 16 块 M 或 AP 权重，随后是 λ。Z 关闭、F 固定 β 0.1、L 线性终值 0.2，最后 O 或 R 为原 C 或排序 C。K_k 表示残差中用全库最近 k 行。端点超出交叉格时，变化列可为空，不能据此认作只动一个因子。
- [inventory](results/inventory.csv) 各自的轴长包含正无穷。集中侧按 H 且 CP≥u 选 U，分散侧按 H 且 CP<u 选 U。H 假则选 L。不同读法沿用 [P27](../risk_panorama/API.md)。同产品严格大于正常校准经验 95 分位。原分对 24 项，VisA 和 MVTec 分别是微小检出严格多、误报不增、宏 AUROC 不降，KSDD2 是全异常 AP 提升。[去重](results/masks.csv) 比较两次实际回答来源，用全部校准和测试图的逐位掩码和反向，包含常量。中间区间在每个 H 的全部触发图中两档各占至少 5%。
- `results/panorama` 覆盖原生状态。`summary` 按条件分组，`cells` 按 H、CP 和集中或分散，`directions` 按有向对，`lambda` 保留预设 λ 对，`all_gates`、`gated` 为原 H 统计，零命中按方向表查。`histograms` 汇总每对照、赢的对照数和单删失利，`distinct` 按最终选路合并。`new24` 和 `new_full` 是同一端点对 G 未通过、W 通过。`improve_H` 是相对 G 独立通过两大库微小、误报、AUROC 与 KSDD2 AP 的原分判据，未要求 G 过全体。`full_improve_H` 与完整交集同时成立。精简状态仅存 raw 通过者，`raw_improve_H` 是其中优于 G 的部分。
- `results/replay` 由 `locations` 的 1,889 个出现位置，经过 `aliases` 对应至 `columns` 的 10,752 个去重分数列。W 为当前，G 为只用 H，J 在 H 内调转集中侧和分散侧，Rev 对同一选路交换 L/U。Lambda 与反向固定所选图，改为低档到高档只切 λ 的主见证。Bm 使用低端回答加选高端时的同产品正常留一均差。多列分数完全相同仍可对应不同选路。`overview` 中 *_best24、*_AP192、*_beats_* 是各库 2,000 次配对重抽的通过次数，extra_fp 为单删每次均至少少报一张，extra_both 再要求每次至少多检两张，二者都先要求完整。各库 `quality` 存全部列的数值与诊断，`summary` 是 1,889 点及全部同库比较对象的计数。`paired` 报 W 减对手的原分差、重抽分位数，best24 逐指标在每次单独选最有利对照。`alerts` 包括微小与其他异常的救回和丢失，正常的 gain 是新增误报。upper 只按 W 的实际档位。`products-*` 和 `omissions` 为产品读数、对称单删的最差对照裕量，误报为对方减本方。
- `results/normal_median` 包含全部 624 个组合的两个方向、1,274 对和单列的 CP15。`passing-*` 列出每个原分胜出。`results/frequency` 的 `cases`、`strata` 固定观测位置、分区和频数，`summary` 中 joint 表示三库同时发生。`gain` 表示三库都优于 G，与 `full_gain_over_G` 的从不过线到过线不同。`effects` 为 W、Bm、G 的成对差。重排按产品、库与分区在 H 内随机统一选择图组，给定切换总图数，对可行图组子集等概率有放回抽取 511 次，原样另作第 0 次。

## 存盘与位序

`$R/control/concentration-response-id` 中编号定位 `$R/runs/<编号>`。`inputs.npz` 记录视觉触发、集中度、正常参考中位数。`cells/Hxx-CPxx` 的 `axes.npz` 各库及三库合并的升序右界，下标 j 为状态 (z[j−1],z[j]]，首项左界负无穷。本库状态为 `np.searchsorted(本库右界,共享右界,side='left')`。每格 20 个 NPZ，文件名为有向对起点，配套 JSON 的 stop 不含。前 n 行集中侧，后 n 行分散侧，n 为本块有向对数，最多 64。

1. 每库 counts 沿方向 × 本库状态 × 7，依次为原微小检出、误报、全检出、归并含等号微小和误报、归并严格微小和误报。rank 的 6 列先原始后按 `rint(8x)/8` 归并，分别为宏 AUROC、宏 AP、等 5% 微小召回。first 和 values 是按行展平的游程起点和值。两大库的五列为三种报警组合、两种 AUROC，KSDD2 为两种 AP。每列 24 个对照位，顺序见 panels/accepted.json。KSDD2 近同分在扫描中精确比较。
2. joint 游程的前 3 列分别是 AP192、原 12、全部 24，每项有 12 位对应 3 种报警 × 2 种 AUROC × 2 种 AP（最后维变化最快）。第 4 列为原分逐对照位。extra 为新增原分、新增完整、改善 G、完整且改善 G。line、state 为原分过全部 24 的局部行和共享状态。diagnoses 顺序见下段从 raw 起的前 12 列，failure 按两库各自字典序产品为低位优先，1 代表失败。
3. `$R/extension/concentration/panels` 的 624 个面板按两侧 × 1,274 × 23 存 counts、runs、middle。依次为 AP192、previous、raw、all12、spare、iso、omit27、adverse、all12_iso、spare_iso、all12_omit、spare_omit、all12_iso_omit、spare_iso_omit、retain26、all12_26、spare_26、spare_iso_26、host21、上述四个 extra。all12 过全部读法，spare 另在各报警读法均至少多检 2 少报 1，iso 和 omit27 分别为原分过全部对照且满足两库同 5% 误报的微小召回提高、所有 27 次对称产品单删。spare_iso_omit 即完整交集。retain26 允许失败一次。adverse 用最不利读法对最有利对照。host21 从 24 项去掉 DINO192、PC_MAP_1、PC_MAP_5。cuts 的每行为侧别 × 1,274 + row、列、首尾共享状态，首尾均含。`line, state, flags` 为过原分的全部状态，低 12 位为 diagnoses，后四位为 extra。
4. `$R/extension/concentration/normal_median` 各格面板有两个方向、1,274 对的全部读数和位，末加 worse_H、same_H、mixed_H、lost24、lost_full。`frequency` 每库每观察点含 512 次 × W、Bm、G，1/8 位序、产品计数、对照、校准与测试实际指派位均在 protocol.json 中列出。`replay/mask.npz` 的 selected 保留原 W 的档位，column_mask 可能因端点重排反向。分区顺序见对应签收件。
5. `concentration-replay-<库>` 登记目录的 readout.npz 有质量、产品、单删、标注与完整分数。`concentration-draw-<库>` 中 draws.npy 按六指标 × 含原样 2,001 次 × 列分块。六指标依次是微小检出、误报、全检出、宏 AUROC、宏 AP、等 5% 误报率微小召回。`$R/extension/concentration/paired` 有逐个对照的点值通过与重抽胜次、详细区间（差、下界、上界、正差和同值次数），以及两者都报、两者都不报、仅 W 报、仅对手报和后两项中高档子集的数目。各库元数据给出名称。

## 校验

主扫描 `957e9920e3ac2c8c8f64742591c65c51db649ae858b0bf122cb001afe4461463`，重放 `ae63a5020baeaca24929288f3f9c22753bb02f29c95a850457df2df3c02f96c9`。长任务在 tmux 运行，原始登记分别在主扫描、取点后重放前执行 `cp_run.py seal` 和 `cp_replay.py seal`，再按下列顺序执行无 `--verify` 版本。日志见 `$R/extension/concentration`。

```bash
set -e
source runtime.sh
cd "$E6/extension/concentration"
run_cp() { "$PY" -B -u ../operations/control.py run "$@"; }
run_cp cp_run.py run --workers 14 --verify
run_cp cp_masks.py --verify
run_cp cp_reduce.py --workers 10 --verify
run_cp cp_publish.py --verify
run_cp cp_median.py --workers 14 --verify
run_cp cp_choices.py --verify
for library in VisA MVTec KSDD2
do
  run_cp cp_replay.py "$library" --workers 10 --verify
done
run_cp cp_stats.py --verify
run_cp cp_frequency.py --workers 8 --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```
