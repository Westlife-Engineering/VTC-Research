# P52 两个 U 动作的视觉选择特征

F155 的 `X_OO_8_FR` 与 `X_OO_8_FO` 共用基准多样性和异常信号、λ=8、固定抑制幅度 0.1。FR 的 C 使用候选逐步秩变换，FO 的 C 使用基准形式。特征提取读取历史签收保存的视觉选择，可供检验在两套选择完成后、单次 Qwen 语言模型前向之前是否有足够信号来选一个动作。[动作矩阵](../grid.csv) · [F155 生产和签收](../stages.py) · [P16 生产和签收](../expanded_normal/en_audit.py)

- F155 按原分区顺序读取三库的全部 16,399 张校准和测试图。核对各签收及其索引 SHA-256、F155 协议、原 E006 祖先和样本顺序。
- P16 按签收库序读取 876 张正常图。两张 toothbrush 先导图按 full 索引复用 pilot 原始回执，逐图核对留一库成员、剔除行区间、P1/P5 祖先及原视觉映射。
- 每条压缩回执按签收索引核对文件长度及 SHA-256。两动作的 `selected` 为升序唯一栅格行，`selection_order` 为相同 192 行的贪心顺序。固定 48×48 patch 网格经 2×2 merger 变为 24×24 栅格，行号 `i` 的坐标为 `(i // 24, i % 24)`。逐行以该几何重建完整及压缩后的 M‑RoPE 位置哈希，并核对 28 层序列长度、KV 形状和字节数。[栅格对齐](../../features6.py) · [两动作记录](../inference.py)
- 特征函数的输入只有两套选择行以及各自的选择顺序。认证阶段使用图像身份、分区和空间映射字段。从压缩回执解析 JSON 时选择字段和历史回答字段处于同一容器，提取器仅访问视觉和来源字段。图像标注、语言 logits、分数、回答文本和生成 token 均不参与计算。

## 特征列

所有距离先以 merger 网格为单位计算，再除以角到角的距离 `23 * sqrt(2)`。带 `delta_` 的列统一取 FO−FR。

| 列 | 定义 |
| --- | --- |
| `swap_24`、`swap_48`、`swap_96`、`swap_144`、`swap_192` | 各臂贪心前 k 步之后，两个 k 行集合的单向替换数 `k − 交集大小`。 |
| `order_hamming_192` | 两条贪心次序在相同位次选取了不同格的次数。 |
| `delta_nn_mean` | 各最终集合中，以每个已选格为中心，求到最近其他已选格的距离，再取平均。 |
| `delta_density_r2` | 对每个已选格，数半径 2 网格格距内的其他已选格，再取平均。 |
| `delta_grid_occupancy` | 将 24×24 网格切成 8×8 个 3×3 块，计算至少有一个已选格的块占比。 |
| `delta_cover_mean`、`delta_cover_p95` | 对全部 576 格求到最近已选格的距离，取平均和线性插值第 95 百分位。 |
| `exchange_distance` | 两臂各自独占的格点到对方独占集合做双向最近距离并取平均。集合相同则为零。 |

## 运行与读取

在 gpu41 本轮 E006 隔离工作树运行。默认使用 4 个 CPU 进程，`--workers` 允许 1–16。命令依次给出小试、正式提取、独立复验。小试校验完整索引和清单并抽查原始回执，正式提取和复验逐图确认原始压缩回执和几何。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/coverage_choice"
"$PY" -B ../operations/control.py run test_cc_features.py
"$PY" -B ../operations/control.py run cc_features.py --smoke
"$PY" -B ../operations/control.py run cc_features.py
"$PY" -B ../operations/control.py run cc_features.py --verify
```

正式目录为 `$R/extension/coverage_choice/features/`，包含 `features.npz` 和 `summary.json`。产物目录整批发布，复验逐字节比较。摘要记录源清单及签收路径、汇总频数、每分区顺序摘要、特征列、脚本 SHA-256 和 NPZ SHA-256。

NPZ 的 `feature_names` 为列序。其余字段共用第一轴，`values` 为 FP64 特征，`fr_idx`、`fo_idx` 为升序格点，`fr_order`、`fo_order` 为贪心顺序，四者均为 `(N,192)` 的 int16 数组。身份字段为 `phase`、`dataset`、`ids`、`groups`、`category`、`image_sha256` 和 `held`。`normal` 对应 P16 LOO，`held` 为产品库中的 0 基序号，校准和测试为 -1。提取保留原图序和原始 `group_id`。

```python
from cc_features import load_features, subset

arrays = load_features()
part = subset(arrays, 'cal', 'VisA', expected=signed_rows)
# signed_rows 由下游已签收的输入提供，每项含 id 和 group_id。
```
