# P37 全量导出接口

从 E006 工作树运行。正式导出读取已经签收的 P37 扫描、三库逐点核验、逐库索引及配对回执，并核对 P34 重合部分。默认输出为 `$R/extension/signal_range/summary`。完整重算复验使用相同入口，不改写输出。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/signal_range"
"$PY" -B -u test_sr_results.py
"$PY" -B -u ../operations/control.py run sr_results.py
"$PY" -B -u ../operations/control.py run sr_results.py --verify
```

仅核对原生扫描可使用 `--scan-only --output "$R/tmp/<独立目录>"`。此模式所需的回执为 P37 和 P34 的扫描，不读取配对阶段。运行相同命令追加 `--verify` 可复验该目录。另可在独立目录使用 `--output` 试验完整流程。

## 读取

`sr_results.read(fields=None, output=sr_results.DEST)` 返回签收清单与只读 NPY 数组，验证指定文件的哈希。清单中的 `settings` 给出轴名、动作、库、原生条件和对照顺序。目录内 CSV 的分片、行数及 SHA-256 也登记在清单中。

| 数组 | 数据 |
| --- | --- |
| `native` | 风险、CP31 标记、动作、原生条件四维整数计数。直接从原生游程独立重计，包括所有无完整位置的风险轴和方向。 |
| `loc` | 所有完整位置，列为 `risk_index × 29 + cp_index`、动作索引、风险状态、`drop_fp`、`drop_both`。 |
| `offsets` | 每个风险轴在 `loc` 中的起止偏移，空轴起止相同。 |
| `t_bounds` | 每个完整位置的风险阈值开下端和闭上端。 |
| `cp_levels`、`cp_states`、`cp_bounds` | CP31 标记、该标记在 P34 三库联合真实变点中的状态，以及诱导相同决策的开下端和闭上端。 |
| `slots` | 按三库顺序记录逐库原分编号，与 `sr_index` 和 `sr_replay` 对接。 |
| `score`、`owner` | 全点到三库原分组的编号，以及每个编号在原生顺序中首次出现的位置。原分等价要求每个库的全部产品在校准与测试上的 FP64 分数逐位相同。 |
| `counts`、`against` | 按三库同分组存放每库配对计数。分别为 8 个联合字段和 24 个单项字段。 |
| `hist` | 位置或同分组、三库及逐点最小值、4 个联合字段加 24 个单项、0 至 2,000 胜次的精确频数。 |

读取全部位置的每库联合保持率和最低保持率。

```python
from sr_results import read

receipt, a = read(("score", "counts", "against", "loc", "t_bounds"))
wins = a["counts"][a["score"], :, 0]
each = a["against"][a["score"]]
minimum = wins.min(axis=1)
strict_majority = minimum > 1000
```

计数分母是 2,000 次配对重抽。每次在各库重新定校准阈值。`best24` 计同次胜过全部 24 项。`best21` 计同次胜过 21 项。`single_min` 是单项胜次的最小值。`AP192` 仅比较 AP192。`min` 是逐点取三库各自计数的最小值。保留率的阈值以严格大于为准，1,000 次单列。KSDD2 的不适用分面维持 P33 的 `-1`。

## 表格

- `axes` 包含每个风险轴的条件计数、风险真实变点数及取值边界。可用时附完全通过位置的分布、评分去重、最大有限风险阈宽和配对极值。风险轴的 `g`、`k` 与 `feature` 同时标明三者交叉。
- `groups` 包含分组的原生分母、各交集计数和可用的配对摘要。覆盖来源、信号族、特征、尾部 `g`、`k`、层及其两两交互，动作、L/U 组合、B 窗口、CP31 标记，以及尾部参数与动作分组的交互。
- `cp` 枚举标记与真实 CP31 区间。`intervals` 枚举每个风险轴、动作和 CP31 标记内所有完整区间及其单删加强、过半和过半且单删加强子集。相邻完整风险状态合并，风险和集中度端点均来自三库校准与测试的联合真实变点。带无限端点的阈值范围通过 `-inf`、`+inf` 标出。多个 CP31 标记可诱导同一状态，表中保留这些标签。标记之间的未扫状态留空。
- `P34` 保留 3 个旧信号 × 29 个标记的核对记录及 P37 完整位置起止偏移。各切片逐值核对原生条件计数、压缩决策、各库原读数和适用的单删余量。完整模式还逐产品核对原分码本，并逐点核对与 P34 的每库配对计数、单项计数和 2,000 位胜出掩码。重复标记对应的唯一 P34 位置数在清单中单列。
- `criteria` 包含每库和三库最小值的全量配对极值、最高并列数、过半数和分位数。`leaders` 包含三库最低 `best24` 的全部全局并列最高位置和每个有完整位置的方向的一个代表。`floors` 给出原生和同分组两种计数下的多个保持率阈值。

## 已验收输出

[原始扫描与逐库命令](INDEX.md) 的回执在 `$R/extension/signal_range/`。原生 `range-of-risk` 共 2,467 片，按印章 `bc2ff5f1ad022e1ddff971d6b493b64a45aad92dc72d3ca21d4d2c7ee076e777` 重算。各片 `signals/<risk>/cells.npz` 的 `change` 是 u 标记、动作、z 阈值按行主序展平的游程起点，`decisions` 和 `conditions` 为相应对照及交集掩码，`shared` 为风险门实数变点。每个完整位置有 `u,line,state`、删后余量、各库 7 个计数和 6 个排序读数。顺序为微小检出、误报、检出、含等号微小检出及误报、严格大于微小检出及误报、AUROC、AP、同 5% 的微小召回和 1/8 归并后的三种排序读数。主库另有逐产品单删后的微小、误报、AUROC 最弱余量。八张正式 CSV 和 SVG 由以下命令复验。

```bash
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```
