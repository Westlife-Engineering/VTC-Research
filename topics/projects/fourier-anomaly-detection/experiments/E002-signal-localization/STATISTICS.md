# E002 统计汇总

在 E002 目录中运行 `signalops.statistics`。输入目录为同阶段的封存评分及评测清单。`--out` 指定该阶段的独立输出目录。

```bash
python -m signalops.statistics --stage P2a --input "$P2A_SCORES" --out "$P2A_TABLES"
python -m signalops.statistics --stage P2b --input "$P2B_SCORES" --out "$P2B_TABLES"
python -m signalops.statistics --stage P3 --input "$P3_SCORES" --out "$P3_TABLES" --lock "$AUDITED_P3_LOCK"
```

| 输入 | 字段与范围 |
| --- | --- |
| `roster.csv` | 唯一 `uid`，`db` 为 `a2` 或 `real`，及 `category`、`group`、`light`、`kind`、`stratum`、`pixels`、`regions`。`kind` 依图，`stratum` 取组内最高档，档序为 `normal`、`tiny`、`other`。`pixels` 为原 GT 前景像素数。 |
| `images.pkl` | pandas DataFrame。含清单的身份字段，键再加 `arm`、`method`、`ref`、`area`、`hot`。评分列为 `coverage`、`miss`、`region_miss`、`weighted`、`first`、`actual`、`score`、`threshold`、`opened`、`empty`。`area` 和 `hot` 使用百分数，`coverage`、`miss`、`region_miss`、`weighted`、`first`、`actual` 使用 0–1 单位。空阈值和无法计分字段用缺失值。`random` 每图对应 20 种子的平均，`gt` 用于几何参照。 |
| `pixel.csv` | `db`、`category`、`arm`、`method`、`ref`、`ap`。按类将原坐标分数及 GT 精确合并后传入 AP。 |
| `timing.csv` | `db`、`category`、`arm`、`method`、`ref`、`uid`、`ms`、`peak_bytes` 和可选 `platform`。同一比较的计时平台标识应一致，且每 UID 四次。 |
| `catalog.json` | `base` 为基础算子列表。`mech`、`param`、`aux` 分别从基础配置映射到机制、单因素复核及诊断变体。评分矩阵覆盖有连续响应并独立计分的变体。 |

P2b 的 `candidate-lock.json` 保存八个档位和观测权限槽、已选比较、开发支持集、bootstrap 和多重比较设置。执行端在 P3 前封存确认清单、核对与开发的组隔离和历史选择暴露，并在保留上述冻结字段的复核锁中填写布尔型 `confirmation_independence`。只有核查通过时取 `true`。P3 使用锁中的候选、对手和比较数，及该阶段的全量冻结清单配对。`m` 包含冻结后因缺测或退化而无法确认的槽。空槽保留在结果表。

| 输出 | 读法 |
| --- | --- |
| `class_metrics.csv` | 各档位、算子、参考、面积、热点和类别的分子分母及等组权指标。包含微小和全部异常的区域覆盖、首窗覆盖、完全漏窗、区域漏掉/碰到、面积加权覆盖，及像素 AP、图级 AUROC、误开、实占面积和节省窗数。`*_draws` 对随机对照汇集 20 次窗口试验。主指标仍先按每图平均。 |
| `macro_metrics.csv` | 每库类等权与两库等权。计数字段求和，`*_classes` 记录各指标有值的类数。配对推断及排名的完整性按原冻结清单另外检查。 |
| `timing.csv` | 分类别及整组的 P50、P95、峰值内存、计时图数和次数，保留平台。 |
| `rankings.csv` | P2a/P2b 全部基础方法，同档同权限排序。`role_rank` 为频域组和简单组各自的名次。缺测、整清单未完成或类数不足单独标记。相同覆盖和漏窗率时，只有计时平台和四重复 UID 集一致的质量并列组使用 P50，再按编号。 |
| `main_comparisons.csv` | 每个槽的固定窗验证和按需开窗判断。`coverage_weak_class_reversal`、`gate_weak_class_reversal` 标记逐一去除单个微小组不足五的类别后，同一终点差值是否反向。 |
| `paired_metrics.csv` | 差值均为方法列减 `opponent_*` 列。提供两侧均值、整数支持、图/组增减持平、百分位区间和状态。机制、参数、探索面积和参考变化保留各自关系。 |
| `weak_class_sensitivity.csv` | 主比较的覆盖与完全漏窗、门控覆盖及探索覆盖的弱类逐一去除结果。每次重新计算其所在库内的等类权与库间等权。 |
| `normal_group_false_opens.csv` | 按类登记配对正常图及新增误开。独立正常组以组档 `normal` 计，任一图新增误开即记一组。零新增且类内正常图配对完整时，给出 `1−0.05^(1/n)`。 |
| `alternate_reference_comparisons.csv` | 在替代参考覆盖的共同类别上，同时复算同支持的主参考差和替代参考差。M 档固定 M 参考复用主配置。 |

P3 两侧须覆盖完整冻结清单。每项指标在共同有值的类上按图、组、类、库聚合。组为配对重采样单元，类别内按组档抽取，每个比较使用种子 42 重抽 2,000 次。若一个重复中的任何支持类失去全部有效组，该次重采样计为无效。缺失配对、任一库少于两类、少于五个变化组和退化区间单列状态。确认要求主覆盖的 Bonferroni 同时区间下界大于零，且固定窗完全漏窗率观察差不升。门控在双方有校准的共同类中复核，推荐还要求固定窗确认、门控覆盖增加、等权实占面积不增及正常误开观察增量至多 0.02。漏窗和误开的点值门槛用于判定观察结果。
