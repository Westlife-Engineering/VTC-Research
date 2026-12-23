# E002 · 可见缺陷图的背景交换与匿名案例

[计划 §2](PLAN.md)要求在 Full 错而原短集对的图中展示案例，并在全部可比图上估计效果。本工具检查设计组可见缺陷图上的严格类型和定位题。每个起点在 K=192、72 各给出 Full → 原短集的四种转移，缺题或缺成对初答另列。每个题型与起点的 `all` 行包含该档全部纳入的可见图，所有转移行与 `baseline_unavailable` 行加总等于该行。源输出继续以执行端收据为准。见[收据复算](EFFECTS.md)及[判据和复核边界](REVIEW.md#2026-12-21-判据与复算)。

## 固定 K 背景对比

从同一原短集分别移除高相似代理 B 或同量的匹配普通格，再补入同一组普通格。两臂均保留已选的 D 和已记录参照格。B 取自动题的高相似代理，结构保护标注缺失。这个单独对比用于描述自动代理交换，结合 Full 删格、短集补格和反向操作的判读见[计划 §2](PLAN.md)。

`denominators.csv` 对每层和全组使用相同口径。

- `n_views` 计可见图，`n_questions` 计有对应真值的图，`n_baseline` 计 Full 和短集有成对初答的图。
- `n_no_eligible_seed`、`n_some_eligible_seeds`、`n_eligible` 分别计零、部分和三种子均具编辑资格的图。`n_eligible_with_question`、`n_eligible_missing_initial` 与 `n_paired` 分开计有题、初答缺失和具备三种子双臂初答的图。
- 点值使用 `n_paired`，先在图内对种子 42、43、44 的初答平均，再在层内按图等权平均。表内改对与改错以匹配删除为参照。正确图数及改对和改错图数可以是三分之一的倍数，正确率为 0–1，`b_minus_matched_pp` 单位为百分点。无成对初答时点值留空。
- `cases.md` 按题型、起点、K 及翻转方向取候选，按预定的 SHA-256 最小值取一例。哈希输入为固定标签、题型、起点、K 和内部图号，取样独立于编辑资格、缺陷覆盖和干预初答。案例表只展示已保留 D 格数、短集内 B 格数、换格量和两臂初答正确次数。无同类翻转的格标为缺格。

## 已核四对先导

四件可见缺陷及其四件正常配对通过收据复算。输出证据 SHA-256 为 `ea6745efb27485ca5c58ebdfc9bca0eb1541a8970f2aabff1f03bd401bafe456`。下表取自先导匿名案例表。每个方向的候选均为 1 件。

| 起点 | K | 严格题型 | Full → 原短集 | 保留 D | 短集内 B | 两臂换格量（种子 42／43／44） | 删 B／删匹配普通格初答 |
| --- | ---: | --- | --- | ---: | ---: | --- | --- |
| VisionSelector | 72 | 定位 | 错 → 对 | 1/4 | 9 | 4／4／4 | 3/3 与 3/3 |
| VisionSelector | 72 | 定位 | 对 → 错 | 0/9 | 7 | 4／4／4 | 0/3 与 0/3 |

VisionSelector K=72 的四件定位题分别有 2 件皆错、1 件变对、1 件变错、0 件皆对。四件均合格，删 B 和删匹配普通格的严格初答正确率均为 1/4。S0 K=72 的先导定位题没有 Full → 短集翻转，其固定 K 删 B 与删匹配普通格分别为 2/4、1/4。两组先导点值均来自已核设计子样本。

## 复算

从 E002 目录运行。示例使用四对先导及新的临时输出目录。全设计组调用用 `--scope all` 并传入该组已完成的运行清单和 Effects 收据。程序先核对 Effects 证据、名单和 S0 共同终点，再以 E001 已登记的 672 原题收据复核原输入，最后校验 E002 作业退出收据及逐题路径与初答。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
analysis="$IVT_RUNS/E002/analysis"
case_work="$(mktemp -d "$IVT_RUNS/tmp/e002-background-cases.XXXXXX")"

taskset -c 118-120 "$PY" -B -m background_cases --scope quick \
  --runs "$analysis/design-quick.runs" \
  --receipts-evidence "$analysis/design-quick/evidence.json" \
  --receipts-evidence-sha256 9231ab17e0b70bb03be819fa4939deb65e5da0f91f675d7d09e7dd05d43ec918 \
  --e001-runs "$IVT_RUNS/E001/scoring/design-v1-runs.txt" \
  --calibration-sha256 3ab65ab2c575d1b63607988017c2f3abe38bbd43bd711b6010fcbcd054097146 \
  --final-sha256 1c7644a088b819288b5350810f60edbe68c4a705fa7aa93efb1510682b893e67 \
  --output "$case_work/report"

TMPDIR="$case_work" taskset -c 118-120 "$PY" -B -m unittest discover -s tests -p test_background_cases.py
```

`evidence.json` 绑定设计组锁、源 Effects 收据、原题清单、校准、S0 端点、分析源码及两张表的 SHA-256。结果文件以局部计数和对错汇总呈现。先导与全设计组证据通过各自运行清单和范围区分。
