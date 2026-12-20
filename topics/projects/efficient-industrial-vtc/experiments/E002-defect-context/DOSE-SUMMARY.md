# E002 邻域 C 剂量汇总

[实验计划](PLAN.md) · [复核判据](REVIEW.md#2026-12-21-判据与复算) · [固定 K 剂量导出](EXHIBIT.md) · [汇总代码](dose_summary.py) · [测试](tests/test_dose_summary.py)

用预先登记的 exhibit 清单 SHA-256 和新目录执行。设计组与复核组各自可发布。双批命令读取两个同协议、独立实物的 exhibit，并生成同范围并排表。正式两批使用在 `7839a0f` 及之后生成的 exhibit。传入的哈希来自各批已有的证据登记。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export MPLCONFIGDIR="$IVT_RUNS/tmp/plot-dose-sol"
export IVT_FONTS="$IVT_RUNS/provenance/plot-fonts"
taskset -c 119-121 "$PY" -B dose_summary.py \
  --exhibit "$design_exhibit" --sha256 "$design_exhibit_sha" --batch design \
  --review-exhibit "$review_exhibit" --review-sha256 "$review_exhibit_sha" \
  --output "$new_output"
```

单独分析设计组时去掉两个 `--review-*` 参数。单独分析复核组时使用其 exhibit 与哈希并传 `--batch review`。开发先导用 `--batch pilot`。加 `--tables-only` 可跳过绘图。绘图使用现有中文字体，也可通过 `--fonts` 指定该字体目录。输出清单记录实际读取的 CSV 分卷、字节数及 SHA-256，发布的每卷小于 840,000 字节。命令结束打印发布清单的 SHA-256 和各表行数。

## 表的读法

- `coverage` 按起点、K、C1、C2 或远部件、可见性列名册、三种子均可交换、排除原因、种子间范围变化，以及可用全部题目的初答覆盖。C1、C2 分别为切比雪夫距离 1、2 的参照格。远部件缺人工标注时保留未实施原因。排除原因可重叠。
- `endpoints` 比较同图最高和最低实际剂量。用相同的 M、最低实际剂量和完整实测剂量向量标识每个范围。预算为原 K，`fractions` 是每一档实际 C 行数除以 K。以 `small_pool=1` 标出 M≤2，即去重后少于四档。M=0 的没有对比项，在资格表查看。每个起点、预算、可见性、题型、比较资格和重放阶段独立列出。同一图可以跨多个对比，不应累加这些样本数。
- `other-pairs` 保留最低剂量对中间档、相邻档和相对原短集的配对值。原短集的实际 C 剂量未包含于这些展陈字段，其 `from_dose` 留空。`available` 是各对比自己可用的图。`common-selectors` 是相同实际范围下的共同选择器资格。`matched-visible-normal` 只报两侧同对均合格的端点。`tight` 和 `tight-common` 分别表示本起点、各起点共用的严格匹配资格。
- `trajectories` 只列至少三档的完整初答轨迹。源程序在固定范围内，用相同题真值资格构造所有剂量对比。汇总仅在从最低剂量到各档都没有缺初答时连接，并核对各档的共同最低臂和可用相邻臂。不同范围、可见/正常两侧和两批实物之间均无连线。`all-dose-overlap-unproven` 表示聚合表无法证明全档共用同一组实物。两档仅给端点。展陈未提供匹配两侧完整轨迹或跨剂量稳定性共同图 ID。
- `comparison` 在两批输出的外层按完整键并排对齐覆盖、端点与完整轨迹。缺少相同的范围或阶段行时，该侧值留空。重放后分母与初答相同时源表省略 `stable`，查该侧初答行的 `sensitivity_n`。两批的估计与区间保持独立。
- `scope_eligible` 是相应资格的操作分母，`truth_eligible` 是其中具有本题真值的图数。普通、三起点共同及两侧共同资格的缺真值数经同范围、同资格的二元题分母反算。两侧共同资格的缺真值数代表配对中未取得两侧真值的数量。严匹配的缺真值数读其明确字段。旧版展陈的默认零缺测列未用于核算。已出题的缺初答、须重放但缺重放、重放不稳分开。`n` 与 `pieces` 分别给该阶段的视角和实物数。
- 二元题用共同阈值下的报警率，可见图为检出率，正常图为误报率。类型与定位用严格正确率。`up`、`down` 对应二元报警新增和撤回，或严格答错转对和答对转错。转移数先在三种子内取平均，可为小数。`before`、`after` 和 `delta` 为 0–1 比例或比例差。表中同时给正确项相对最强错误项的间隔，二元题另给 Yes 减 No。区间沿用类别内按实物重抽的源结果，空值表示缺区间，`interval` 另标退化、含零或方向。轨迹只给相对最低档的配对差区间。

## 核查实际零剂量

名义 `dose-0` 可以有被锁住的参照格。用实际起始行数判断真零，C 计数排除受保护的 R。先用 `available/binary/first` 的精确端点资格与 `coverage` 核齐所有三种子范围固定的实物。若有独立 matchcheck，再核对 `common-coverage` 的逐起点精确范围和各种子向量，补齐范围变化的实物。该表的 `eligible_by_selector` 是操作资格，`tight_by_selector` 是更小的严匹配资格。零剂量可交换以三种子实际最低档均为零定义，并列恰两个、恰一个及均非零。零率分别以名册和操作合格实物为分母。若缺少独立精确范围且种子间范围变化，全面零率留空，仅保留已证实的固定范围计数和未确定数。

## 示例图选择

可见缺陷与正常假干预分别出图。每种题型只从 C1、C2 的 `available/first` 中选一个范围。要求每批均有至少两件实物，在有完整同图轨迹的范围中先选较小批的可比图数最多者，再选两批合计最多者。没有完整轨迹才以同样规则选端点。并列依 C1、C2，Uniform、VisionSelector、逐格 S0，较大 K，较小 M，较低起点及剂量向量排序。单批时合计为本批图数。双批须有相同的精确范围。选择仅用资格与覆盖数量，不看效应、方向或区间。完整轨迹只连接该组实测档。没有合格范围时记入 `figures/examples` 并省略对应图。图的覆盖门槛只服务阅读，不用于显著性判定。

可见定位与类型为邻域解释的首要读出。固定 K 的邻域剂量仍属补充观察。孤立端点、稀疏小池或仅见间隔变化，无法据此推断通用监督价值。

## CPU 核查

`local-measurement`　旧展陈 `$IVT_RUNS/E002/analysis/quick3-charts` 的每侧 4 件实物，在三个起点、两个 K 的 C1 与 C2 都通过三种子真实零剂量核对。远部件无可比操作。每个可用精确范围只有 1 件，先导发布保留其表格并省略示例图。合成两批覆盖了实际非零起点、变化范围的部分零、缺真值、分片，以及相同范围的中文轨迹。合成图仅验证图表输出。

```bash
taskset -c 119-121 "$PY" -B -m unittest discover -s tests -p 'test_dose_summary.py' -v
```
