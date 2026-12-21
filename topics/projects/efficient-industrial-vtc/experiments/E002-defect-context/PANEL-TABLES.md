# E002 · 从三起点干预到两批对照

[六项判据](review_hypotheses.json) · [冻结与主表](REVIEW.md) · [同图自动题](AUTO-JOINT.md) · [剂量单列](DOSE-SUMMARY.md)

## 分批导出

[分批程序](panel_release.py)从已核定的[干预聚合](EXHIBIT.md)和自动题同图结果复算。只读 CPU，输出目录每次新建。设计组使用 `design-export-v2`、`design-joint`。复核组改为各自已登记的同源输入。移除与选模重叠的一整对时使用 `design-clean-export`，该项只输出预定敏感性所需的表。所有 SHA-256 均为命令中所指输入的已核定摘要。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
p="$IVT_RUNS/E002/analysis"
taskset -c 110-112 "$PY" -B panel_release.py \
  --tables "$p/design-export-v2" --sha256 "$exhibit_sha" \
  --joint "$p/design-joint" --joint-sha256 "$joint_evidence_sha" \
  --output "$p/design-tables"
taskset -c 110-112 "$PY" -B panel_release.py \
  --tables "$p/design-clean-export" --sha256 "$clean_exhibit_sha" \
  --output "$p/design-clean-tables"
```

输入清单核对每个文件的字节数与 SHA-256。初答、必做重放与同图资格须完整。导出后重算每个有观测的严格生成差、两臂答题转移、共同阈值报警变化及四臂交互。全部变化以 0–1 比例记录，差中差可超出 ±1。原始分辨率、题型和口径见 [E002 计划](PLAN.md)。每图 576 行，`k` 表示相应短集的原行数。变长 B 对照另列实际 `treated_rows` 和 `swaps`。

| 表 | 分母和含义 |
|---|---|
| `coverage`、`balance`、`common-coverage` | 编辑资格、严格匹配和同一实际编辑范围的共同资格。计数基于图，不把三个干预种子当独立样本。剂量的共同范围见单列导出。 |
| `replays` | 各侧题型需要和完成的重放、并列、临界带、不稳定计数。临界带为零，仍检查恰等和翻转。 |
| `baseline-qa`、`baseline-alarm` | 全组初答，短集减同题 Full。严格选择题、严格二元、容许句点和阈值报警分别记。报警的 +2 点检查只对正常图、原短集、全体适用初答做。 |
| `effects-qa`、`effects-alarm` | 干预主层全体适用初答。臂数组顺序与 `terms` 同序，乘以所列符号后求和。严格生成无效仍算错。转移数为三个种子图内平均的等效件数。固定 K 与 Full 减行、短集加行分开。 |
| `sensitivity-qa`、`sensitivity-alarm` | 微小与较大缺陷、共同合格实物、配对两侧、稳定重放及严匹配的主要读出，按实际可比范围列。初答全部稳定时不重复抄录。未核算的缺题数不填零，分母链另见 `primary` 和操作资格。 |
| `joint`、`joint-coverage` | 可见与正常分开，限同图有类型及定位真值的图。两题都对、仅类型对、仅位置对及均错构成完整划分。剂量仅保留各精确范围的端点。缺少人工关系或结构题，该项无法替代正式联合指标。 |

先导检测用 `quick3-export-v2/manifest.json`（`f3c16d054a82d51deea8d27af3e8ee1bc7856f3d64193fe5708120f268c2f93d`）和 `quick3-joint/evidence.json`（`294a7b034513fcdb21c429f712e2128d660bfbca35709bc91b1d73a80746f3df`）。输出 `quick3-pr-v2/summary.json` 为 `dfcea0e0296fbad7d649c30f020374bb4f1175897b29897173b16cb4a02df164`。同一输入上的剂量表 `quick3-dose-v1/manifest.json` 为 `b466e21e0978cdc8a7abd7b9979db12c46b318fdfd8303fff2359a4b52007268`。先导仅作程序核查。

## 跨批核对

[判读程序](decision_tables.py)要求两批完整、题单和作业清单不同、校准相同，并核对设计组主表、两份干预摘要、判据文件及冻结证据。以下 `*_tables_sha` 和 `*_primary_sha` 均指目录内 `summary.json`。复核 Full 控制分数取 [controlscore](CONTROLS.md) 的 JSON。设计组取 [E001 发布文件](../E001-lightweight-routing/results/real-quality/controls.csv)，固定来源清单哈希在程序中。

```bash
taskset -c 110-112 "$PY" -B decision_tables.py \
  --prelock "$IVT_RUNS/E002/review-prelock.json" "$prelock_sha" \
  --design "$p/design-tables" "$design_tables_sha" --clean "$p/design-clean-tables" "$clean_tables_sha" \
  --clean-receipts "$p/design-disjoint" "$disjoint_sha" \
  --design-primary "$p/design-maincheck-v2" "$design_primary_sha" \
  --review "$p/review-tables" "$review_tables_sha" --review-primary "$p/review-maincheck" "$review_primary_sha" \
  --controls "$control_file" "$control_sha" --output "$p/decisions"
```

- `deletion` 先分别列两批、两个预算、三个起点的资格和严格定位差。主判读只取两个学习头共八个区间。反向敏感性看主估计与稳定、严匹配、设计去重后估计是否严格异号，任一方零不记反向，缺数不判断。
- `secondary` 固定 66 格，没有可比读数时留缺。各列合取均是解释性方向检查，未做额外择优。`background` 取精确范围键的并集，既无共同范围也无同题交集时结合两批 `background-coverage` 阅读。只有同范围且家族全成员通过才记录重复。稳定复算见各批涉及的 `background-groups`。
- `alarms` 列全部 24 个分层。阈值适用所有臂，正常图误报界限不用于可见图。`controls` 列可见原题与纯文本、两方向换图、原答对的重排三个筛查。`control-detail` 保留各侧失效与转移。E001 没有在该控制表另记原答无效数，原答另查[质量表](../E001-lightweight-routing/results/real-quality/quality.csv)。用原题正确数乘条件比例还原整数计数，误差超过 1e−5 则报错。
- `local-measurement`。设计组类型与定位在可见实物上分别由 Full 的 11/96、24/86 降至纯文本 0/96、0/86。换图后命中新目标和原目标的次数分别为 104 对 72、105 对 50。换入可见图时只命中 12/96 和 26/86。原答对的题重排后选新正确字母与继续选原字母分别为 10 对 1 和 18 对 1。即使三项筛查都通过，也只能说明有视觉依赖迹象。换图结果受正常选项偏好显著影响，不能据此确认模型会识别特定缺陷。

## 图表复算

[图表程序](panel_figures.py)在同一批内对照[选格复算](SELECTION.md)与干预的独立生成计数，包括两臂所有可见侧读出和正常阈值报警的 Full 一致性。图一保留不同题型各自分母。图二对比删除 D 和删除普通格后的严格定位差及稳定、严匹配点估计。图三列定长可见侧各类操作，两项交互是差中差，补 C 行在 D 在场时计算，B 行只比较自动代理。每格下方列可比件数。颜色表示净差，不表示置信度。不同起点的编辑资格不相同。

```bash
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export IVT_FONTS="$IVT_RUNS/provenance/plot-fonts"
export MPLCONFIGDIR="$IVT_RUNS/tmp/plot-env"
taskset -c 101-103 "$PY" -B panel_figures.py \
  --panel "$p/design-tables" "$design_tables_sha" \
  --primary "$p/design-maincheck-v2" "$design_primary_sha" \
  --geometry "$p/design-geom" "$geometry_evidence_sha" \
  --fonts "$IVT_FONTS" --output "$p/design-figures"
```

`--geometry` 取 `evidence.json` 的 SHA-256，前两项取各自 `summary.json`。复核组同样以本批三份摘要重新生成。各图的输入和输出摘要、渲染与字体版本登记在 `sources.json`。先导用 `quick3-pr-v2`、`quick3-maincheck-v4`、`quick3-geom-v1` 核查，图证摘要为 `a8edbf1c50c69dee6deffd2c5b54508fcb465532713dfb0bf17ef47aa0f36c84`。

## 冻结前回归

独立检查用合成表同时替换去重组的校准和批次，旧入口仍放行。现在要求单独的 `--clean-receipts`，其中 `disjoint_sha` 为 [去重复算](EFFECTS.md) 的 `evidence.json` 摘要。核对原作业、阈值、删整对后的视角和实物数、少去 2–6 题及表内可比上限。全组不变，单独复算仅用于敏感性。另一夹具的可见侧完全缺定位题，原来写死 24 格答题基线的校验误拒。现按重放清单的真值题数逐格核对，允许整侧无某种真值，有题缺答仍拒收。图中缺题不计零分。参见[去重核验](tests/test_decision_tables.py)、[重放清单核验](tests/test_panel_release.py)与[缺题绘图测试](tests/test_panel_figures.py)。

2026-12-21 在 gpu41 用原四对先导收据复算。修正[共同严匹配分母](EXHIBIT.md)并补齐源码和输入核验后，主效果、完整导出、分批表和剂量表的 CSV 以及三幅判读图逐字节一致。原先导清单保留到 `061dd7af31c6a71f2b5bab183e486d6cdb5f11a3`，以下为更新后 `$IVT_RUNS/E002/analysis` 内的清单，均为 `local-measurement`。

| 文件 | SHA-256 |
| --- | --- |
| `quick3-maincheck-v5/summary.json` | `aa88bc37f615ba8eedc6cdcec24b509a07084cd21a1e2c074a0684815674d30d` |
| `quick3-export-v3/manifest.json` | `504ebe85cea393dfd78689bd94f4ff1a2ea970125e1613b1e264fcc452219568` |
| `quick3-pr-v3/summary.json` | `a190d3b858d4e81e6901a9b0a8ef771d5334c62c7b9ecf288e0bb881345debc0` |
| `quick3-dose-v2/manifest.json` | `ad130fdb3a44435229ba9be1f7b878617e6c640bf5575b6d4f7987392d51ab35` |
| `quick3-panel-figs-v3/sources.json` | `253729fdbd8445032ce6dd060db6af0daeb840d82fb021a8ea88591995a21963` |

复核修正后的生产入口用合成 4 对删为 3 对、24 道题删为 18 道走通了 48 格读出。去重批次、校准、作业清单、分母、源收据或原表任何一处被改写时均拒绝。追加核对去重收据对应的 `receipts.py` 和三份效果分析程序与预锁一致。另见[选格缺题核验](SELECTION.md#可复算凭据)。改用 `quick3-geom-v2` 配合 `quick3-pr-v3` 和 `quick3-maincheck-v5` 画图，三图逐字节不变。`quick3-panel-figs-v4/sources.json` 摘要为 `f193b3d0562cd8f505db5d78c1ca33423dd2729d32683617a27effa005b1bc07`。

## 设计组登记

`local-measurement`　2026-12-21，gpu41。`p=$IVT_RUNS/E002/analysis`。按[受理作业逐题回读](EFFECTS.md#运行设计组与复核组分析)执行。四个模式效果、较严匹配、功效、去重分别落在 `design`、`design-tight-v2`、`design-power`、`design-disjoint`。E001 对照清单 `$IVT_RUNS/E001/scoring/design-v1-runs.txt`。较严匹配首版和剂量汇总的[更正记录](MATCHCHECK.md#全设计组缺题修正与独立回读)同时保留。

| 相对 p 的文件 | SHA-256 | 入库结果 |
|---|---|---|
| `design-export-v2/manifest.json` | `b76c48597827d0b59c1ea593b7faa2bd14f2b2e1f4cde164acba4a3e84b7d2e4` | 全部范围与逐剂量详表留 gpu41 |
| `design-clean-export/manifest.json` | `7605ae485f478e2ebbfd65f4e03b0313676f0c1a0b64178d19a437df960c01db` | 仅去重敏感性 |
| `design-joint/evidence.json` | `16d7b8ce1b58a9f1a8cce28d4cdd5f17f3db9b959261c7f7ae147b5aff94a48b` | [两道自动题同图](results/design-panel/joint-01.csv) |
| `design-tables/summary.json` | `4cea00a3b760fd302833ef89ff35463ae72db1f3d1eb778448f554eea63d6a3b` | [96 对实物](results/design-panel/summary.json) |
| `design-clean-tables/summary.json` | `c89c2eac0316d3743db48805b4e0f7aa753c331a707b3130021a136d1fd42d72` | [95 对实物](results/design-disjoint/summary.json) |
| `design-geom/evidence.json` | `ed611a15a457682fd6a50e9106c2a94d5d791a3b6e343b97fb9b93538df21ae3` | [选格与答案](results/design-geometry/evidence.json) |
| `design-maincheck-v2/summary.json` | `d90477f65e06d983485977ddfd20909f34822a5c42ec01a49bc1b0a50a1f2ba1` | [主比较](results/design-primary/summary.json) |
| `design-figures/sources.json` | `e31b6e3ad9faeeb3295dd9f7f240410e67c474ea1ca95cbae7c4131c5940072a` | [三张图](results/design-figures/sources.json) |
| `design-cases/evidence.json` | `b5012731c42beeed64ef02c6eb4f39c3bcb2921fa2e42f56d3b1a184c02ecbae` | [预定哈希取例](results/design-cases/cases.md) |

## 复核组与跨批登记

`local-measurement` · 2026-12-21，gpu41。按[复核收据](REVIEW.md#2026-12-21-复核收据)读入同一封存组。下表相对 `p=$IVT_RUNS/E002/analysis`。末列链接轻量文件，逐题数据与剂量全表留执行端。设计组仅在事先规定的敏感性读出中去掉一对，复核组无交集。

| 相对 p 的文件 | SHA-256 | 内容 |
| --- | --- | --- |
| `review-export/manifest.json` | `2cfbb63cc1f6e95c6c9ba5788df2886c14e67d36eca7b8329cb1968f9000c2c5` | [全干预导出](EXHIBIT.md) |
| `review-joint/evidence.json` | `b1e635d824de4197bf5561c028d1a18e31c245fd4d6a9913a023ab3baa3df06e` | [两道自动题同图](results/review-panel/joint-01.csv) |
| `control-review.json` | `dce157d797ab77cb74d2168d9d22cf9b764229ea9191472a6ad0bf3e6813a2c3` | [Full 对照](results/decisions/control-detail-01.csv) |
| `review-tables/summary.json` | `f4dfbab2e24a0e333a10258547d1e581294bb94c4f21d787d5200eee35a8a22e` | [复核单批表](results/review-panel/summary.json) |
| `review-geom/evidence.json` | `2aef074423b90645a895c0ba5ddf3f435b354b681b789e63858f2a9ef87011c9` | [选格几何](results/review-geometry/evidence.json) |
| `review-figures/sources.json` | `c2cfacdd876b87b006ef54ce92a403a241bbf3ffba01f5611b10fbdb3ae02a86` | [选格与干预图](results/review-figures/sources.json) |
| `review-maincheck/summary.json` | `458626ffac151f9ae437538b4037df1d96c4a7fb4f8f53f8472a1fd2d7ae51e4` | [复核主表与背景组](results/review-primary/summary.json) |
| `decisions/summary.json` | `eceea794a95ef06bafa601de4c86140ac5ef40fc9aad9349c502c531c8aebb6f` | [两批合取与对照](results/decisions/summary.json) |
| `paired-figures/sources.json` | `42a0ffd06039e8a2811a6d909b35a104a5db69fd98bb6e191e45ef4b0c451f33` | [跨批区间图](results/paired-figures/sources.json) |
| `review-binary-shift/evidence.json` | `407a6e45d8f525903be57cda1d756f26f1a99daa18a42eee3b51ff454236d381` | [二元分数和共同阈值](results/review-binary-shift/evidence.json) |
| `dose-both/manifest.json` | `f1b752dac77fb9c9640dda8ccbc6a56acc760cd5580abf8d42e230a36a1caa7e` | [剂量覆盖与示例](results/dose-both/manifest.json) |
| `review-choice/evidence.json` | `b06b640cc05b0b4fac8ebba85dabc282dab46a4179fb6093fd7123d54573f0da` | [选项转移与间隔](results/review-choice/evidence.json) |
| `review-choice-figures/sources.json` | `d46f9bff77f9ea9234a3339d989a53b26b1e56877af4031c688710c72ae2bd81` | [答题变化图](results/review-choice-figures/sources.json) |
| `review-equal-k/evidence.json` | `de820d706f936df743d913cf125b0467793868f5f041d081d0fae6e2b78f2e7f` | [同 K 配对](results/review-equal-k/evidence.json) |
| `review-equal-k-figures/sources.json` | `caf554932446ccce7c8bd5030ba3b88d75a9642983f44a51030cabb6098b3718` | [同 K 变化图](results/review-equal-k-figures/sources.json) |

### 输入对应关系

1. [主表](REVIEW.md)与[展陈](EXHIBIT.md)的 `--effects` 传 `$p/review`，`--match` 传 `$p/review-tight`，分别用两份收据摘要。输出依次为 `review-maincheck`、`review-export`。
2. [同图](AUTO-JOINT.md)与[几何](SELECTION.md)均用 `--runs "$p/review.runs" --scope all`，并传与收据相同的封存清单、预锁、校准及 S0 终点，`--receipts-evidence` 取 `$p/review/evidence.json`。本批独立于 E001，不传设计组题单。`panel_release.py` 取 `review-export` 和 `review-joint`。单批制图取 `review-tables`、`review-maincheck`、`review-geom`。
3. 跨批沿用上文设计组、去重组及去重收据，取 `review-tables`、`review-maincheck` 和 `control-review.json`。两张[跨批图](PAIRED-FIGURES.md)只读 `decisions`。[全剂量汇总](DOSE-SUMMARY.md)并排读 `design-export-v2` 和 `review-export`。
4. [二元分数](BINARY-SHIFT.md)、[选项变化](CHOICES.md)及[同 K 比较](EQUAL-K.md)以 `review.runs`、`review/evidence.json`、`review-tables`、本批题单和预锁为输入。它们是附加描述，未参与封存判据。各工具按原命令改用新输出目录。
