# E002 · 正常图与可见缺陷图的二元初答分数

[计划 §3](PLAN.md)要求并列比较两类图的分数变化。每张图只计一道自动二元题的首次读出。Full 使用 576 行，各原始短集分别使用 192 或 72 行。分数是首个生成位置保存的未舍入 `s = log P(Yes) − log P(No)`，分数越大越偏向 Yes。所有臂使用相同的校准阈值 `τ = −0.8750000298023224`，仅 `s > τ` 报警。恰等计入未报警。读出沿用 [收据口径](EFFECTS.md) 和 [分批表](PANEL-TABLES.md)。

- **分布图**。按输入起点分三列，正常图在上、可见缺陷图在下。Full 在三列使用相同的参考分布。按共用 0.5 分格点绘制累计比例，并在 τ 处保留精确累计比例。阴影内为报警区，τ 上方剩余的比例 `1 − F(τ)` 对应该侧报警率。曲线使用分箱显示，所有表内指标使用未舍入分数。
- **同图漂移和报警**。先逐图计算短集减 Full，再分别报告两侧的均值、中位数和上移、下移件数。同图阈值转移同时给出新增、撤销报警数。正常侧为误报，可见侧为检出，每侧以该批全部图像为分母。均移反映样本上的分数平移，检出与误报同时受原始分布和阈值附近样本影响。
- **图像级排序**。可见缺陷图为正类，正常图为负类。AUROC 对同分正负样本给半个胜次，AP 将相同分数视为同一档。Δ AUROC 以 Full 为基线，按品类有放回重抽同机位实物对 2,000 次，种子为 42。每个重复共享所有臂的抽样次数，正常与可见成员一并抽取。区间使用 2.5% 与 97.5% 分位，只描述该批。每品类仅一对时区间留空。配对设计下正负各半，AP 对这组比例及样本构成有效。

读出可并列显示两侧分布是否一起移动、排序是否变化，以及冻结阈值下检出与误报怎样变化。作为 PLAN §3 的事后描述，沿用原有判据和校准。设计组仍含一件进入 S0 检查点选择的正常实物，其配对一起计入全组。模型与数据版本、提示和初答由已核定的原始作业与冻结题单追溯。重放只用于原收据验证，这里始终展示初答。[S0 重叠说明](EFFECTS.md#s0-选模重叠的敏感性分析)

## 复算

从 gpu41 的 E002 目录执行。临时文件使用 `$TMPDIR`，输出使用新目录。精确源收据与图、表摘要写入输出 `evidence.json`。包含图和两种汇总表，无逐题记录。程序重读已接受的 E002 作业和设计侧 E001 对照，并逐臂核对冻结 `baseline-alarm` 表的图数、均分、平均同图漂移和固定阈值报警四格。[读出程序](binary_shift.py) · [合成测试](tests/test_binary_shift.py)

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export MPLCONFIGDIR="$TMPDIR/e002-binary-plot"
p="$IVT_RUNS/E002/analysis"
taskset -c 93-95 "$PY" -B -m unittest discover -s tests -p 'test_binary_shift.py' -v
time taskset -c 93-95 "$PY" -B binary_shift.py \
  --runs "$p/design.runs" \
  --e001-runs "$IVT_RUNS/E001/scoring/design-v1-runs.txt" \
  --effects "$p/design/evidence.json" df7d9e8a1ce24468c065b589f84678330da5dd603514a785821a7e921b6cc2ee \
  --tables "$p/design-tables" 4cea00a3b760fd302833ef89ff35463ae72db1f3d1eb778448f554eea63d6a3b \
  --fonts "$IVT_RUNS/provenance/plot-fonts" \
  --output "$TMPDIR/e002-design-binary-shift"
```

复核入口接收一批的 `--runs`、`--effects`、`--tables` 与新 `--output`，并使用该批冻结 `--panel`、`--panel-sha256` 和 `--prelock-sha256`。该命令省去设计用 `--e001-runs`。需要本批所有已完成原作业与分批表，预锁检查复用正式收据入口。设计组与复核组均已完成回读，命令参数见上文，两批凭据分列如下。

## 设计组回读记录

`local-measurement`　2026-12-21，gpu41 CPU 93–95，未启用 GPU。完整回读 47 个 E002 已接受作业与 16 个 E001 原始对照作业，计 24 个品类、96 对共 192 张图。真实运行耗时 1 分 4.793 秒，4 个合成单测通过。核查图中阈值、中文字体、两侧坐标范围、六个分面和同图漂移标签，并回读各输出文件的 SHA-256。

同一环境独立重跑耗时 1 分 14.46 秒。以下四个文件与首次结果逐字节相同，已存放在 [results/design-binary-shift](results/design-binary-shift/)。

| `$IVT_RUNS/E002/analysis/design-binary-shift` 内文件 | SHA-256 |
| --- | --- |
| `evidence.json` | `31954800519e5c68b2ec682108397912cda8fdcce86d100e0d9b418728e206f3` |
| `binary-shift.png` | `872ea8d0f03bc996e0387d3ddc6dd62557a0bac57b6f6ff33435db1ae0f210cf` |
| `binary-shift.csv` | `e02347ba480768f9cd1ab1eaf6f9a2905addfed2a8659b27ed001ae11e0bee83` |
| `binary-shift.md` | `03e91bfc46662c43efad4578a6d0ce1892fb33d97e0aa025deb4c6353c7e4fc0` |

Full 的正常误报为 7/96，可见检出为 30/96。逐格 S0 的 192 行短集在两侧的同图平均漂移分别为 +0.685 和 +0.865，固定阈值误报和检出对应 8/96 和 36/96。72 行短集的平均漂移为 +1.517 和 +1.674，误报与检出为 18/96 和 54/96。其图像级 AUROC 从 Full 的 0.730 到 0.767，配对差 +0.038［+0.010, +0.064］。这批图上排序改善与固定阈值误报增加同时出现。Uniform、VisionSelector 两个预算的正常侧均分均上移，可见侧平均漂移为 −0.156 至 +0.246，固定阈值检出为 20–27/96。以上为全设计组初答，复核的独立批次和其他题型需各自结果支持。

## 复核组回读

`local-measurement` · 2026-12-21。[分数、检出、误报、AUROC 与 AP](results/review-binary-shift/binary-shift.md) · [原表](results/review-binary-shift/binary-shift.csv) · [证据](results/review-binary-shift/evidence.json)

![复核组 96 对的累计分布，右列 S0 的正常和可见分布均向高分移动。](results/review-binary-shift/binary-shift.png)

同一冻结阈值下，Full 检出 24/96、误报 6/96。逐格 S0 72 行检出 47/96、误报 23/96，新增 23 个检出，新增 17 个误报，未撤销已有报警。两侧平均分差分别上移 1.691、1.555。图级 AUROC 从 0.6823 升到 0.7160，配对差 +0.0337 [0.0018, 0.0649]。AP 从 0.701 到 0.728。192 行的 AUROC 差为 +0.016，区间 [−0.006, +0.036]。复核组没有重设阈值。S0 两档的正常代价均超过本批预定界限。[两批报警检查](results/decisions/alarms-01.csv)

独立计算核对报警所有两向变化、两侧平均分差、AUC 的同分处理以及 AP 的同分分组。原始二元答案尾随句点，在严格解析下全部无效。容许单个英文句点时答案和 `s > 0` 逐题一致。
