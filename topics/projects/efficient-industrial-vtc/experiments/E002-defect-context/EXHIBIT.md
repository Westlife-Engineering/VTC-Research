# E002 生成效果的轻量汇总

[证据复算](EFFECTS.md) · [聚合实现](diagnostics/exhibit.py) · [测试](tests/test_exhibit.py)

每个独立面板分别运行。先按 [EFFECTS.md](EFFECTS.md) 对同一作业清单独立复算 `effects` 和 `matchcheck`，登记两份 `evidence.json` 的 SHA-256。命令须在新目录输出。设计组去除 S0 选模交集的单独敏感性用 `--disjoint`，删除两个匹配分析参数。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES=''
taskset -c 88-90 "$PY" -B -m diagnostics.exhibit \
  --effects "$effects" --sha256 "$effects_sha" \
  --match "$match" --match-sha256 "$match_sha" --output "$dest"
```

导出逐项检查证据、主摘要及全部源表的长度与摘要，核对两次复算的作业收据、题单、校准阈值、重放带、设计参数和抽样种子。每一项臂均值和每个配对的双向转移用未舍入数重算净差，四臂核对差中差，出表保留十位有效数。表按字节分卷。根目录的 `manifest.json` 登记源位置及哈希，保留全部原表以核查主表之外的逐类与交叉分层。公开表仅含聚合值。

- `coverage` 给出资格和排除，缺人工区域的远部件实验列零。主效果的 `eligible` 已过滤该题型没有真值的视角，不能据此计算操作合格率。此前先导导出会把未单独核算的 `missing_truth` 默认填零，现留空。缺定位真值数对照同层编辑资格、可读象限和严匹配源表中的全体合格行核算。各层有交叉，不能把不同预算、方向、剂量或子组计为独立样本。
- `baseline` 报原短集减 Full，`effects` 报定长干预。总体给出全部可算的配对及四臂交互，同时列三起点共同资格、可见与正常两侧均有资格的主要对比。面积敏感性保留原短集、匹配和交互。领域内标记 `visible` 为本视角可见缺陷，`normal` 为匹配正常实物。
- `dose` 按区域、预算、M、实际起始剂量和完整剂量清单分开，`length` 按 Full 减行或短集加行后的实际行数分开。剂量为该视角实际行数，比例以实际行数除以 K。各档不拼接不同图群。
- `terms` 是有序的臂名和符号，`arms_*` 按同一顺序记录原值。两臂为后减前，四臂为同时存在减各自单独存在再加均无。正确率、报警率和差均为比例，`margin` 为正确项相对最强错误项的优势，`s` 为 Yes 减 No。转移数为同图先对三种子取平均后的等效视角数。严格输出与容许句点分开，`tau` 沿用共同阈值，`zero` 为零阈值。每项给均值、类宏平均与配对区间，空区间表示抽样不足。
- `replays` 为重放覆盖。`first` 保留初答，即使初答不稳也计入。若分母变化才写 `stable`，按 `sensitivity_n` 计算。共同子组还要求同组其他起点或同对另一侧满足条件。无资格不写作无效应。
- 在 `tight-common` 内，`stable_n` 逐起点统计本起点的稳定数，`sensitivity_n` 统计三起点都稳定的交集。原导出给两列都填交集，却保留了各自的不稳定数，使另两起点也可能无法对账。独立复核用两件样本重现。仅 VisionSelector 有一件不稳时，修正后三个起点的稳定数为 2、1、2，共同敏感性均为 1。参见[回归测试](tests/test_dose_summary.py)。初答与重放统计程序保持原样。
- `balance` 为各臂严匹配覆盖及失败原因，`tight` 为本臂严匹配。按实际完全相同的编辑配置求交后，以 `common-coverage` 和 `tight-common` 给出各选择器共同严匹配的分母和主要效果。无交集时只保留资格记录。方向表 `directions` 在同一视角共同分母上查各项全支持和任一反对，零变化不算支持。跨长度方向核对按每一项的实际长度分列。

## CPU 先导核查

`local-measurement`　8 件 Uniform 开发先导，用 `$IVT_RUNS/E002/analysis/{u-proof-v3,u-tight-v3}`，证据摘要分别为 `e3600b55a6d79d13660ab3c72d2317cc2c0290e66a2501a26d44a606295d3c55` 与 `f8b03b8ea32077be197e5fe86287c4260ba82c29171abdae012693d6879631fe`。导出 `exhibit-v3/manifest.json` 摘要 `d56677225a359b4609ad1a76d1af1e4443c2219d789d28fc40db44273c14951c`，含 156 行资格表，48 行基线，498 行定长效果、960 行剂量及 96 行变长效果。只有一个起点，不能计算跨选择器严匹配。本次只验证聚合与基本代数，不能用先导数据推断总体效果。
