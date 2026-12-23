# E002 · 匹配差与较严匹配子集

Tier 2 · 固定设计敏感性 · `workspace-inference`。对已冻结的三种种子逐对核查。每个视角的同一对比须三个种子的所有匹配槽均通过，才进入较严子集。沿用已构造的原臂、对照臂、路径和配对估计。筛选只读取冻结清单中的格号、差值和干预类别，设计组与封存复核组用同一规则，预算、选择器、可见性和种子共用阈值。 [实验计划](PLAN.md) · [冻结构造](EDITS.md) · [配对读出](EFFECTS.md)

## 固定范围

| 匹配槽 | 所有槽均适用 | 额外条件 |
| --- | --- | --- |
| B 及其普通对照 | 边缘深度差绝对值 ≤ 1 格，特征范数差绝对值除以 √3584 后 ≤ 0.10 | 到 D 的距离差绝对值 ≤ 2 格。 |
| D 及其普通对照 | 同上 | 两格的切比雪夫位移 ≤ 4 格。 |
| 近邻 C 及其普通对照 | 同上 | 两格的切比雪夫位移 ≤ 4 格，普通对照距 D ≤ 4 格。 |
| 远处 C 及其普通对照 | 同上 | 两格的切比雪夫位移 ≤ 4 格，到 D 的距离差绝对值 ≤ 2 格。当前自动题组的远处参照因缺人工标注而无合格槽。 |

24×24 网格上，一格是边长的约 4.2%。边缘深度限一格，收紧了原匹配把内侧第 2 至 11 格并入一层的规则。B 的距离上限把原同层配对进一步压到两格内，保留其原定义的严格余弦差。B 的行列差和实际空间位移另行记录。D 和 C 原按象限及边缘层配对，4 格的位移上限把每轴差限制在网格边长的 1/6。普通格距 D 至少 3 格，因此 D 的位置限制允许普通格位于 3–4 格处。近邻 C 控制在紧邻其两圈外的第 3–4 格。析因分别用 D 和 C 的条件核查各自的槽。剂量全曲线以同一组冻结槽作入组判断，实际剂量或偏移量跨种子变化时只登记覆盖和差值。

把冻结的原始 L2 范数差除以 √3584，得到两个行向量 RMS 幅度的差。0.10 对应原记录约 5.99 个 L2 范数单位。此阈值在固定特征尺度上定义幅度容差。逐维差、余弦差和删除后模型变化各有独立含义。上表是先验几何和数值容差，缺额按原分层保留。

## 调用和文件

从与主配对分析相同的已核验逐视角证据流创建独立迭代器。报警阈值和重放带宽来自同一冻结校准。输出使用新目录。

```python
from pathlib import Path

from diagnostics.matchcheck import analyze

summary = analyze(items, threshold=tau, band=repeat_band, output=Path(run_dir) / "matchcheck")
```

| 文件 | 内容 |
| --- | --- |
| `coverage.jsonl` | 按比较、选择器、预算、可见性、缺陷面积层记录全部冻结合格数、较严子集数和失败阈值。已观察的实际长度、交换格数和剂量范围定义精确分层，多重失败可重叠。汇总行给出已输入与冻结分母、原编辑不可实施原因、各已输入选择器均通过的视角数及配对两侧均通过的数量。原 `tight_all_selectors` 在比较名和预算内按视角求交。 |
| `imbalance.jsonl` | 每个覆盖分层的合格组和较严子集，按匹配槽类别给出各维度的有符号均值、绝对均值、单对有符号极值和最大绝对值。先在种子内对槽取均值，再对种子和视角等权平均。行列、边缘、距 D、范数使用普通格减目标格。余弦差沿用目标格减普通格。两格切比雪夫位移本身非负。缺测保留零分母和 `null`。 |
| `effects.jsonl` | 同一目标与普通格操作之差、固定实际剂量的对比及四臂析因。逐选择器和题型给全部冻结合格组与较严子集，沿用主分析的配对转移、选项间隔、初次结果、重放稳定子集及可用的实物重抽区间。两组均区分合格编辑、已有真值和初次缺测。 |
| `common-effects.jsonl` | 按比较、预算、可见性、缺陷面积和准确的逐种子编辑范围记录各选择器的合格数、较严数以及同视角交集。每项对比和题型同时给共同真值、共同初次和共同稳定视角及各选择器独立的配对读出。 |
| `summary.json` | 锁定队列、修订、校准、阈值、网格、分析代码及各输出文件摘要。更新后的 schema 为 `e002-matchcheck-v2`。 |

## 共同紧匹配估计

共同合格视角须在本次锁定的每一种选择器下，针对同一预算和比较，逐种子具有相同的原始行数、编辑后行数、交换格数、析因 D/C 格数和实际剂量序列。共同紧集另要求每一选择器的每个匹配槽都通过上表。输出保留可见异常、正常以及各自的面积层。不同实际剂量或交换范围各自成行。仅运行 Uniform 的快检登记 `insufficient-selectors`。若已锁定两种选择器，交集仅覆盖该两种。三路结论须对应 `selectors` 完整列出 Uniform、VisionSelector、S0 的批次。

- `eligible = missing_truth + with_truth` 隔开编辑可行性与题目真值。位置题没有唯一答案的视角保留在编辑分母，由 `missing_truth` 计数。
- `with_truth = missing_initial + first_n` 只在有真值的视角统计初次缺测。共同初次需要所有纳入选择器和各自的三种子对比臂都有初次结果。各选择器在这一视角交集上计算自己的原配对效应。
- `stable_n` 在共同初次中要求各选择器的对比臂满足相同的重放稳定规则。各选择器使用同一个 `stable_view_ids` 敏感性子集，`replay_audit` 单列各自的重放缺失与波动。两个视角集相同时，`stable` 为 `null`。稳定集空而初次非空时，`stable.n` 为 0。

同一对比可凭 `tight_view_ids`、`truth_view_ids`、`initial_view_ids` 和 `stable_view_ids` 核对分母及原始收据。空的设计分层登记 `no-eligible-edits`，没有同视角同范围的共同合格编辑登记 `no-common-eligible-edits`，各选择器共同合格但无全通过编辑登记 `no-common-tight-matches`。剂量曲线逐种子变化时，若存在共同紧集则登记 `no-fixed-contrast`。按题型另登记 `no-common-truth`、`no-common-initial` 或 `no-common-stable`。v2 的 `effects.jsonl` 保留各选择器原有的宽分层和准确分层，也将从前混入 `missing_initial` 的无真值视角改列 `missing_truth`。该表的初次分母取 `first.n`。

正常图单列，面积层来自其配对可见异常。稀疏分层保留点估计及缺失区间。B 仍是与缺陷行高相似的自动代理，由已混合的视觉行构成。报告仅涉及同一清单内的匹配残差和成对答案差，B 的残余空间位置差仍可能解释观察到的效应。子集比例较低时保留覆盖限制。

## CPU 验证

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 117-118 "$PY" -B -m unittest discover -s tests -p 'test_matchcheck.py' -v
```

专项 9 项、E002 全套 90 项 CPU 测试均通过。测试用合成三路清单和答案检查逐种子范围、同图初次和重放交集、位置真值缺口及空分层，并以合成特征和掩码验证真实编辑清单构造器。真实先导复验复用 [8 件开发组收据](PILOT.md#复验)，将 CPU 汇总命令追加 `--analysis matchcheck` 并换用新输出目录。正式设计组的三路共同分母和效应随完整收据验收。

2026-12-21 · `local-measurement`。gpu41 回读开发先导的 8 个视角和 24 题。与 v1 逐文件核对，覆盖和匹配差两表字节相同，1,902 条单选择器效应保留原值。该批位置题均有真值，198 条共同分层均登记 `insufficient-selectors`。输出在 `$IVT_RUNS/E002/analysis/pilot-u-matchcheck-v2-3bzmwL/matchcheck`，`summary.json` 的 SHA-256 为 `667eb9cc8a32ba9bb2d567d310e988ab3caa0abec09e6d256b568e8b815f8e55`，`evidence.json` 的 SHA-256 为 `96149b7a3df60e49cec18ca208bed6fd5875b6503ad04f13298b6005e6c3bf5a`。

## 全设计组缺题修正与独立回读

2026-12-21，揭封前使用 `design-tight` 导出的剂量表触发 `Missing dose endpoint`。初版逐个遍历实际存在的“对比 × 题型”，同一中间剂量可以在别的范围出现，单独的最大剂量却可能没有任何定位题。逐格 S0、72 行、第二圈的 M=31 只有一件可编辑。三个种子均为 0、1、16、31，原始掩码不满足唯一象限的阈值，题单只有二元和类型。原始设计作业为 `20261220T210158Z-gpu41-688e49562ef5447a937b925a2c92c07b`，`output/db0efeea7b7f624cca04df6dd2257f3c-plan.json.gz`。没有补出任何题目。

[较严匹配入口](diagnostics/matchcheck.py)现按所有工件都有的二元题列举可能的剂量对比，再依题型报告缺真值、缺初答与读出。原算法 SHA-256 为 `840fabd43c2d16d7bcd284824dbbc4d4bcdd810d6b5e6b30e43f877af2087715`，修订后为 `ed3186d63e38b44ae1e32a0ec3f48053bf29cdf7d4ee6e320704b202a57fbc69`。[回归测试](tests/test_matchcheck.py)覆盖仅有二元真值的固定剂量及另一个没有统一剂量的视角。

`local-measurement`　gpu41 的 `$IVT_RUNS/E002/analysis` 下，旧 `design-tight/evidence.json` 为 `1ec74f7adbbbda6739f93c01c8134343f64113e42cb931404a8d804c9fd2fc2f`，新 [design-tight-v2](results/receipts/design-tight-v2/evidence.json) 为 `4689016ceb41f1d6cc5872c4ed37cf65e9593b186f5ec894dee53e7a1d47ee1e`。三份覆盖、共同效应及失衡表逐字节相同。22,244 行原始效应的内容和顺序保持不变。仅新增 4 行空值，分别为全部视角与所属面积组的终点和最后一档步差。合格 1、缺真值 1、缺初答 0、有效 0，较严匹配后合格 0。独立复核回读了该视角的原始清单和题面，核对新旧五张主表 CSV 均逐字节相同。原失败保留在 `design-dose.log`。由 `design-export-v2` 重新汇总的 `design-dose-v2/manifest.json` 为 `4d83c2d0ab72f0859b8e1d5f077a96c5bd2d7c1406204f334058a433e6397cb5`，含 4,824 行端点记录，包含空单元及不同分层，不能当作独立样本数。
