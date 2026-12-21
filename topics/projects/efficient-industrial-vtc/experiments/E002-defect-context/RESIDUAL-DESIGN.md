# 设计组补查 · 评分头变化后，缺陷行与答案的关系是否相似

2026-12-21 · gpu41 · Tier 3 · [E002 计划 §1](PLAN.md#设计组扩样与学习式复验) · [四对先导](RESIDUAL.md) · [原始输入的轮次分析](EPOCHS.md)

## 扩样前的分析范围

这是看到设计与复核主表后的探索性补查。先导中，留 72 行时，局部头与逐格头能按相同交换数比较删 D 的可见图为 0。为检查这个分母和对应方向，将设计组补齐至原定 96 对实物。沿用 4 对先导，不单独增加其权重。不访问封存复核图，不重选进入主复核的权重，不据此改动六项预锁判据。模型训练、候选验收与整类留出遵循 [E003 §4](../E003-real-iad-scorer/PLAN.md#4小规模-s0-训练与停止条件)。

- 全部使用种子 42 第 4 轮的逐格、局部均值残差和全图均值残差三个已冻结头。逐格读已有设计组原件。两个残差头各补 92 对、184 图、542 题。每头全组共 192 图、566 题。每图各题共用同一视觉选集。仅看 672² 单图、末位投影、原提示、同一固定阈值。每题只向 7B 传原始未改写的选中行及题面。
- 补查聚焦缺陷行 D 的移除与补回，同 K 对照遵循原干预器。重点是删 D 相对删匹配普通格的严格定位正确率。并列类型、可见图共同阈值检出和正常图对应区域假干预误报。相同换入或换出行、相同题目、固定三个种子，先对每件实物取均值。各头自身资格、三头都有编辑资格、三头逐种子有相同交换数分开。后两种在同一实物上比较干预差的差，按类别内重抽实物 2,000 次，种子 42。列出空分母、缺真值、完整删除、部分删除和翻转。区间仅描述。相同数量不保证相同位置、相同视觉行或相同上下文。
- 复用先导的完整编辑器和重放分组，避免因删去部分路径影响重放资格。C、B 不在此次跨头效果对比中。两头输出及逐题核验记录留执行端。原始 Full 和原短集与[检查点作业](EPOCH-RUN.md)对齐。若同一输入的生成或选项不一致，先核实再解释。
- [分片入口](diagnostics/residual_design.py)只对 `Panel.selected("rest", i, 16)` 提交，逐头前 12 片各 6 对、后 4 片各 5 对。单卡 3090 单进程，使用已有空闲检查、GPU 锁和外部占用退出机制。分片与卡号不影响选格和题单。CPU 预检通过，见[分片测试](tests/test_residual_design.py)。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
CUDA_VISIBLE_DEVICES='' "$PY" -B -m diagnostics.residual_design inspect
# head 取 local 或 global，part 取 0 至 15，gpu 为当时空闲的卡号
"$PY" -B -u -m diagnostics.residual_design launch "$gpu" "$head" "$part"
```

原件根目录为 `$IVT_RUNS/E002/residual-design/real-jobs`。主程序与先导共用同一个 S0 选模清单和共同阈值，见[先导凭据](RESIDUAL.md)。本次输入目录摘要为 `23aef23296a2e2b0ec73b70846a14428c8dfc94c66ac2acdbcd7ab59b6cce256`。局部头权重 SHA-256 为 `c481da4287fe79eb8e6ee542bb8a56caa85f53d08278970a11f11fe84edfac55`，全图头为 `efa1e5d5180d0cc162d4d72bd671a4b609c44c0a11b96c9b76ed148a28585cd4`。

## 三头配对时的追加重放

已有作业中的每次 D 增删，原规则检查同一头内的 Full、原集、目标和匹配臂。三头间的新比较还要看同图、同题、同 K、同操作、同种子和同角色下是否发生翻转。为这一步取三头共同可编辑的所有图，分别检查目标臂和普通臂。逐种子交换数量相同的子集包含于其中。正常假干预仅比较报警。跨头对比不使用问答真值或答题对错来确定重放。

1. 全组 Full 与第 4 轮三个头原始短集按同题、生成序列、位置和完整选项读出，对齐[独立轮次探针](EPOCH-RUN.md)并检查已有的跨头重放。
2. 对 D 的每组同角色读出检查严格回答、整个生成序列、选项并列、零阈值和共同报警阈值。已在原作业重放的路径逐一核对。先导检查中 180 组有 32 组触发，96 个臂次中 83 个已有重放，13 个需补。该数字只服务重放完整性检查。
3. [读回程序](residual_readout.py)按题号与留行集合去重。追加请求只含冻结题号、路径标识、行号和预期结果摘要。排除已有完整三次重放的对应臂次，未带入正确答案。[补重放](diagnostics/residual_replay.py)从原图与题面准备输入，每条完整重放三次。用留存副本核对请求摘要，再逐次比对完整结果摘要。原初答保持不动。接口保留不一致的原始回执并拒绝发布有差异的跨头表。
4. [统计](residual_effects.py)按题型在可用实物内汇总。三组比较使用相同检查点、预算和图内种子。上文定义的配对比较保持原有资格，另列稳定子集。[读回测试](tests/test_residual_readout.py) · [跨头重放测试](tests/test_residual_replay.py) · [分母与干预效果测试](tests/test_residual_effects.py)

以下各输出目录应为新路径。分片表每行按空格列头名、分片号、成功作业 ID 和 `exit.json` 的 SHA-256。四对先导及逐格主表从已登记收据读取。全部实际尝试另由 [Run 登记](../E001-lightweight-routing/REAL-REGISTRY.md)核对。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
CUDA_VISIBLE_DEVICES='' taskset -c 88-90 "$PY" -B residual_readout.py \
    --runs "$parts" --sha256 "$parts_sha" --output "$queue"
"$PY" -B -u -m diagnostics.residual_replay launch "$gpu" \
    --requests "$queue/requests.json" --sha256 "$queue_sha"
CUDA_VISIBLE_DEVICES='' taskset -c 88-90 "$PY" -B residual_readout.py \
    --runs "$parts" --sha256 "$parts_sha" --output "$tables" \
    --release-after-replay "$queue/requests.json" "$queue_sha" "$replay_job" "$exit_sha"
```

独立 CPU 复核重算了先导 84 个有数据的效果与转移、32 个非空跨头配对差。检查发现，仅比较 Full 与原短集无法发现相同编辑行在不同作业中的连续输出变化。现以同图、同题、相同留行路径为键复核整个原始结果字典，再判断重放。先导 240 次同输入对比含 48 次 Full，均相同，追加清单仍为 13 条。另用分层合成样本复算非退化区间。`d-replays` 只统计原作业的头内路径，跨头补充次数单列在发布凭据的 `cross_head.evidence`。

## 中断与补跑

首轮 [rest-local-07](results/runs/20261221T124020Z-gpu41-93ec0765fa6848ab9efdf7be3e4eb45b.json) 留下 6/12 个图级完成记录，无内部退出文件。外层执行器报告返回码 143，原因不明。保留为 `incomplete`，六张图的输出都不进入统计。513 个监控样本未记录其他进程，时间跨度 512.86 秒，对应至少 0.14246 GPU·h。卡空闲后从该分片第一张图重新计算。

## 扩样后有多少件能公平比较

`local-measurement` · [前向、输入与重放凭据](results/residual-design/evidence.json) · [可编辑范围](results/residual-design/d-coverage.csv) · [定位真值与缺测](results/residual-design/d-task-coverage.csv) · [三种子交换数](results/residual-design/d-swap-schedules.csv)

**换用局部或全图残差头后，移除已选缺陷格仍比移除匹配普通格更容易答错象限。三个头谁更依赖这些格子，结论随预算和可比样本改变。** 96 对按类别和相机匹配的正常与可见图来自 192 件不同实物，每件一张。每头只计一次原四对先导。96 件可见实物中 86 件有唯一象限真值。

下表为三个头都能实施干预，且每个种子三头交换数量相同的图。每件先平均三个种子。差值是目标臂减匹配普通臂的严格定位正确率，单位为百分点，方括号为单项 95% 区间。三个头遇到同一批实物，但选中的缺陷格、普通格及邻域可以不同。

| K 与操作 | 合格 / 缺真值 / 可比 | 逐格 | 局部残差 | 全图残差 |
|---|---:|---:|---:|---:|
| 192 移除 | 64 / 5 / 59 | −23.16 [−31.07, −15.25] | −19.77 [−27.68, −11.30] | −16.38 [−23.73, −10.16] |
| 72 移除 | 22 / 3 / 19 | −15.79 [−26.32, −5.26] | −17.54 [−29.82, −7.02] | −19.30 [−26.32, −12.28] |
| 192 补入 | 1 / 0 / 1 | 0 | 0 | 0 |
| 72 补入 | 8 / 3 / 5 | −6.67 | −6.67 | 0 |

![同 K 的严格定位正确率差，分别按各自可编辑、三头共同可编辑、三头逐种子交换一样多的范围作图。](results/residual-design-charts/location.png)

[逐项选择题与转移](results/residual-design/d-visible-choices.csv)中，72 行时各头单独可比 78、76、79 件。三头共同可比 70 件，要求同数量后只剩 19 件，其中全部已选缺陷格都能移除的只有 12 件。19 件中三头相对匹配普通臂均无改对，改错为 3、3⅓、3⅔ 件当量。若限于完整移除的 12 件，差值为 −16.67、−11.11、−25.00 点。192 行完整移除有 57 件，差值为 −23.98、−20.47、−16.96 点。

补入的分母更小。72 行时逐格、局部、全图已在 55、75、53 件可见图上选齐全部缺陷格。仅 5 件能同量补入且有定位题。逐格与局部各只有一次种子级改错，来自同一品类 `button_battery`，去掉该类其余四件净差为零。192 行只剩一件，无法估计区间。[按品类计数和效果](results/residual-design/d-category-effects.csv)中，72 行同量补入的 5 件分布于 4 类，3 类各只有 1 件。类内重抽始终保留这些单件，因此部分区间退化为一个点，不能解读为高精度证据。

## 同图比较头间差

![同一实物、同一交换数下，两个残差头相对逐格头的干预差变化，含类型、定位、检出与正常假干预。](results/residual-design-charts/paired.png)

[头间差](results/residual-design/d-paired-head-differences.csv)按每件实物的干预差再相减，正值表示残差头的响应更偏正。这里比较的是改变选格后模型回答的变化，不能据此给原始短集的正确率排名。

- 192 行同量删除的 59 件中，局部相对逐格为 +3.39 点 [−0.56, +7.91]，全图为 +6.78 点 [+2.26, +11.86]。全图头的定位损失较小。72 行同量删除的 19 件中，两者为 −1.75 和 −3.51 点，区间均为 [−10.53, +7.02]。不能外推为跨预算的优势。
- 若允许各头交换数量不同，72 行共同可比的 70 件中，局部相对逐格为 −5.71 点 [−11.43, −0.48]。改为同量后同时改变了样本范围。19 件来自 14 类，10 类只有一件。按品类轮流剔除一类，三头各自的删除差仍为负，局部相对逐格的差却从 −5.88 到 +3.92 点，全图从 −10.42 到 +5.88 点。复算时按 `n` 加权其余类别的 `delta`，再在相同类别间比较头。该事后检查描述少数品类的影响，未另作多重比较校正。
- 72 行同量删除时，类型和[固定阈值检出](results/residual-design/d-visible-detection.csv)各可比 22 件。类型差分别为 −34.85、−34.85、−39.39 点，检出差为 −13.64、−15.15、−15.15 点。[正常图假干预](results/residual-design/d-normal-sham-alarms.csv)只按匹配实物的栅格位置操作，未作部件配准，可比 13 件，误报差为 0、+7.69、0 点。

这是看到主结果后在设计组补做的诊断。没有把残差头放到封存组复核。上述三头的共同池与[主报告](REPORT.md#预先指定的定位比较)中均匀选格、VisionSelector、逐格 S0 的共同池不同，也不重选交接头。

## 运行、复算与独立审核

- 两头各 16 片，每头补 184 张图、542 道题。合计 107,232 次初答、68,817 次头内重放，另有 1,104 次不复用缓存的核查。成功分片累计 6.516 GPU·h，分片监控峰值最大 17.484 GiB。上述中断的[重跑](results/runs/20261221T125005Z-gpu41-03b9bfe0628f40a7a7672375ee743230.json)有 12 图完整收据。未把进程数、回答条数或重放次数当成样本数。
- 逐项对齐原始读数 5,094 次。同输入比较 5,650 次含 1,132 次 Full，均一致。跨头 4,968 组中 691 组触发重放。2,073 个臂次里 1,648 已有，余 425 个按题号与留行集合去重为 424 条，涉及 73 题。[补重放](results/runs/20261221T132808Z-gpu41-0783619b666a453b8ba5e6327ad3e698.json)耗时 159.08 秒。1,272 份完整结果与初答一致。纳入三头 D 读出的[头内重放](results/residual-design/d-replays.csv)要求 6,177 条路径，原有 6,383 条，缺失与不稳定均为零。
- 独立 CPU 回读原件，重建名单、编辑资格、实际行数、答题转移、分层重抽和盲重放请求，交叉核对 3,420 行分母、几何与读出统计，以及 12 行重放计数。逐条比对原有 6,383 条路径各三份完整结果及补充重放原件。另核对[制图](residual_figure.py)与[图表凭据](results/residual-design-charts/sources.json)，图中空心点与无样本分开。

执行目录为 `$IVT_RUNS/E002/residual-design/analysis`。以上文命令复算。分片表可按发布证据中 `sources.heads` 的头名升序，再按各头 `rest` 内 `index` 升序输出 `head index job exit_sha256`，单空格、十进制序号、末尾换行。

| 文件 | SHA-256 |
|---|---|
| `parts-v1.txt` | `7ee22a5091ff7ed6ad0cb1388f3d4415d8fa6550a10e51b6015cde3d5db8a4ab` |
| `queue-v1/requests.json` | `a3cf7ef3bd87419e7596c98cafbde23f7ebb4f7045623c7bf2de1b971beb7aec` |
| 补重放作业 `exit.json` | `6d1cb65e2c599d83ea936252203c1f67900dc58426a5d178d7727dc7b608deb0` |
| `tables-full-v1/evidence.json` | `451cafb1d49a62dc486c03fc2158a02af33de97ce3fbe557bee7d476cef74e2c` |
| `charts-full-v2/sources.json` | `47ab4f70c9ed8ee4a4d80b543e0745b144c783a34e8582d24ada41f9fdf868e5` |

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
CUDA_VISIBLE_DEVICES='' taskset -c 91-93 "$PY" -B residual_figure.py \
    --source results/residual-design --sha256 451cafb1d49a62dc486c03fc2158a02af33de97ce3fbe557bee7d476cef74e2c \
    --fonts "$IVT_RUNS/provenance/plot-fonts" --output "$NEW_FIGURES"
```
