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
