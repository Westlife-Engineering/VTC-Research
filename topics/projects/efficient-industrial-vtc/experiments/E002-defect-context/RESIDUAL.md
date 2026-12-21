# E002 设计组残差头补查

[干预计划 §1](PLAN.md#设计组扩样与学习式复验) · [共同评估约定](../MLLM-EVALUATION.md) · [E003 冻结权重](../E003-real-iad-scorer/VALGATE.md) · [B1 生成核验](GRAPH.md)

Tier 3 设计先导。`local` 与 `global` 各自从已冻结的 E003 第 4 轮权重给完整的 576 行 merger 网格打分。先导固定 Real-IAD 设计组 quick 的 4 对工件视角，共 8 图、24 道自动题。每头独立生成 Full、原集及现有干预。原集留 1/3 和 1/8 各 192 和 72 行。沿用同一宿主、末位投影、干预种子 42/43/44、选项解析和三次重放规则。`local` 与 `global` 分别和相同 8 图上的冻结逐格头配对。辅助路径只接收设计组 quick。

冻结 S0 `formal/final.json` SHA-256 为 `1c7644a088b819288b5350810f60edbe68c4a705fa7aa93efb1510682b893e67`。恢复时核对共同停止决策、三头 GPU 重放凭据、训练与设计身份及选定权重。启动前核对真实宿主签名。编辑器内部沿用 `s0` 槽，外层作业协议和摘要明确写实际头、轮次、指纹。正常图覆盖的是配对缺陷图投影到同视角网格的假干预区域。二元报警沿用 `s > τ`，`τ = -0.8750000298023224`，重放临界带为 `0.0`。保留零阈值、恰等、无效答案、重放变化及全模型输出。

## gpu41

在本实验目录加载冻结环境。调度前按已有授权确认目标卡空闲。主 `design-quick` 使用 `--verified-graph`，两头补查沿用相同选项。脚本继承原 launcher 的单卡与排他检查。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
"$PY" -B -u -m diagnostics.residual launch "$residual_local_gpu" local --verified-graph
"$PY" -B -u -m diagnostics.residual launch "$residual_global_gpu" global --verified-graph
```

可独立运行两个命令。GPU 作业证据在 `$IVT_RUNS/E002/residual-design/real-jobs/<id>/`，包含 launcher、显存监控、源码快照、头身份、选格、干预与逐题生成。先导成本 `estimate` 每头约 10–15 分钟、几十 MiB 以内写入，依据同 8 图 Uniform 图模式先导 640.85 秒、约 4 MiB 作业证据。实际计算随两档选集、路径去重与重放触发而变。原先导观察到的 18.66 GB 峰值供排程，图路径还会校验 22 GB 守门。GPU 实际时长和峰值取各作业 `exit.json`。

## CPU 核验与配对汇总

实际现场的 `inspect` 已分别在 CPU 恢复两个冻结检查点，核对设计 quick、共同校准、稳定排名及两档长度。运行下面的只读检查或测试时隐藏 GPU。

```bash
export CUDA_VISIBLE_DEVICES=''
taskset -c 83-84 "$PY" -B -m diagnostics.residual inspect local
taskset -c 83-84 "$PY" -B -m diagnostics.residual inspect global
taskset -c 83-84 "$PY" -B -m unittest discover -s tests -p 'test_residual*.py' -v
```

每头作业成功退出后，从已核对的 launcher 获取该作业 ID 和 `exit.json` SHA-256。主逐格比较只接收覆盖同一 8 图的 `design-quick` 作业，并核对主运行的同一冻结 S0、校准和 B1 路径。此轮主作业 ID 为 `20261220T181442Z-gpu41-c0fdd6609cc54188b22cf41bc1e9f92f`。每个头各用一个新汇总标签。

```bash
taskset -c 83-84 "$PY" -B -m diagnostics.residual summarize local \
  --residual-job "$residual_local_id" "$residual_local_exit_sha" \
  --pointwise-job "$residual_pointwise_id" "$residual_pointwise_exit_sha" \
  --tag local-quick

taskset -c 83-84 "$PY" -B -m diagnostics.residual summarize global \
  --residual-job "$residual_global_id" "$residual_global_exit_sha" \
  --pointwise-job "$residual_pointwise_id" "$residual_pointwise_exit_sha" \
  --tag global-quick
```

汇总路径 `$IVT_RUNS/E002/residual-design/analysis/<tag>/` 的 `summary.json` 固化两份退出收据、检查点、素材、校准、源码及产物摘要。`selection.jsonl` 在同图同档记录两头保留行、交集、Jaccard、目标格数和目标面积覆盖，`readings` 顺序为逐格头、残差头。`eligibility.jsonl` 保留两个头三种种子下的实际行数、交换量、剂量范围以及排除原因，`coverage.jsonl` 给出各可见性和档位下的计划与共同合格分母。`readouts.jsonl` 报告原集两头配对、各自相对 Full、等 K 干预及可行的变长背景对照。三种种子先在图内平均，汇总保留严格和宽松解析、共同阈值与零阈值、正确答案 logit 间隔与双向正确性变化。`exact-common` 要求两头逐种子的实际范围一致，重放敏感性使用相同的稳定图集合。相同选集的宿主身份逐条核对，输出差异计入摘要。

8 图是设计组流程补查，只给描述计数和配对差。自动题只覆盖二元、位置、类型。人工结构与关系、经标注确认的干扰和远处同类部件仍缺。普通格匹配、正常图对应区域和特征相似背景均为自动代理。视觉塔已跨格混合，干预读出对应删除输入行的影响。两头补查结果供描述对照，E002 主检查点仍为冻结逐格头。

## 两个残差头的实测结果

2026-12-21，gpu41，`local-measurement`。[选格](results/residual-quick/selection.csv) · [二元读出](results/residual-quick/binary.csv) · [类型与定位](results/residual-quick/choices.csv) · [可比较的图数](results/residual-quick/coverage.csv) · [摘要与回执](results/residual-quick/evidence.json)

| 头 | 192 行保留的缺陷格 | 72 行保留的缺陷格 | 与逐格头的选集 Jaccard，192 / 72 | 两档的共同阈值检出 / 误报 |
|---|---:|---:|---:|---:|
| 逐格 | 29/29 | 28/29 | 1 / 1 | 3/4、2/4 |
| 局部 | 29/29 | 29/29 | 0.6435 / 0.4941 | 3/4、2/4 |
| 全图 | 29/29 | 28/29 | 0.8414 / 0.7215 | 3/4、2/4 |

Jaccard 为四张可见图逐图平均。局部头在 72 行时额外选中拉链的一格，逐图平均缺陷面积覆盖从 97.53% 到 100%。和逐格头比，该档的原集各题正确性没有变化。全图头同档少答对了一道正常定位题。192 行时两个残差头均比逐格头多答对一道正常定位题。上述 8 个视角均未用于 S0 验证选权。Full 共同阈值下检出 1/4、误报 1/4。原集和 Full 的二元原生回答带尾随句点，全部严格无效。容许句点时，192 行局部头相对逐格头少答对一道异常题，同时多答对一道正常题。

**干预的可用分母。** 对可见图，192 行时三头能比较「删缺陷格」和「删匹配普通格」的共同范围为相同 3 图，分别替换 4、6、9 格。二元正确选项间隔的平均差为逐格 −0.7500、局部 −0.8472、全图 −0.8611。共同阈值下均从 3 到 2 张等价正确图。72 行时与逐格头共同合格的图，局部为 0 张，全图为 2 张。每张图先在三种干预种子内取平均，报告等价图数。每头两两匹配控制交换数量、实际长度、可用剂量与因子，不保证交换的空间位置及剩余上下文相同。空分母只列覆盖。

第一圈邻域在 72 行时有三头共同的 3 图。各图端点剂量不同，二元正确选项间隔的平均变化分别为 +0.3611、+0.4028、+0.2083，阈值正确数均没有改变。这项三头交集为额外回读，执行端按两份 `readouts.jsonl` 的 `exact-common`、`dose-endpoint`、`context-dose-near1` 及图名相交。轻量表按逐格对局部、逐格对全图各自的分母汇总。删除高相似格、Full 删格和短集补格没有给出方向一致的干扰证据。共用的 Full 删格路径只计一次。远处同类部件及人工确认的参照、结构、关系、联合质量仍缺测。补查没有更改独立复核名单。

## 作业与复核

| 冻结头与 Run | 首轮生成 / 重放请求 | 总秒数 | 峰值显存，字节 | 执行端汇总 SHA-256 |
|---|---:|---:|---:|---|
| [局部](results/runs/20261221T105319Z-gpu41-af50e1fd69d44ed0ba01b740e31a7edb.json) | 2,412 / 2,184 | 604.004 | 18,716,229,632 | `41bebccd1057d5fb88bc84d1a2fae056b8d63967c82e7a19e630dfc72c1c098d` |
| [全图](results/runs/20261221T110330Z-gpu41-6fba13e1f233498c8a194a1438b388f9.json) | 2,397 / 2,565 | 645.936 | 18,659,606,528 | `9c582c4289d9b8aa9fe6f04c6bacfcdded1c2e77b4ea4e7c48c192eced18a396` |

两次在 6 号卡独立执行。路径和重放数不同，耗时仅作资源记录。输入位置为上面的 `local-quick` 和 `global-quick` 汇总，原摘要与新表入口绑定，另有[逐格 Run](results/runs/20261220T181442Z-gpu41-c0fdd6609cc54188b22cf41bc1e9f92f.json)。执行端轻量表目录为 `$IVT_RUNS/E002/residual-design/analysis/tables-v1/`。使用 [CPU 发布入口](residual_tables.py)重建时应给一个新路径。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES=''
out=$(mktemp -d "$IVT_RUNS/tmp/e002-residual.XXXXXXXX")
taskset -c 89-90 "$PY" -B residual_tables.py --out "$out/tables"
diff -qr "$out/tables" results/residual-quick
```

- `heads` 从逐格的原始短输入到对应残差头的原始短输入。其余各行按 `head` 指定的头计算，`baseline` 从 Full 到原集，`matched` 从普通格到目标格，`dose-endpoint` 从首剂量到末剂量。各项按图数加权合并该头对的共同合格范围。对比不同头时先看 `residual`、`views` 和范围。最小、最大交换量按源记录保留。两两可比不自动推出三头可比。方向和分母均保留，单图观察只供描述。
- 独立回读发现，单头作业仅能按头内对照安排重放。跨头原集可能出现两边各自都未触发重放的变化。新增发布检查直接向两头原件追溯，逐题比较全序列生成、二元边界与并列选项，要求每个触发对照两边均有三次输出一致的实际重放。局部 6/48、全图 4/48 触发，10 对均满足，无须补跑。缺任一侧即拒绝导出。
- 逐头 120 条相同输入路径的输出完全相同，各含 24 条 Full。独立从现场恢复两个权重并复现每头四份中间表。另从逐图记录重算 5,028 条局部和 5,025 条全图读数，均通过。发布摘要为 `504d353ad79020ca6f291de17a8caa63b079c58616d5bdba23356ae07b9bb583`，不含图名、路径行索引、逐题答案或原始分数。
