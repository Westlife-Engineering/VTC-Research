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
