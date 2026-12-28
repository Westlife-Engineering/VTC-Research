# DScale9 选步与复查

2026-12-28 · gpu41 · Tier 3。本文只记录评分实现、口径和合成测试。真实结果以对应运行的证据为准。

## 冻结范围

[预案](BALANCE-EVAL.md)与执行端 `$LT_ROOT/scores/dscale9-prereg/BALANCE-EVAL.md` 的 SHA-256 均为 `b56b56f777e3dae43c0cc230553dea729173aa5173e58851d16fa862039ee00b`。同目录训练清单摘要 `balance.json` 的 SHA-256 锁定为 `f660be1124b9312ba693dae04d1ae3650c1c58b9f7b7c473bfc6ae22922a4869`。[评估入口](../lt/balance_probe.py)调用[训练核验](../lt/balance_fork.py)检查预案和两份清单，再检查快照、分片覆盖和父轨迹。

- `plan(stage,arch,mode,step)` 仅接受 select 或 recheck，m512 或 t320，matched 或 random，以及 480、576、672。标签为 `DScale9-{stage}-{mode}-{arch}-{step}`。固定第一参考 16 个视觉token、待检图 64 个视觉token，沿用 A6 三问、三条路由轮换、同一提示和首符号解码。
- [评分入口](../lt/balance_choice.py)复用 [DScale3](../lt/scale_choice.py) 的 A6 读取、产品重抽和源文件检查，通过 [DScale4 的通用读取函数](../lt/view_choice.py)逐题核验输入和预测。原始 384 步按网络仅复用一份 A6 original。检查 A6 选步来源表、复查许可、训练父运行和文件哈希，再核对加载后的模型摘要。
- 每臂在 576 件选步组上取 384、480、576、672 中平均菜单 CE 最小者，同分取早。每件三问先平均，再按工件等权。固定训练锚点 192 件只进 `training.csv`。复查只含独立的 576 件。固定 672 和各自所选去重后才允许新评估，384 始终读取 A6。按预案，576 步只有选中才进入复查。
- 选步输出 `balance_choices.json`、`grid.csv`、`decisions.csv`。复查入口核验 `summary.json` 内文件、代码、训练记录及选步表。CPU 复查评分重算完整选步和训练来源，结果与冻结记录一致后才读取复查预测。两阶段使用不同的新目录。

## 读表

**主读数**取复查目录 `comparisons.csv` 的 `policy=672, contrast=matched_minus_random, metric=ce, subset=all`。m512 与 t320 分开读，负值表示 matched 损失更低。`interaction` 为 t320 的差值减 m512 的差值。`chosen` 对比独立选步策略，不能取代主读数。`*_minus_original` 以同网络 384 步为参照。

实际命中看全词表首符号。可见件 `singles` 的 `up/down` 分别计三问全对救回和丢失，分母为该行 `n`。`joint_strict` 要求移除空选项后类型和方位都严格排第一。`vis_alarm` 在可见组为召回，在正常、不可见组分别为误报。排序用可见性 Yes 减 No 的菜单分数计算 AUROC，平分计半。按同一批 24 产品配对重抽 2,000 次，种子 20261228，报告 2.5% 和 97.5% 分位数。区间只反映这次训练下产品抽样的不确定性。

`metrics.csv` 为各快照绝对值。`sources.csv`、`branches.json`、`cost.csv` 记录评估来源、训练证据和进程开销，`reused=1` 的 A6 评估不重复计费。选步目录的 `exposure.csv` 按快照列出继承和追加训练时间及累计曝光。配平还改变具体重放工件，单次结果不支持唯一因果归因。

## 命令和验证边界

实验目录下先执行 `source env.sh`。以下真实评分命令在编写时为 `unverified`。`A6` 指向原 A6 选步目录，`SELECT`、`RECHECK` 为 `$LT_ROOT/scores` 下不同且尚不存在的绝对路径。复查命令仅在冻结清单指定的评估全部验收后使用。

```bash
taskset -c 44-47 timeout 1400 "$LT_PY" -B -m lt.balance_choice --a6 "$A6" --out "$SELECT"
taskset -c 44-47 timeout 1400 "$LT_PY" -B -m lt.balance_choice --a6 "$A6" --out "$RECHECK" --recheck "$SELECT/balance_choices.json"
```

CPU 合成检查共 11 项通过，覆盖同分取早、复查许可、来源改动、父轨迹不符、分片覆盖、训练锚点隔离、差中差、双向转移和 AUROC。检查仅使用合成行与临时文件，未加载真实权重或读取实际评估内容。

```bash
taskset -c 44-47 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p 'test_balance_[cp]*e.py' -v
```
