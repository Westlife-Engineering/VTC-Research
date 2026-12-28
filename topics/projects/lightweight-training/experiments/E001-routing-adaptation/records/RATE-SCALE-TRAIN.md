# DScale8 · 从 A7 选定的学习率继续训练

2026-12-28 · gpu41 · Tier 3 · [实验计划](../PLAN.md) · [比较约定](RATE-SCALE-EVAL.md) · [八条轨迹](../configs/rate-scale-fork.json) · [训练与审计](../lt/rate_scale_fork.py) · [CPU 测试](../tests/test_rate_scale_fork.py)

**同一架构的两条轨迹共享第 384 步的完整训练状态。** 每条轨迹沿用所选学习率，继续更新 288 步。new 引入新工件，replay 按 [DScale3](SCALE-FORK.md) 的对应顺序重放原工件。本文只记录训练入口与 CPU 验收。真实训练、分片和 GPU 成本以登记后的运行证据为准。

## 只读父状态

`local-measurement` · [A7](RATE-GRID.md) 的九选一回执为 `$LT_ROOT/scores/a7-select-20261228T082159Z-gpu41-fa85b454-57b6-42c2-a9aa-5fbe30b4ef56/rate_choices.json`，SHA-256 为 `335e59d38f984dbd41a7da8f4d43e0c22c001cd716dbe5d4c98410f2f098a8ca`。读取该回执的选择结果与权重摘要。按 `ORIGINAL` 固定各父运行的证据索引，并核对注册记录、训练配置、退出状态、更新、输入、训练顺序和 `$LT_ROOT/runs/<父运行>/step-00384.pt`。

|网络|父训练与学习率|父运行|第 384 步文件 SHA-256|
|---|---|---|---|
|m128|A7-fast-m128 · 2e-4|`20261228T073553Z-gpu41-e00ee70b5a5742afb0221d2e4e7d59ea`|`4bf2c4c1b0160abf9c7eb32596032fbf6e8db4a89ebbb7b362d11e1a489f7dae`|
|m512|A7-fast-m512 · 2e-4|`20261228T073553Z-gpu41-5491ba58c73b4831a09eddbba1bd771c`|`6457e47cad5597656c15467d584b529f0de5edd5537495914ba0fe675111e54f`|
|m1536|A6-original-m1536 · 1e-4|`20261228T061046Z-gpu41-836262c5a5874686b9f5ae209013b490`|`f28ee0f3d93317a8849105e7ea3c46a196062e30cc7f4e5002532c3cd44664f8`|
|t320|A7-fast-t320 · 2e-4|`20261228T073552Z-gpu41-9eadf81792184ec8b30fd0d2c85c067a`|`594cf8ef16225efb55ba70ff86937d756910802b7ff429bd5f94d703fc3fcc40`|

[原加载器](../lt/schedule_train.py) 固定检查 1e-4，直接使用将拒绝三条 fast 父轨迹。DScale8 在私有模块实例中复用 [DScale3](../lt/scale_fork.py) 的训练、恢复和审计，交给 [A7 对应学习率的校验器](../lt/rate_training.py) 核对 AdamW 参数、步数、矩、梯度日志、LambdaLR 基准与末次学习率。保留历史实现和全局学习率。原快照继续绑定前缀顺序，新保存的快照绑定完整顺序。

## 曝光与监督

训练约定沿用 DScale3 的模型、数据版本、训练划分、清单摘要与候选字母。固定 448²，1-shot，待检图 64 个视觉token、参考图 16 个视觉token，Global / DIV / Pool 轮换。只训练 FP32 Adapter，冻结 BF16 宿主。按 vis、type、loc 三题先求单件平均 Task CE，再按 8 件平均，AdamW 权重衰减为 0。每步 2 正常、4 可见、2 不可见，两个后缀逐位核对可见状态、题面、选项、路由与前 1,536 件产品。训练只读缓存。排除 A6 两组的工件只用清单摘要及组 ID。

`local-measurement` · 下表为锁定训练清单按绝对步数截取的累计计数，含 `a2_original_3072`。去重按工件组 ID 和问题 ID。每条后缀分别为 `scale_new_2304` 或 `scale_replay_2304`。

|步数|两组各自件次|两组各自题次|new 独立工件|replay 独立工件|new 独立题|replay 独立题|
|---:|---:|---:|---:|---:|---:|---:|
|480|3,840|11,520|3,840|3,072|11,520|9,216|
|576|4,608|13,824|4,608|3,072|13,824|9,216|
|672|5,376|16,128|5,376|3,072|16,128|9,216|

`workspace-inference` · 576 步是产品构成更可比的主终点。672 步最后 768 件产品构成有差异。不同架构使用的学习率可能不同，跨架构比较还包含前缀训练与调参的影响。

## 运行验收

- `precheck(c)` 在 worker 读取清单前核对标签 `DScale8-{new|replay}-{arch}`、父路径 `rate_scale_fork`、摘要 `rate_scale_fork_sha256` 和完整配方。new 继承 DScale3 的八个缓存父运行。软限额至多 1,580 秒，提前 30 秒保存，超时为 1,740 秒。分片恢复从原始对应 job 增加 `resume`，父列表在原有顺序后加直接上一分片。
- `train(host, rows, c, out, start)` 沿用 DScale3 对模型、优化器、调度器和 Python / NumPy / PyTorch CPU / CUDA 随机状态的逐项恢复与比较。replay 逐件核对原路由输入。正式候选步为 480、576、672。中断时可另存断点。
- 登记后调用 `summary, evidence, history, book, own = lt.rate_scale_fork.audit(job)`，其中 job 为最终运行目录。继承 [SL1](SUPERVISION-LEDGER.md) 口径。按 `inputs.jsonl.gz`、`candidates.jsonl.gz`、`updates.jsonl`、`fork.json`、`fork_delta.json` 与断点回读，逐候选步核验实际曝光、独立题、语义、视觉输入与视觉token。后缀要求 288 次非零学习率且实测位移非零的更新。summary 与 own 只计后缀，history 与 book 含父训练。共享父成本不重复填入 `full_gpu_s`。

## CPU 验收记录

`local-measurement` · gpu41 AMD EPYC 7742，CPU 40–43，Python 3.10.18，PyTorch 2.4.1+cu121。训练源码 SHA-256 为 `a8bdc09583204157bd89ed59306d300508468c1e4f8d812e5fb347741fde366b`，测试为 `95ecd55cfd3e152804d01e6cce05801de11773bbf99e31878dc4515ef7ee54d7`，八条配置为 `65434ba915e05065a365f245c35a23c61d2e89f6c1a98451c9e7e4d084352f91`。配置已由 `--write-configs` 独占新建，复验只执行下两条。

```bash
source env.sh
taskset -c 40-43 timeout 1400 "$LT_PY" -B -m lt.rate_scale_fork --preflight
taskset -c 40-43 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p test_rate_scale_fork.py -v
```

八条真实配方均通过 prepare 和 CPU 状态回读。四个父训练的实际输入摘要均为 `54d73e70b2bd92c2cc982477c95e37d5a6278daa4a83430a62a5c1e63295ed0e`。三项 CPU 测试通过，覆盖 fast/replay 与 base/new 小模型连续和中断恢复逐位一致、候选和配置漂移拒绝、审计计数及模块隔离。附加静态检查比对 worker 默认参数及四份父源码中 optimizer、task_ce、restore、snapshot 的语法树，并复算表内计数。真实 GPU 恢复与后缀实测仍为 `unverified`。

原始 CPU 记录位于 `$LT_ROOT/tmp/rate-scale-fQ8dkMlL/`，临时目录可能清理。附加检查命令为 `taskset -c 40-43 timeout 1400 "$LT_PY" -B "$LT_ROOT/tmp/rate-scale-fQ8dkMlL/check-train.py"`。

|文件|SHA-256|
|---|---|
|`preflight.log`|`f1095708b1e410cecaca0dce8d79beb6cd64f3309f1a1cf5e6b1a1e03188a100`|
|`tests.log`|`9086d79f4a075e2e8664457fd8baf7d690907587e11cc4047c617d99cffb5011`|
|`check-train.py`|`7077689ca1aa41b4feb10960d6b14be80d642632247d3b26c016efb9c143bded`|
|`check-train.log`|`f499fee2ea632f42182443438c429cbfed4ffc11c00c58c4ff05c226ddf8673b`|
