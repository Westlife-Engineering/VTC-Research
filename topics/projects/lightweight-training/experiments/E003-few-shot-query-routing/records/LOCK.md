# E003 开发复查锁

2027-01-01，GPU41 本地时间。执行端根目录 `$ROOT=~/vtc-runs/lightweight-training/E003-few-shot-query-routing`。只使用 [dev1](DATA.md) 的原始回答选定[设计、判断规则](CONFIRMATION.md)及阈值。复查用的是既有开发面板，历史上两个拆分均有曝光。锁定的作用是隔离本次方法选择和第二次测量。

| 记录 | SHA-256 |
|---|---|
| [清单](../configs/dev2-selection.json) | `d0d1436df0c3bfc48db1108dc3fad017bba2260c80f9a41924ec6f49094dcd54` |
| [复查设计](CONFIRMATION.md) | `c28de7bae7d7845c36c1a0d6934750d8d52d96a55f668e5b22eb5525fc8d2862` |
| [分层展示的 191 对](../configs/dev2-focus.json) | `af79a472e0c4111f74f2e2b8b96a04eb2f2875f232e00c224f4977669cdf1345` |
| `$ROOT/locks/dev2-v1/selection.json` | `52056b221cc2d95e24bd66f5251b7799942bcb7b267feb7500082d484bf697cb` |
| [原始索引副本](dev2-index.json)，与 `$ROOT/locks/dev2-v1/index.json` 字节相同 | `d9166200146e55da544e9235987328171cf91399c55a492b4ac32f1d9a8cdf6f` |
| `$ROOT/locks/dev2-v1/specs.json` | `d9a655d90f7010b7cffff594f5af9feadbb37bb5c84ec5cf7bc52f30cce5882f` |

- 签署版把 [PLAN](../PLAN.md)、[METHODS](../METHODS.md)、[PROTOCOL](../PROTOCOL.md)、本次复查规则、[决策](DECISIONS.md)、[数据](DATA.md)与展示清单的摘要写入顶层 `decision`。七份文件逐字节与 `$ROOT/scores/freeze-review-v1/` 复核。去掉这一后缀后，解析结果和独立复核的终版完全相同。工作树清单和锁目录清单仅 JSON 格式不同，逐字段一致。
- 索引在 09:38:33 写成，含六个条件各自的模型、支持、阈值及来源文件哈希，以及 32 个程序文件摘要。所有条件共 989 项，正常校准分母均为 48。每项均满足已报警数 ≤ 4，加入下一并列组后大于 4。主条件中分别有 2、42、101、161 项在校准集上误报 1、2、3、4 件。相同上限并不保证实际误报相同。
- 第一项 dev2 作业为[视觉特征缓存](../results/runs/20270101T013847Z-gpu41-102c6d86dd7a48b8b85132321faca235.json)。在 09:38:55 登记，使用上述索引。质量分片的原始规格列于 `specs.json`，实际设备另在对应运行的 `config.json` 内登记。46 个分片独立验收，随后按每个条件的完整方法集合计分。指令见[执行记录](../RUNBOOK.md)。
