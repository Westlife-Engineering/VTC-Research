# DINO56 · 运行与证据

[报告](REPORT.md) · [方法](../../marginunits/README.md) · [父本运行链](../learnallocation/RUNS.md)

各命令和源码校验值在相应登记，明细在登记的仓外路径。无 GPU 费用。所有原子任务均低于 30 分钟。

| 登记 | 状态 | 墙钟秒 | 本地副本 |
|---|---|---:|---|
| [DINO56a](../runs/20261227T035000Z-gpu39-838b83fb7d33400db75b02585a6af126.json) | passed | 107.61 | [summary](a-grid.csv) · [flips](a-flips.csv) |
| [DINO56b](../runs/20261227T035112Z-gpu39-0535a6d2729f40e0bb583f21bea4d353.json) | passed | 15.69 | [summary](b-pairing.csv) |
| [DINO56ab-check](../runs/20261227T035300Z-gpu39-b8d00deca72f4008bec50ed30eba8f11.json) | failed | 7.95 | 连续值的二阶矩核算错误 |
| [DINO56ab-check-r1](../runs/20261227T035323Z-gpu39-2f066d738db34613a3a65c93f998cb06.json) | passed | 9.11 | [changes](check-changes.csv) · [checked](check-checked.csv) · [omit](check-omit.csv) · [other](check-other.csv) · [products](check-products.csv) |

首次独立审计把二值变量平方等于自身的恒等式用于连续的 R30 报警概率，5,330/27,296 层不符。重试登记保留失败父本。改用独立的门槛次序分布恢复每件两档结局和各自平方和，再算随机配对期望。各层通过，a 与 b 的输出均未更改。另核对 6,144 个端点汇总和 11 个首次反转值。
