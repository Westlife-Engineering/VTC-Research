# MK01、MK02 · 运行与局部审计

[报告](REPORT.md) · [事前设计](TREE.md) · [脚本与表义](../../revisitqa/README.md)

gpu39 通过 ./run 独立登记，每项限 1800 秒，MK01 仅 CPU，MK02 的 7B 双卡分片只测质量，评分与复核用 CPU。每条回执含命令、父本、环境和源码快照。

| 任务 | 状态 | 墙钟秒 | 本地表数 |
|---|---|---:|---:|
| [MK01-paired](../runs/20261227T064427Z-gpu39-ff2cb3a11905437191aae453f42fbf27.json) | passed | 9.04 | 4 |
| [MK01-paired-r1](../runs/20261227T064520Z-gpu39-cdf1b697514d4aecaab9ce7caa1f651c.json) | passed | 9.64 | 4 |
| [MK02-anchor7](../runs/20261227T064629Z-gpu39-5c20dee9dc2948af8f6c70348194c91e.json) | passed | 215.69 | 0 |
| [MK02-score7](../runs/20261227T065006Z-gpu39-72dd3d892462402da0ca14c7db8cdfcc.json) | passed | 7.99 | 4 |

- MK01-paired 的第一次整图随机全对概率把既要补又不能补的图当成分开两次分配。文档采用 r1。其余三份表逐字一致，budget.csv 逐项断言仅整图的 rand_complete 允许下修。r1 还穷举小样本检查，保留首版父本和快照。
- MK02 7B 按同样的试跑和余下两批逐件回归视觉行、文字模板、正常参考、距离。两批第一件均重放 full、mean 与 local 的全部问题。补读回放的成本口径见报告。
- MK01 是既有记录回放。MK02-anchor7 的逐件原始答卷保留在登记所指仓外目录。导出时复核产物、源码快照、登记和所有 CSV 的 SHA-256。
