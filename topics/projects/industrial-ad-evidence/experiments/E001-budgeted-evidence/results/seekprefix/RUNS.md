# DINO61 · 运行和审计

[判据](TREE.md) · [报告](REPORT.md) · [入口](../../seekprefix/README.md) · [D39d 逐件服务](../runs/20261227T025227Z-gpu39-2ecc5553f2ae4c9eb14d4a971f7a518b.json) · [D39d 原审计](../runs/20261227T025516Z-gpu39-ad43c7f2331f44189301a4100956c749.json)

每项在 gpu39 通过 ./run 登记，按项链接可查代码、输入父本、命令和回执。墙钟含启动和落盘，独立于单件服务时间。

| 任务 | 状态 | 墙钟秒 |
|---|---|---:|
| [DINO61a-lock](../runs/20261227T041835Z-gpu39-668f06156f1646a589364075737ef741.json) | passed | 6.16 |
| [DINO61a-review](../runs/20261227T041933Z-gpu39-ac0b379d687b49a28667b3ebc930cab6.json) | passed | 3.25 |
| [DINO61a-score](../runs/20261227T042025Z-gpu39-47559906412545d8a0fd4ad2b658efb9.json) | passed | 1.41 |
| [DINO61b-blocks](../runs/20261227T042149Z-gpu39-e6ebd197f137469bb5c71a0ef15157ff.json) | passed | 2.11 |
| [DINO61c-connect](../runs/20261227T042229Z-gpu39-0937d8f442174b26a7b11827462ce0a5.json) | passed | 1.12 |
| [DINO61b-quota](../runs/20261227T042326Z-gpu39-5a9973a2606c4a5fa3048ac7a3c80a59.json) | passed | 2.79 |
| [DINO61c-grid](../runs/20261227T042335Z-gpu39-649f8e3b838b470bac46ff82a358a8f7.json) | passed | 1.91 |
| [DINO61d-time](../runs/20261227T042622Z-gpu39-da638879398d4ad8b1a4ac33b925bb2c.json) | passed | 132.41 |
| [DINO61d-audit](../runs/20261227T042835Z-gpu39-6c931d77dd174f11b9559637f591c441.json) | passed | 6.24 |
| [DINO61d-time-r1](../runs/20261227T042906Z-gpu39-00a5723d25454224a1d529ccc573e6a8.json) | passed | 129.64 |
| [DINO61d-audit-r1](../runs/20261227T043116Z-gpu39-5b7cb5a4a22f4e00a03ffecfaa9b3b40.json) | passed | 6.47 |

D61b-blocks 同时固定 b 的排序信号和 c 的无标注 8×8 格网。D61a-score 保存无前缀表，D61b-quota 与 D61c-grid 分别对应 b- 与 c- 前缀表。逐件的 plans、responses、trials 和服务记录留在各运行目录。

D61d 首轮的 [initial.csv](initial.csv) 来自首次审计 live.csv。所有质量检查均通过，另见显存逐品抬升。修正绑定方法后新一轮执行和审计均保留前次父本，输出 [live.csv](live.csv)、[strata.csv](strata.csv)、[memory.csv](memory.csv) 与 [cost.csv](cost.csv)。全部 23 份表均经各自哈希核定。
