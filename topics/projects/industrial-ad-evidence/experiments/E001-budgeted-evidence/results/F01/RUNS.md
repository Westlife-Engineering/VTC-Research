# F01L · 运行链与审计

[报告](REPORT.md) · [事前判断](TREE.md) · [代码与表义](../../F01/README.md) · [C12 提议](../runs/20261227T004039Z-gpu39-6edcbd928fcd4feeaabc0e9b6c15054d.json) · [M02 视觉对照](../runs/20261226T210500Z-gpu39-7cc7104c9abb43e482cf48586c56e365.json)

所有运行均在 gpu39 使用 ./run，各自低于 1,800 秒。每项父本及原始文件哈希见相应登记。两张 2080 Ti 分别加载完整 3B，其余均为 CPU。表中记录任务墙钟，未测独占服务时延。

| 入口 | 状态 | 墙钟秒 |
|---|---|---:|
| [F01L-read-0](../runs/20261227T040200Z-gpu39-27fa49bf2dda4b5db27455bc8c29c06a.json) | passed | 330.84 |
| [F01L-read-1](../runs/20261227T040224Z-gpu39-4db4822ed69b4214bbcfa0b1c12e8bfc.json) | passed | 294.73 |
| [F01L-visual](../runs/20261227T040301Z-gpu39-178c9f7fd01647baa0c287ff659bc0df.json) | passed | 1.27 |
| [F01L-lock](../runs/20261227T040732Z-gpu39-4f3bcec4104a4a36b7af7092fee2bce4.json) | passed | 1.13 |
| [F01L-score](../runs/20261227T040733Z-gpu39-bbeec54a64a44ed1b1204795815a4fb0.json) | failed | 5.02 |
| [F01L-score-r1](../runs/20261227T040744Z-gpu39-7391f3b7815042c886d02f36e7f6332e.json) | passed | 4.91 |
| [F01L-audit](../runs/20261227T040756Z-gpu39-988e4df37c424a76a833d2543e7c3120.json) | passed | 17.36 |
| [F01L-b-shape](../runs/20261227T041009Z-gpu39-614e3562e8d646d4ba9e380a3e4698fc.json) | passed | 33.95 |
| [F01L-b-head](../runs/20261227T041058Z-gpu39-4b8df05cceb549aabfd63f7ad9089211.json) | passed | 1.15 |
| [F01L-b-transfer](../runs/20261227T041144Z-gpu39-c5c9466905614495a0f781c0c42e4632.json) | passed | 1.76 |
| [F01L-b-check](../runs/20261227T041237Z-gpu39-f140e3000e384f89bfa1abc0df208048.json) | failed | 1.45 |
| [F01L-b-check-r1](../runs/20261227T041251Z-gpu39-9c50a23f269546f89f6b5896535a056a.json) | passed | 1.96 |
| [F01L-c](../runs/20261227T041345Z-gpu39-2f38f6a6d0424066960ea20ae7fdf468.json) | passed | 2.22 |

a 首次评分在导出各词分母表时引用不存在的 hard 字段。重试保留失败父，改用两窗命中是否相异。重试与原先已导出的 cases、items、geometry、details、paired 和 semantic 六张表逐字节相同。独立复核全部 1,548 个窗口和 42 个选择臂，并重读 98 窗 RGB 与八个同位参考。

b 首次核算把由原始九答先相减再平均的分量直接和先平均再相减的分量做精确秩回归。两种计算顺序有浮点差。重试保留失败父，分别检查 66 组模型权重与 264 个品类 AUC，所有已保存原分的中秩均匹配，40,320 种对应中至少与原义一样强的数量一致。重算的 D 值相差至多 3.25e−15，在三个单元引起秩变化。胶带缺件 AUC .313492 与 .312698，塑料塞污染 .547431 与 .549407，audiojack 污染 .638889 与 .640625。保留原分结果，未改拟合。
