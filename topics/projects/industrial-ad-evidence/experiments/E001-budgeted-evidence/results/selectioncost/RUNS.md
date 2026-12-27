# DINO75 · 运行与局部审计

[报告](REPORT.md) · [事前设计](TREE.md) · [脚本与表义](../../selectioncost/README.md)

gpu39 通过 ./run 独立登记，每项限 1800 秒，全部 CPU。每条回执含命令、父本、环境和源码快照。

| 任务 | 状态 | 墙钟秒 | 本地表数 |
|---|---|---:|---:|
| [DINO75a-prepare](../runs/20261227T052638Z-gpu39-1eaf6484214841c98204d2056cf11250.json) | passed | 7.29 | 2 |
| [DINO75a-panel](../runs/20261227T052730Z-gpu39-4db43834b3304a638dd21ee75a3221de.json) | passed | 6.33 | 4 |
| [DINO75a-redraw](../runs/20261227T052835Z-gpu39-b267c7f6de1543fe8400ffc02bfd7bb2.json) | passed | 18.68 | 3 |
| [DINO75a-expand](../runs/20261227T052946Z-gpu39-7f22aa89c96443ac8b168945c2168cec.json) | passed | 7.87 | 2 |
| [DINO75b-covary](../runs/20261227T053105Z-gpu39-55616dcee99c438590806a1a65d1a215.json) | passed | 6.24 | 4 |
| [DINO75b-test](../runs/20261227T053204Z-gpu39-9e3d6cf7f4cc4567ac7dc9f7ff258624.json) | passed | 6.24 | 0 |
| [DINO75b-audit](../runs/20261227T053252Z-gpu39-495ec9d1079c45209b4bd169cdebca98.json) | passed | 1.18 | 1 |

- 首次调度参数沿用旧脚本相对路径，在分配 ID 前触发入口检查。修正为 selectioncost/ 后七项均一次通过。固定目标与时间带首次登记名为 DINO75a-expand，后归入主树 D75b。
- prepare 核 D68b/c、D43b 与 D64b 共 3960 项。未读额外图像，只汇总已开放六品的开发计分和已有候选池。大表 targets、votes 保留在 expand 的登记产物，按库和产品聚合。
- test 对真平局、误报约束、分组、含门槛并列的小例穷举、组合权重、交互分配和置换作四组测试。audit 用独立循环核二十行选择与复验，包括共同池模拟中的 56 件端点和 16 组固定目标结果。
- 生成本页时核对七份登记的产物清单、分支脚本、测试快照及本地 CSV 的 SHA-256。
