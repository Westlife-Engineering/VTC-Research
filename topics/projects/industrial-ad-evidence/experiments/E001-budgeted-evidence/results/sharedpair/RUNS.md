# MD01–03b · 运行与局部审计

[报告](REPORT.md) · [事前设计](TREE.md) · [脚本与表义](../../sharedpair/README.md)

gpu39 通过 ./run 独立登记，每项限 1800 秒，首问与压缩为 GPU，汇总为 CPU。每条回执含命令、父本、环境和源码快照。

| 任务 | 状态 | 墙钟秒 | 本地表数 |
|---|---|---:|---:|
| [MD01-pilot](../runs/20261227T055727Z-gpu39-2012cf5ac74d4c7c9c2cb1be550f2ff9.json) | failed | 11.59 | 0 |
| [MD01-pilot-r1](../runs/20261227T055745Z-gpu39-128922cab80845eaa10296d4e37566d6.json) | failed | 19.14 | 0 |
| [MD01-pilot-r2](../runs/20261227T055811Z-gpu39-03cce2746e6e4e19b3e660ed8b7014b9.json) | passed | 55.20 | 0 |
| [MD01-pilot-score](../runs/20261227T055916Z-gpu39-5e277078b5654456a72893ebfd7b4a3f.json) | passed | 1.05 | 4 |
| [MD01-layout-0](../runs/20261227T060022Z-gpu39-9b55c324427d42b3bf4e5f72c941a73b.json) | passed | 167.45 | 0 |
| [MD02-layout-1](../runs/20261227T060049Z-gpu39-d6163e5b49a44da9af3e65074bc9f5cf.json) | passed | 169.34 | 0 |
| [MD02-vocab](../runs/20261227T060116Z-gpu39-3ba6c83be86343b8a2d8a24cf9d80278.json) | passed | 0.70 | 1 |
| [MD02-score](../runs/20261227T060342Z-gpu39-4587bdd5e4234459865bb57deead29fc.json) | passed | 3.76 | 8 |
| [MD02-checks](../runs/20261227T060356Z-gpu39-6176581777d940689b3aa51e8a00fe35.json) | passed | 4.35 | 0 |
| [MD03-bound-0](../runs/20261227T060620Z-gpu39-899cd10896d5488e87cf2b3d8087d11e.json) | passed | 185.06 | 0 |
| [MD03-bound-1](../runs/20261227T060700Z-gpu39-b3c5682e70334e44aeed6a9c94a42eb5.json) | passed | 151.84 | 0 |
| [MD03-score](../runs/20261227T060936Z-gpu39-86c25557e65e4400b79d7e697e91b7a3.json) | passed | 3.39 | 10 |
| [MD03-audit](../runs/20261227T060945Z-gpu39-d73caae58bf643ae945a5d4a06129f4b.json) | passed | 0.57 | 0 |
| [MD03b-move-0](../runs/20261227T061130Z-gpu39-c15e2063452447649d6fd0e2b58e7075.json) | passed | 140.80 | 0 |
| [MD03b-move-1](../runs/20261227T061147Z-gpu39-a67a6dba929d4b868b462374b753d134.json) | passed | 149.32 | 0 |
| [MD03b-score](../runs/20261227T061421Z-gpu39-0a9d35995f6f421582692d10ead1fc29.json) | passed | 3.24 | 12 |
| [MD03b-audit](../runs/20261227T061432Z-gpu39-d94a474204104f2e9af010ef433df519.json) | passed | 0.58 | 0 |

- 首两次先导因字典索引、极值 256 在检查处停止。先后转成顺序元组、整体底图码值减一，重跑带失败父。正式结果均来自 r2 或其后代。
- MD01-layout-0 与 MD02-layout-1 同属 MD02，使用同一组实现。按底图分片，每片 12 件。试验图像、逐题及逐件结果文件保留在各自产物目录。
- 最后核对各次产物清单、分支源码快照和汇总表 SHA-256，各成功项所执行的分支脚本与当前版本一致。MD03-score 与 MD03-audit 的源码快照含未派发 moved.py 草案，其后按 MD03b 追加同位底图对照，未改原归档。
