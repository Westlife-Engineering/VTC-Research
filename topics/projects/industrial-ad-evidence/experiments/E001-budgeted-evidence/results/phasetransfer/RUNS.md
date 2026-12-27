# DINO78 · 运行与局部审计

[报告](REPORT.md) · [事前设计](TREE.md) · [脚本与表义](../../phasetransfer/README.md)

gpu39 通过 ./run 独立登记，每项限 1800 秒，全部 CPU。每条回执含命令、父本、环境和源码快照。

| 任务 | 状态 | 墙钟秒 | 本地表数 |
|---|---|---:|---:|
| [DINO78a-prepare](../runs/20261227T053816Z-gpu39-decc62dfa3ad44559e99f7c3fa5d5b53.json) | passed | 50.68 | 0 |
| [DINO78a-study](../runs/20261227T054047Z-gpu39-55bd65e088f740ecba6f2a546c789b3b.json) | failed | 0.66 | 0 |
| [DINO78a-study-r1](../runs/20261227T054055Z-gpu39-ebe97474aa3b4027baba739e53bc9324.json) | passed | 8.97 | 8 |
| [DINO78a-audit](../runs/20261227T054156Z-gpu39-0cc218a82cdc4f2cb0091b4e8097b4ee.json) | passed | 1.59 | 0 |
| [DINO78b-cross](../runs/20261227T054324Z-gpu39-7800608c6bda4d49b93a8e74a6d1ded4.json) | passed | 9.81 | 5 |
| [DINO78b-audit](../runs/20261227T054425Z-gpu39-176c8d26f89d4743938f38a3454a4167.json) | passed | 6.35 | 0 |
| [DINO78c-location](../runs/20261227T054545Z-gpu39-143e4c47600141148758e81322ef5be7.json) | passed | 8.05 | 3 |
| [DINO78c-audit](../runs/20261227T054629Z-gpu39-96436ce17eed44bf89cd4d84862859ee.json) | passed | 7.90 | 0 |

- prepare 的 by、verification 与逐件 NPZ 留在运行目录。核 D71a 原始特征与评分、D71b 配对、D64b 原位、D26b4 头和 D43a 顺序。
- 首次 study 的本地 contrast.py 遮蔽公共 contrast.score，导入时失败。改名 contrast78.py 后用 prepare 和失败回执双父重试，未改失败记录。
- a-audit 直接按 D71a 图分和覆盖回放 16,614 项结果，校验 1,600 项标量、264 个小例精确置换和 Holm。b-audit 独立核对 4,608 项，四件样例精确右尾 .25，模拟 .2486，锁死各层后为 1。
- c-audit 在 1024² 原坐标用分数重算 18,413 次报警投影（含重复条件），无距离平局。核对 148 项汇总和同额排序分摊。
- 生成本页时核验全部回执的产物清单、源码快照、本地 CSV 的 SHA-256。通过项的分支脚本与工作树一致。
