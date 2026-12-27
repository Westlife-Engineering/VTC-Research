# DINO70a · 运行与局部审计

[报告](REPORT.md) · [事前设计](TREE.md) · [脚本与表义](../../thresholdsource/README.md)

四步均在 gpu39 通过 ./run 独立登记，只用 CPU，单任务限 1800 秒。原始命令、父本、源码快照、环境及产物清单见各登记。

| 任务 | 状态 | 墙钟秒 | 本地表数 |
|---|---|---:|---:|
| [DINO70a-prepare](../runs/20261227T045611Z-gpu39-f50cb5f88ab2440facf850ccaef378b5.json) | passed | 7.77 | 2 |
| [DINO70a-source](../runs/20261227T045708Z-gpu39-8640227c0b594d128476a7e3ccf3faa9.json) | passed | 12.65 | 5 |
| [DINO70a-leverage](../runs/20261227T045835Z-gpu39-78d5426dbb71434da704831eb8aa3426.json) | passed | 14.40 | 4 |
| [DINO70a-audit](../runs/20261227T050119Z-gpu39-eda98a72029340ebb85aed60525ccad6.json) | passed | 8.53 | 3 |

- prepare 使用 27 个既有开发父本。九方案、六品、八套支持，每项九个量，总计 3888 项原表回归。官方来源、工件和文件身份独立性逐品核对。[并列检查](ties.csv) 的 432 行均为零。
- source 逐一核 2240 组臂差的联合秩分布期望和逐件期望，另核 2016 组单臂及同源留一误报。leverage 复核逐件报警概率、全部删正常效应均值为零，以及同品同件分组。
- audit 对混合抽样两端做 193824 项复算，对 80 组极端正常逐件重建池。见 [独立复核](extremes.csv)。
- 本页生成时核对四份登记的产物清单、分支脚本源码与本地十四张 CSV 的 SHA-256。逐库原表、逐件概率和删件全表保留在各登记指向的产物目录。
