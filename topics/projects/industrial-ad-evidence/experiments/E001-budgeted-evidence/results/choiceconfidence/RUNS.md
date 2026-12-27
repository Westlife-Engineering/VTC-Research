# RA · 运行与证据

2026-12-27 · gpu39 · Tier 3 · CPU score-only。RA00 为静态核查，核对断言和 3 项测试随 RA01 执行。一次通过，墙钟 1.21 秒，GPU·h 0。

**[RA01-score · 20261227T131455Z-gpu39-0c4465dc7ca84654a84c976056001ad4](../runs/20261227T131455Z-gpu39-0c4465dc7ca84654a84c976056001ad4.json)**。登记中的 command、artifact_uri、snapshot_uri 给出精确重放命令、仓外证据和源码。修订版 MMAD 清单 SHA-256 为 `7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b`，两架构和视觉塔 revision 同 PS03-score。仅读已登记答卷和冻结图对，未重新前向。

| 输入 | 已核文件 |
|---|---|
| [MU01-panel](../runs/20261227T071814Z-gpu39-4b90ab16b7e444268ca2760783f60d2d.json) | pairs.jsonl 中的非先导 105 对 |
| [PS03-7B](../runs/20261227T125908Z-gpu39-d80463728a8a4af78e890528caa9dd99.json) 与 [PS03-LLaVA7](../runs/20261227T125908Z-gpu39-13da11de403e49509b99fea139158b5d.json) | 各自 summary.json、join.jsonl |
| [PS03-score](../runs/20261227T130330Z-gpu39-7d63926828084b61bda41aba0316e8fd.json) | summary.json、quality.csv |

[评分](../../choiceconfidence/score.py) 核对输入回执、图对和图像次序、摘要、候选排列、交换目标、首词有效性、两图无图分数一致、原 PS03 命中与双向翻转。 [测试](../../tests/test_choiceconfidence.py) 覆盖同分分配、首词概率、选项文字对齐。

| 仓外汇总 | SHA-256 |
|---|---|
| budget.csv | `841b5ae7c639293bd8a226a3eedf838bb6ceca8065b850479f15d07d21d708a8` |
| ranking.csv | `20ecfc533185aa13daf783d70a6b071fc0441b0703b45a2447923a081b0674d8` |
| bins.csv | `63df7dfcde4d0647a6664d5b6fddf7390148425c0875899a5781b6d97389ef75` |
