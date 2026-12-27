# PE · 运行登记

Tier 3 · gpu39 · E001 · 2026-12-27 UTC。八次均通过，无失败或在途。两片各锁一张 RTX 2080 Ti，合计 0.040595 GPU·h，单卡最大 allocated 8,131,575,808 字节。墙钟用于账本。原件在 gpu39 的 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/runs/<完整编号>/`，各登记含命令、父链、硬件和快照。每次 `artifacts.json` 记录证据大小和 SHA-256。[计划与决定](../../normalside/TREE.md) · [报告](REPORT.md)

| 标签 | 登记 | 秒 | 核心工件 |
|---|---|---:|---|
| PE00-panel | [20261227T115803Z-gpu39-cec5ed5b34e242b1bb31bab68d2191ef](../runs/20261227T115803Z-gpu39-cec5ed5b34e242b1bb31bab68d2191ef.json) | 7.02 | summary.json，board.jpg |
| PE01a-pixels | [20261227T115908Z-gpu39-83085be86c4043b8b7aafa902948f19d](../runs/20261227T115908Z-gpu39-83085be86c4043b8b7aafa902948f19d.json) | 8.33 | edits.csv，board.jpg |
| PE01b-x | [20261227T115949Z-gpu39-f78dd614571e49bba287c00761b9dba2](../runs/20261227T115949Z-gpu39-f78dd614571e49bba287c00761b9dba2.json) | 75.95 | trace.jsonl |
| PE01b-y | [20261227T115949Z-gpu39-35fb9ace284942db851da231e65f2315](../runs/20261227T115949Z-gpu39-35fb9ace284942db851da231e65f2315.json) | 70.19 | trace.jsonl |
| PE01c-native | [20261227T120109Z-gpu39-7fbf89bc71254511a7833e917dd1cc08](../runs/20261227T120109Z-gpu39-7fbf89bc71254511a7833e917dd1cc08.json) | 6.28 | same.csv，matrix.csv，pairs.csv |
| PE02-cross | [20261227T120159Z-gpu39-7df8831c381049ffa1d975cbef698e20](../runs/20261227T120159Z-gpu39-7df8831c381049ffa1d975cbef698e20.json) | 9.09 | products.csv，scores.csv，real.csv，assign.csv |
| PE03-diagnose | [20261227T120308Z-gpu39-f47a80e1476d41d08f2eafa9176d3ff3](../runs/20261227T120308Z-gpu39-f47a80e1476d41d08f2eafa9176d3ff3.json) | 8.16 | votes.csv，audit.csv，sensitivity.csv，omit.csv，pixels.csv |
| PE04-relative | [20261227T120344Z-gpu39-45d006e34d524d91a59a08d579af82ce](../runs/20261227T120344Z-gpu39-45d006e34d524d91a59a08d579af82ce.json) | 6.39 | fraction.csv，ratio_products.csv |

PE00 直接继承 [OG01 3B 正常图](../runs/20261227T100325Z-gpu39-f0c33abc4fb546d3b61772b36bec61b7.json)。PE01a → PE01b 两片 → PE01c → PE02 → PE03 → PE04。PE02 另从 [OG01 7B 评分](../runs/20261227T100730Z-gpu39-429bfabe7ba44d8f8939cc201c9d9aa2.json) 和 [OG01 3B 评分](../runs/20261227T100730Z-gpu39-9d3e9832d5d444b9bd0ec022b43ae9ad.json) 取 OF 原始推理，复核同名字段和票数。PE02 以 7B 为主目标登记，其余按 3B 探针登记。PE02 至 PE04 同时读取两种模型的既有输出，无 GPU 推理。

随报告收录的小表与对应同名原件逐字节核对。仓外保留完整图像摘要、逐次预测和中间结果。
