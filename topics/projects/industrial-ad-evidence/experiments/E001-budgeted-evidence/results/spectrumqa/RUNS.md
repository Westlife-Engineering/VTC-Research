# OP · 运行索引

[报告](REPORT.md) · [分树](TREE.md) · [MF00b 先导题单](../runs/20261227T061910Z-gpu39-df2e9eb64e3245568fc3ca8894726907.json) · [MF01-pilot3 历史回归](../runs/20261227T062201Z-gpu39-3623649b98db4c90b194de89428bb8bb.json)

全部在 gpu39 经 `./run` 登记，`--split 'mmad'`，清单同 [MF00](../multitask/DATA.md)。每行链接含完整 ID、命令、父运行、源码与证据索引。秒数为原子运行墙钟，包括模型加载和检查。

| 登记 | UTC | 秒 | 终态 |
|---|---|---:|---|
| [OP00-lock](../runs/20261227T103807Z-gpu39-b25f45d69a374c04b1949e551cc0b592.json) | 20261227T103807Z | 18.91 | 失败，目录白名单漏 LICENSE |
| [OP00-lock2](../runs/20261227T103830Z-gpu39-f1a1f7be31094952a494f730d56ab2b1.json) | 20261227T103830Z | 36.63 | 通过，核全量资产与题单 |
| [OP00-smoke](../runs/20261227T103924Z-gpu39-2ed3cc39cbf740e9b74636a2eabe409b.json) | 20261227T103924Z | 15.68 | 通过，隔离处理器补丁与逐图重放 |
| [OP01-base](../runs/20261227T103947Z-gpu39-b2916024121142b38bd17a78c38ffb69.json) | 20261227T103947Z | 62.52 | 通过，原版 392、588、588 DCT |
| [OP01-adapted](../runs/20261227T103951Z-gpu39-c3120ba1bb56464498d2e96310505e4b.json) | 20261227T103951Z | 23.31 | 失败，第 14 图压缩前非有限 |
| [OP01-adapted2](../runs/20261227T104122Z-gpu39-b664c0de5d9f42e69542f0cba84ee53f.json) | 20261227T104122Z | 21.75 | 失败，误重跑旧脚本，同图复现 |
| [OP01-adapted3](../runs/20261227T104150Z-gpu39-0da97ecaf6264b56a35b7e6b8b29c0f6.json) | 20261227T104150Z | 31.04 | 通过，末块单标量重建后压缩 |
| [OP01-score](../runs/20261227T104231Z-gpu39-a3d00d0b925f46e9a5cd945a117a32bd.json) | 20261227T104231Z | 6.57 | 通过，四项测试与全量配对复核 |

原始资料位于各登记的 `artifact_uri`。OP00-lock2 的 `summary.json` 记录锁、模型文件和安装包。OP00-smoke 留整模对照、网格、首步摘要和生成。两次完整推理各有 `answers.jsonl` 及 `summary.json`，两次压缩前中止均留前 13 图，同成功版本逐条核对，不进入分母。OP01-score 的 `counts.csv`、`paired.csv`、`shared.csv` 分别为分组正确数与费用计数、方向改变、相对两锚的共同得失。另有 `scored.json` 和 `replay.json` 对应逐问与历史复核，检查和测试名在 `summary.json`。
