# MP01 · 运行与局部审计

[报告](REPORT.md) · [事前设计](TREE.md) · [脚本与表义](../../carryqa/README.md)

gpu39 通过 ./run 独立登记，每项限 1800 秒，机会核查和汇总用 CPU，历史重放各用一张 3B 单卡。每条回执含命令、父本、环境和源码快照。

| 任务 | 状态 | 墙钟秒 | 本地表数 |
|---|---|---:|---:|
| [MP01-opportunity](../runs/20261227T065403Z-gpu39-87bcc1e9f930408daf344dfe260b7e2d.json) | passed | 8.38 | 2 |
| [MP01-pilot](../runs/20261227T065526Z-gpu39-09f810c9635d4ddf8ad3cd132503f6d8.json) | passed | 52.71 | 0 |
| [MP01-rest13](../runs/20261227T065625Z-gpu39-4e0a3933740641fd8c309b47f2cd130e.json) | passed | 104.78 | 0 |
| [MP01-rest02](../runs/20261227T065625Z-gpu39-b6c0ee528c9648e8af35d6c720adb29d.json) | passed | 105.19 | 0 |
| [MP01-score](../runs/20261227T065812Z-gpu39-c03ee835e88f461ebaa6a18e6b5c72da.json) | passed | 7.45 | 5 |

- 先导单卡 16 个异常查询，后按既有 MF01 的 02 与 13 分片各跑 40 件。先导后给 history.py 增加分片筛选参数和数量断言，未改多轮干预或计分。
- 原始对话保留于各历史运行的 multiturn.jsonl。导出时核验原产物、源码快照、工作树脚本和本地 CSV。
