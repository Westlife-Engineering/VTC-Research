# PK · 运行记录

以下为 gpu39 的开发实验。点击登记可查命令、输入来源、源码快照、权重和证据地址。仓外目录为 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/runs/<run_id>/`。汇总表与相应目录中同名文件的字节摘要已核对。

| 标签 | 运行编号（UTC） | 结果 | 墙钟秒 | GPU·h |
|---|---|---|---:|---:|
| PK00-phrase7 | [20261227T121831Z-gpu39-2b7f2b9fe25e4b62a4425fc7deb05922](../runs/20261227T121831Z-gpu39-2b7f2b9fe25e4b62a4425fc7deb05922.json) | passed | 108.94 | 0.060522 |
| PK00a-lock | [20261227T122025Z-gpu39-0c9fc6e9a6d44ae3baebe3a319f407ac](../runs/20261227T122025Z-gpu39-0c9fc6e9a6d44ae3baebe3a319f407ac.json) | passed | 6.23 | 0.000000 |
| PK01-edit7 | [20261227T122125Z-gpu39-0c9dde8d226445b5be9ceff4d408cb7e](../runs/20261227T122125Z-gpu39-0c9dde8d226445b5be9ceff4d408cb7e.json) | failed | 37.64 | 0.020911 |
| PK00b-format | [20261227T122152Z-gpu39-ec62584e2517423797b5669c25c2909a](../runs/20261227T122152Z-gpu39-ec62584e2517423797b5669c25c2909a.json) | passed | 0.82 | 0.000000 |
| PK01-replay7 | [20261227T122221Z-gpu39-9ef4ebe93a6843f3ad4ddad34cd75c23](../runs/20261227T122221Z-gpu39-9ef4ebe93a6843f3ad4ddad34cd75c23.json) | passed | 289.67 | 0.160926 |
| PK01a-grade | [20261227T122712Z-gpu39-3ffccf3b54c140d3ad22dee529f7fe5c](../runs/20261227T122712Z-gpu39-3ffccf3b54c140d3ad22dee529f7fe5c.json) | passed | 0.96 | 0.000000 |

共 6 次，含 1 次失败，合计 0.24236 GPU·h。计入作业启动与权重加载，不作推理测速。

PK00 的 phrases.jsonl 生成原报告。PK00a 的 locked.jsonl 固定口径和窗口，PK00b 的事后括号修复不进入干预。首次 PK01-edit7 同时反转批序和更换末尾填充时，首图精确相等断言未通过，未产生完整样本。PK01-replay7 将词表头输入统一连续存储，分开测批序和填充。PK01a 从 responses.jsonl 与 locked.jsonl 评分，逐图表 individual.csv 留在仓外。
