# PY · 运行登记

2026-12-27 · gpu39 · Tier 3 · 五次通过，双卡一次 0.071208 GPU·h。秒为登记墙钟。各链接内含命令、父运行、清单、版本、环境、代码指纹和 artifact_uri。回读各登记、运行目录下 artifacts.json 与原件，校验文件大小及 SHA-256，保留本机，未异盘复制。

| 运行 | 秒 | 关键文件 |
|---|---:|---|
| [PY00-panel](../runs/20261227T130649Z-gpu39-4d20495d26f2490f977da40307b9e3ca.json) | 2.75 | panel.csv、panel.jsonl |
| [PY01-read7](../runs/20261227T130731Z-gpu39-4de7efec84094df1b56b81e47e8f4ef4.json) | 128.17 | read.jsonl、summary.json |
| [PY01-tests](../runs/20261227T130843Z-gpu39-8458601ce4624c1f95dc5ae115659bff.json) | 6.20 | stdout.log |
| [PY01-score7](../runs/20261227T130941Z-gpu39-46351eeafad4497bb26f598555ce44c8.json) | 9.68 | quality.csv、ranks.csv、changes.csv |
| [PY01b-boundary](../runs/20261227T131028Z-gpu39-6c7be1c14e634f30a179465ef3d6307b.json) | 5.79 | boundary.csv、moves.csv |

选样来自 [PG00b](../runs/20261227T120635Z-gpu39-875a6ba94d0646fbab0b5c1ba58f5e6a.json) 的 audit.jsonl，MMAD 开发清单 SHA-256 为 `7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b`。推理模型 Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5。CPU 运行沿用同一版本标识，不加载模型。模型实际分卡见 PY01-read7 的 summary.json。
