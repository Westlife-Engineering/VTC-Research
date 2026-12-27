# ON · 运行索引

每条 gpu39 登记含完整命令、父链、源码快照、模型和数据版本、样本清单与仓外原件路径。

|阶段|登记|状态|耗时 s|GPU·h|
|---|---|---|---:|---:|
|ON00-freeze|[20261227T103758Z-gpu39-6a8c933228414fe2bde150329ae83d0b](../runs/20261227T103758Z-gpu39-6a8c933228414fe2bde150329ae83d0b.json)|passed|2.0|0.00000|
|ON01-pilot|[20261227T103921Z-gpu39-cfb740fd1bee4139b3cb4b7da70e9d18](../runs/20261227T103921Z-gpu39-cfb740fd1bee4139b3cb4b7da70e9d18.json)|failed|37.2|0.02064|
|ON01-pilot-r1|[20261227T104141Z-gpu39-215481d14b5e4eb4abbcea91ad19d567](../runs/20261227T104141Z-gpu39-215481d14b5e4eb4abbcea91ad19d567.json)|passed|173.9|0.09659|
|ON01-score-y|[20261227T104438Z-gpu39-cbc4046702ec40b8a3b41bfbcd3388d5](../runs/20261227T104438Z-gpu39-cbc4046702ec40b8a3b41bfbcd3388d5.json)|passed|2.8|0.00000|
|ON01-rest|[20261227T104454Z-gpu39-708c71d6b07142bdb6e6911921597e44](../runs/20261227T104454Z-gpu39-708c71d6b07142bdb6e6911921597e44.json)|passed|309.5|0.17194|
|ON02-grid|[20261227T104645Z-gpu39-4388fea898cb43bc9d15bc4c07983ea4](../runs/20261227T104645Z-gpu39-4388fea898cb43bc9d15bc4c07983ea4.json)|passed|342.3|0.19019|
|ON01-score-all|[20261227T105010Z-gpu39-f8ebbda126854401b6050b6897b8693c](../runs/20261227T105010Z-gpu39-f8ebbda126854401b6050b6897b8693c.json)|passed|3.1|0.00000|
|ON02-score-y|[20261227T105236Z-gpu39-f37ba121c07d4d37b8017faa63dd23df](../runs/20261227T105236Z-gpu39-f37ba121c07d4d37b8017faa63dd23df.json)|passed|2.3|0.00000|
|ON02-transfer|[20261227T105256Z-gpu39-b3f69deff3c245a58ad2a1a5a88af5ea](../runs/20261227T105256Z-gpu39-b3f69deff3c245a58ad2a1a5a88af5ea.json)|passed|197.1|0.10952|
|ON02-score-wr|[20261227T105616Z-gpu39-e966b986950645b1b3d693e273ef1908](../runs/20261227T105616Z-gpu39-e966b986950645b1b3d693e273ef1908.json)|passed|2.3|0.00000|

共 10 项，合计 0.58888 GPU·h，含失败。登记、源码和全部仓外产物均已校验摘要。

## 原件和表格

以下文件在相应登记的 `artifact_uri`。逐图回答、提示和图序记录保留仓外。

- ON00 的 `queries.jsonl` 是推理清单，`targets.jsonl` 是评判键，`groups.csv` 给出分组。
- ON01 先导重试与另两色的 `orders.jsonl`、`single.json` 保留生成词元、第一步分数、停止原因、视觉和位置摘要。先导接口中断保留 `stdout.log`，没有用于评分。
- ON01-score-all 逐行复核首组评分，`answers.csv` 给出逐次回答，`swaps.csv` 给出改序对照，`position.csv` 为严格序位成绩，`comparison.csv` 按互换对给出两处同对数量、四答全对与首步和方向的配对净变化。这两表的 `_period.csv` 版采用允许句号口径。`cost.csv` 是读出量，`matched.csv` 给出同题增失。另有 `check.csv` 和 `collision.csv` 的重放、内容与序位负控核对。
- ON02 的 `decisions.jsonl` 保留各组视觉、非视觉、内容和位置摘要与回答。两份 ON02 评分各有 `check.csv`、`answers.csv`、`swaps.csv`、`position.csv`、`cost.csv` 及同题增失 `delta.csv`。另两色核验的 `compression.csv` 比较同题原生和压缩。ON02 的 space 指只用多图的空间偏移，和 ON01 的同名布局分列。

复核入口为 [export.py](../../temporalqa/export.py)，按本表顺序传入全部登记 ID。
