# OY · 登记

每项由 gpu39 的 E001 `./run` 登记。点击编号查看命令、父链、环境及证据地址。

|阶段|编号|状态|墙钟秒|GPU·h|
|---|---|---|---:|---:|
|OY00-freeze|[20261227T113751Z-gpu39-7a8229ed984a43a09a54e2d3ba173d75](../runs/20261227T113751Z-gpu39-7a8229ed984a43a09a54e2d3ba173d75.json)|passed|2.18|0.00000|
|OY01-records|[20261227T113811Z-gpu39-ea7a97a070244b16a49f43ca79297cdc](../runs/20261227T113811Z-gpu39-ea7a97a070244b16a49f43ca79297cdc.json)|passed|34.70|0.01928|
|OY02-yellow|[20261227T113901Z-gpu39-4bbe7550675842878158a38605bf5645](../runs/20261227T113901Z-gpu39-4bbe7550675842878158a38605bf5645.json)|passed|75.74|0.04208|
|OY02-score-y|[20261227T114021Z-gpu39-9e19129932eb48c7aa7a915069dd26c4](../runs/20261227T114021Z-gpu39-9e19129932eb48c7aa7a915069dd26c4.json)|passed|0.86|0.00000|
|OY02b-rest|[20261227T114038Z-gpu39-f435a84326d64905985a24202be87a11](../runs/20261227T114038Z-gpu39-f435a84326d64905985a24202be87a11.json)|passed|110.52|0.06140|
|OY03-score|[20261227T114232Z-gpu39-24f3f6ab69ca4aea9f6a0eac036510fd](../runs/20261227T114232Z-gpu39-24f3f6ab69ca4aea9f6a0eac036510fd.json)|passed|0.90|0.00000|
|OY04-swap|[20261227T114331Z-gpu39-a23a9460819d42988cc2adb861594055](../runs/20261227T114331Z-gpu39-a23a9460819d42988cc2adb861594055.json)|passed|115.50|0.06417|

共 7 项，合计 0.18692 GPU·h。已复核全部登记、快照与原件摘要，并核对全量表内黄色先导四表逐行复现。

OY00 锁定 `queries.jsonl`、`targets.jsonl`，OY01 的 `answers.json` 为文字记录回答，OY02 的 `outputs.jsonl` 为三图逐题生成，均在对应编号的 `artifact_uri`。OC 单图来自 [OC01-read7](../runs/20261227T093921Z-gpu39-06462d0ad6194cb1972c7bca7a3c767b.json)。

OY04 的 `outputs.jsonl` 记录换位前后回答。OY03 仓外另含逐条款 `rules.csv`、逐位 `position.csv` 和首词 `scores.csv`。按表序将编号作为 [导出器](../../batchlogic/export.py) 参数可复核和重建汇总。
