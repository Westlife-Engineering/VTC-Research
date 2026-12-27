# RG · 运行与证据

2026-12-27 · gpu39 · Tier 3。每项登记的 command、artifact_uri、snapshot_uri 分别给出原命令、仓外产物目录、运行源码。各目录的 artifacts.json 记录文件大小和 SHA-256。共用修订版 MMAD 清单 `7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b`。

## 既有输入

- [OF00-panel](../runs/20261227T095124Z-gpu39-8c3266eb23d94541b8f2c829a9f62ace.json) 的 queries.jsonl、labels.jsonl 和父级样本清单，逐格重验目录类型、框位置、身份、余量和唯一性。
- OF01 实答 edits.jsonl。3B [片零](../runs/20261227T095247Z-gpu39-c9633735e9fa4591beaba0e3b6cb23e1.json)、[片一](../runs/20261227T095247Z-gpu39-552e673405fd478e837aa6b227a31574.json)，7B [片零](../runs/20261227T095247Z-gpu39-a32b8b7d657f4a5091a1cd033d25c463.json)、[片一](../runs/20261227T095247Z-gpu39-f23742a8cbe04bb09d3518217428e6b6.json)。每图每臂核对进入语言模型的张量摘要和坐标。7B 沿用[两卡分层配置上游](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json)。
- OF01a [3B](../runs/20261227T095618Z-gpu39-c0cc7a4891d14c3f827a2c4eaf0512f2.json)、[7B](../runs/20261227T095619Z-gpu39-d30dff7df509476788e14b3633991376.json) 的 decisions.csv，核对两项分别和同时命中数。

## 本次运行

[准备](../../askfield/design.py)只读取初答与查询文件，不读取 labels.jsonl。[询问](../../askfield/read.py)只把 RGB 和提示传给读图器。无图按完全相同的四个提示复用。[评分](../../askfield/score.py)才接入标签。[六项单元测试](../../tests/test_askfield.py)检验字段/选项顺序、格式、首词置信、替换、整件置换期望和分组抽样。

| 标签 | 登记（UTC） | 状态 | 墙钟秒 | GPU·h |
|---|---|---|---:|---:|
| RG00-drafts | [20261227T133031Z-gpu39-721dabfffb71434496eddf458f3fc29b](../runs/20261227T133031Z-gpu39-721dabfffb71434496eddf458f3fc29b.json) | passed | 1.02 | 0.000000 |
| RG01-ask7 | [20261227T133055Z-gpu39-05f76787f2f14e3a84ed89d3b02c0748](../runs/20261227T133055Z-gpu39-05f76787f2f14e3a84ed89d3b02c0748.json) | passed | 153.14 | 0.085080 |
| RG01-ask3 | [20261227T133333Z-gpu39-ddaa5db1e514454abb9f15146a29997e](../runs/20261227T133333Z-gpu39-ddaa5db1e514454abb9f15146a29997e.json) | passed | 92.87 | 0.025798 |
| RG01-score | [20261227T133509Z-gpu39-eb128e3c62e049a888c4a559b2328bf2](../runs/20261227T133509Z-gpu39-eb128e3c62e049a888c4a559b2328bf2.json) | passed | 1.15 | 0.000000 |

已在执行机回读并核对上述各次产物回执。下列汇总均在 RG01-score 的 artifact_uri 下。逐件初答与询问、源码及日志留在执行机。

| 表 | SHA-256 |
|---|---|
| format.csv | 0c2885c43d70402ab56e4133f4cb352a42b3cff165118e2f83af80fd3c1c466b |
| moves.csv | daf929a7fb8b2e70b339aae7db4fdec251048d8bec274181626d4b0c97df8f07 |
| orders.csv | c9e6dcc3a82f8f6c6121a7b148a60ad49b25c17daef6913f1e832b19ae0b2b06 |
| policies.csv | 1d90d61e0fba56bf78543e82a31f9c48864d29393658d619997e1e4796c8e813 |
| products.csv | 6bc375fe1a7fdd9badfe14f9a53449280e9745342c37dbff641f9aada3db43a3 |
