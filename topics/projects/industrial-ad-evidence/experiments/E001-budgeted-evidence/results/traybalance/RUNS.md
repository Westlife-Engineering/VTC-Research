# RD · 本机运行

gpu39，2026-12-27。每条登记含完整命令、父链、环境、快照和仓外证据位置。全部通过。合计 0.05881 GPU·h。

|运行|登记|秒|内容|
|---|---|---:|---|
|RD00-panel|[20261227T131850Z-gpu39-57259d1b484e4444b6ef03a12488e817](../runs/20261227T131850Z-gpu39-57259d1b484e4444b6ef03a12488e817.json)|2.42|queries.json 与 labels.json|
|RD01-read7|[20261227T131937Z-gpu39-c7ecf684420e4de2a257bc1521c356e8](../runs/20261227T131937Z-gpu39-c7ecf684420e4de2a257bc1521c356e8.json)|105.86|actions.jsonl，RTX 2080 Ti 卡 2、0 分层|
|RD01-score7|[20261227T132131Z-gpu39-99ea747730d24d2e99bf2dc036ebcfe3](../runs/20261227T132131Z-gpu39-99ea747730d24d2e99bf2dc036ebcfe3.json)|2.39|answers、changes、contrasts、count 四表|
|RD01b-bounds7|[20261227T132221Z-gpu39-28f033aab4cc4fcaa32048b4634312c9](../runs/20261227T132221Z-gpu39-28f033aab4cc4fcaa32048b4634312c9.json)|2.42|bounds、flips 两表|

- 沿 [OT00 锁盘](../runs/20261227T111121Z-gpu39-87c0605e9ee5488ab80573e4fd8fa72f.json) 与 [7B 资产](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json)。模型 Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5。数据 jiang-cc/MMAD@13e5c0e403fb9c9a09babfab20027bc03736fb97 + jam-cc/MMAD@49db95b39b49acd344c7b915d0b422b09d303102。MMAD 清单 SHA-256 为 7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b。
- 仓外目录为 ~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/runs/ 下各登记 ID。用每次运行的 artifacts.json 对照摘要，六张表取自两次评分同名文件。核各登记与本机 run.json 一致。原图、权重和逐问分数不入表。仅在执行端核过。
- 同步运行[分组、压缩与计分三项测试](../../tests/test_traybalance.py)和[阈值测试](../../tests/test_traybalance_bounds.py)。[原判分](../../traybalance/score.py)核 1,980 条原始记录的题序、图号、计数、模板、位置和内容摘要。[读出边界](../../traybalance/bounds.py)重读同一批首词，核各臂方向题总命中与原表一致。
