# MV01 · 同题换图与视觉键加权登记

[预先判据](TREE.md) · [报告](REPORT.md) · [输入与模型](../../crossmass/replay.py) · [掩码](../../crossmass/weights.py) · [测试](../../tests/test_crossmass.py) · [评分](../../crossmass/score.py)

2026-12-27，gpu39。只用 MMAD 核定清单与既有 [MF00b 先导](../runs/20261227T061910Z-gpu39-df2e9eb64e3245568fc3ca8894726907.json)，权重与本机环境依据 [ME00](../runs/20261227T060545Z-gpu39-d40fb7e207134135aa70a04049a9614e.json) 复核。按指定 revision 原生 LLaVA-1.5-7B 与 CLIP ViT-L/14-336。登记中的 command 与 artifact_uri 对应完整命令、父链和仓外证据。

- [MV01-pilot · 07:18:28 UTC](../runs/20261227T071828Z-gpu39-b0a66e53c75a433ca9774b1bf9681b99.json) 使用一组两张卡分片。逐图 `mass.jsonl` 保存两种输入的图像与模板摘要、九种读法的内容与坐标摘要、候选字母首步分数、全词表首词及其 logit、合法候选概率和原生核验记录。`loading.json` 及 `pip-freeze-effective.txt` 记录实际加载结果与环境。
- [MV01-score · 07:24:21 UTC](../runs/20261227T072421Z-gpu39-d56e4c4bcaf34d05b5f7f53b3e7203c9.json) 只在 CPU 上复核首词、因果单元测试与逐题配对。两项均通过，分别用时 351.65 和 6.63 秒，包含加载、核验和保存。

评分仓外文件按下表追溯。原始注册保留环境、模型 revision、样本清单、源码快照和摘要。

| 文件 | 口径 |
|---|---|
| `native.csv` | 各来源第一图、两种输入，取第一问比较原生手工单问与批读 |
| `audits.csv` | 所有图题的完整、均值、压紧均值，显式掩码对原生路径 |
| `items.csv` | 逐图逐问逐臂，原题真值关联后结果 |
| `answers.csv` | 各组候选、有效首词、首词正确、查询和参考两侧分差及换图量 |
| `moves.csv` | 同编号的单臂相对均值、两种单路之差和同臂不同编号之差。up 与 down 为题数，image_up 与 image_down 为图内差之和的正负计数 |
| `direction.csv` | 仅异常图，所指定两路方向同时成立的图数、题数、逐来源与删来源变化 |
