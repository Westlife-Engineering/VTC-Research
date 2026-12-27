# NO00 · 数据身份、执行与验收

[主树](../../TREE.md) · [MMAD 正式清单来源](../multitask/DATA.md) · [MF 固定面板](../runs/20261227T061910Z-gpu39-df2e9eb64e3245568fc3ca8894726907.json) · [MU 配对](../runs/20261227T071814Z-gpu39-4b90ab16b7e444268ca2760783f60d2d.json)

只处理 MMAD 正式清单中的 MVTec-LOCO 原 test 图与对应原始掩码。历史 [E009](../../../../../fourier-backbone-landscape/experiments/E009-industrial-ad/MMAD-REPORT.md) 已在同一批公开查询上使用问题，[E010](../../../../../fourier-backbone-landscape/experiments/E010-defect-frequency-localization/PLAN.md) 用过同版 test 原件与掩码。本项目 MF、MU 已使用同域开发图。未查到把 LOCO test 划成独立确认材料的承诺。全体只作重复使用的公开开发观测，无新增确认样本。没有使用其它来源的图、真实校准、训练或历史留出池。MF/MU 只取面板元数据。

先核 ZIP 摘要、配置、查询身份、分区、每张原始掩码值与类别、原题和多类情况，全保留再标用途，不按模型得分选择。题面另核 q004 实际题型与描述，保留不明、冲突与缺失，不据文字重写掩码。字段、图像与标注原件留仓外。无 GPU。

## 执行记录

2026-12-27 · gpu39 · MMAD 正式修订清单 · `--cpu --kind analysis --split mmad`。各登记的 `command` 含完整清单路径、依赖和参数，`artifact_uri` 指向仓外记录。顺序按启动时间。三父依次为 MF00b-panel、MU01-panel、[MF00](../runs/20261227T061705Z-gpu39-0c8815ea7e0444be8badb65165573013.json)，续查再附表中前件。

| 登记 | 追加父 | 结果 | 聚合与主要仓外凭据 |
|---|---|---|---|
| [NO00-freeze](../runs/20261227T083502Z-gpu39-730a793f4f4444fbb87df510e6e5fb1e.json) | 无 | 51.30 s 通过 | [分区](cohorts.csv) · [配置码](classes.csv) · `queries.jsonl`、`fields.jsonl` |
| [NO00-check](../runs/20261227T083652Z-gpu39-f5ab41de4a824b91b497a0e82388b3b6.json) | freeze | 127.57 s 通过 | [第四题按类](wording_by_class.csv) · `decoded.jsonl`、`q004.jsonl`、`wording.csv` · [三项测试](../../tests/test_locofields.py) |
| [NO00-fruit](../runs/20261227T083755Z-gpu39-a0509dd799724c91ba4aa31f9271e205.json) | freeze | 3.55 s 通过 | [两果数量](fruit.csv) · `context.jsonl` 与19张无叠加完整查询缩略图 |
| [NO00-meaning](../runs/20261227T083907Z-gpu39-a5db99b13288427d8225dd3e67c3c432.json) | freeze、fruit、check | 0.72 s 通过 | [第四题语义复核](review.csv) · `review.jsonl` 按原 ticket 保留两项标签、可核事实和边界 |

[结论与接口](REPORT.md) · [映射](../../locofields/freeze.py) · [验读](../../locofields/check.py) · [原题上下文](../../locofields/fruit.py) · [本批复核编码](../../locofields/meaning.py)
