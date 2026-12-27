# NV · 登记与证据

2026-12-27 · gpu39 · [分树](TREE.md) · [结论](REPORT.md)。沿用 [MMAD 修订清单](../multitask/DATA.md) 和 `--split mmad`，逐件证据只在登记的 `artifact_uri` 下查阅。没有训练、新增场景或预留池读取。

| 登记 | 直接父 | 主要证据 |
|---|---|---|
| [NV00-inventory](../runs/20261227T090831Z-gpu39-c322e03bac3e43dd8498c14fe6b95a14.json) | [NO00 冻结](../runs/20261227T083502Z-gpu39-730a793f4f4444fbb87df510e6e5fb1e.json)和[回查](../runs/20261227T083652Z-gpu39-f5ab41de4a824b91b497a0e82388b3b6.json) | [分组](types.csv)、[固定位置](fixed.csv)、`inventory.jsonl`、各图与原掩码双色并排缩略图 |
| [NV00-review](../runs/20261227T090958Z-gpu39-59f5162c42684d30a7e6102f5a3146a6.json) | 同上及 inventory | [图钉盒](cells.csv)、[单名空格候选](single.csv)、`queries.jsonl` 与 `targets.jsonl` 按票排序，`geometry.jsonl` 复阅记录 |
| [NV01-read7](../runs/20261227T091047Z-gpu39-48bc1b864efc48239069e68e7d629e1c.json) | review、[7B 权重](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json) | `read.jsonl` 逐图三臂四问，`blind.json` 同题无图 |
| [NV01-score7](../runs/20261227T091228Z-gpu39-130b2274c7a7436a88d02660ee534851.json) | review、read7 | [联合](joint.csv)、[分目标](target.csv)、[跨接口一致](agreement.csv)、`decoded.jsonl` |

[盘点](../../targetpoint/inventory.py) · [原码与隔间](../../targetpoint/cells.py) · [问句](../../targetpoint/ask.py) · [推理](../../targetpoint/infer.py) · [评分](../../targetpoint/score.py) · [测试](../../tests/test_targetpoint.py)

前四次登记均通过。两次前置 CPU 分别为12.9、2.23秒。双卡推理96.76秒，含加载、核验、写盘。末次 CPU 评分6.25秒，四项模拟检查通过。无非有限值修复。首图原生四问核直接前向，原生和均值共8次单读与并批首选全同，最大 logit 绝对差 .0703125。单格输出与中心判格均保留固定分母，位置合法与双问中数并列。执行中未触碰留出资料。

## NV02 · 逐格读出

| 登记 | 直接父 | 主要证据 |
|---|---|---|
| [NV02-local7](../runs/20261227T091437Z-gpu39-1567236481f540c28a2349853cb78095.json) | NV00-review、同一 M03 权重、NV01-read7 | `local.jsonl` 11 盒，每盒 7 种读法各 15 个独立回答，`blind.json` 无图读一次 |
| [NV02-local-score7](../runs/20261227T091552Z-gpu39-cb180d54df89477a80eea49669c9d2e5.json) | NV00-review、NV02-local7 | [命中](counts.csv)、[计数混淆](confusion.csv)、[行数](work.csv)、`decisions.jsonl` |

[版式](../../targetpoint/layout.py) · [推理](../../targetpoint/local.py) · [计量](../../targetpoint/local_measure.py) · [评分](../../targetpoint/local_score.py) · [两项测试](../../tests/test_targetpoint_local.py)

双卡 71.4 秒，CPU 2.44 秒，均通过。整图输入像素和视觉行摘要与 NV01 逐盒相同。首盒每臂第一格重放，7/7 首选相同，最大 logit 差 .03125。原生小图两档的第一格另核原生前向逐项一致。未触发非有限值修复。模拟检查验证分组覆盖无漏重、均值与坐标、并列拒绝、完整盘点与局部任务的区别。

## NV03 · 同像素复核

| 登记 | 直接父 | 主要证据 |
|---|---|---|
| [NV03-board7](../runs/20261227T091933Z-gpu39-59becd8590cd447187fe9c830a276d8d.json) | NV00-review、同一 M03 权重、NV02-local7 | `board.jsonl` 11 盒各 5 臂，每臂 15 个独立回答和候选分数，视觉表示差异与重排核查 |
| [NV03-board-score7](../runs/20261227T092043Z-gpu39-08007f2643a141ecac9574f567cd2fe3.json) | NV00-review、NV03-board7、NV02-local-score7、NV02-local7 | [指标](board_counts.csv)、[成对变化](board_changes.csv)、[特征与生成](board_delta.csv)、`decisions.jsonl`、`cases.jsonl` |

[视觉干预](../../targetpoint/board.py) · [评分](../../targetpoint/board_score.py) · [格序与二维旋转测试](../../tests/test_targetpoint_board.py)

双卡 65.66 秒，CPU 5.81 秒。两次登记与两项测试均通过。首盒每臂第一格单读与并批首选 5/5 相同，最大 logit 差 .03125。先裁逐格与 NV02 同原始答案和分数。全 32 层各核实际窗口边界，在每种旋转下核首次全局块前表示相同，核原生整板回放与多图隔离回放。没有非有限值修复。
