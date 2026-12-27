# NS01 · 复放索引

2026-12-27 · gpu39 · [分树](TREE.md) · [读数](REPORT.md)。全部登记使用 MMAD 固定修订和正式哈希清单，`--split mmad`。各 `command` 含权重、父运行及参数，`artifact_uri` 指向逐件原始记录，仓内只附聚合。

| 登记 | 依赖 | 结果文件 |
|---|---|---|
| [NS01-design](../runs/20261227T085859Z-gpu39-072deecb1263486ba09bb28ef583ccc5.json) | [NO01 题单](../runs/20261227T083610Z-gpu39-fae9e2e46e654dc09c01074fb96a4ef7.json)、[NO00 字段](../runs/20261227T083502Z-gpu39-730a793f4f4444fbb87df510e6e5fb1e.json)、[语义](../runs/20261227T083907Z-gpu39-a5db99b13288427d8225dd3e67c3c432.json) | [双语模板](../../linguaqa/design.py)、[词元数](length.csv) |
| [NS01-read3](../runs/20261227T085935Z-gpu39-503dd6215789455dba7f33a239948fb3.json) | design、[NO01-3B](../runs/20261227T083648Z-gpu39-47742c229a7d49b0b47173bdda5b5484.json)、[NO02-3B](../runs/20261227T083958Z-gpu39-d207fd95fc3941838adfb49c05617da2.json) | `read.jsonl`、`blindA.json`、`blindB.json` |
| [NS01-read7](../runs/20261227T085934Z-gpu39-aab156210236487292e13b036aa72cc7.json) | design、[NO01-7B](../runs/20261227T083648Z-gpu39-a42b53a4ac4c49e1bd1442f3c272280f.json)、[NO02-7B](../runs/20261227T083958Z-gpu39-792dee0e77a4408da6289fc248090027.json)、[权重](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json) | 同上 |
| [NS01-score3](../runs/20261227T090106Z-gpu39-3c53bb8be2624e46b2b32f47fc8ca062.json) | design、read3 及相应 NO01/02 | [实答](3-counts.csv)、[同图变化](3-moves.csv)、[一致性](3-agreement.csv)、[双重差](3-edges.csv)、[配对](3-matched.csv) |
| [NS01-score7](../runs/20261227T090215Z-gpu39-d5abe0596ecc47c9ac206382e986fdb4.json) | design、read7 及相应 NO01/02 | [实答](7-counts.csv)、[同图变化](7-moves.csv)、[一致性](7-agreement.csv)、[双重差](7-edges.csv)、[配对](7-matched.csv) |

五次登记均通过。两次推理分别用 87.18 和 160.03 秒，含加载、校验和输出。每个模型核 19 图 × 5 臂 × 5 道原英文，475 份实答、词元与首答候选分数等完整记录和 NO01/02 一致，无图同题也一致。最后一条固定长问在两个批次与旧记录同值。首图原生与均值检查各 3 行、两轮共 12/12 首选与单读相同，批读和单读的候选 logit 最大差 3B 为 .03125，7B 为 .046875。权重组核视觉内容和锚点与均值一致。两模型均未触发非有限值恢复。每次评分运行[四项模拟测试](../../tests/test_linguaqa.py)，均通过。各仓内 CSV 从对应登记原样复制，模型前缀仅用于区分文件来源。
