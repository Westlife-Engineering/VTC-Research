# V12 与 V13 的 AD2 登记更正

2026-12-27 · gpu39 · [原分树](TREE.md) · [V12](V12.md) · [V13](V13.md)

最初九次 AD2 调用显式传入了 V03 的 a2.jsonl 和四品开发 split，但我漏传了 `--dataset`，自动登记中的 dataset_revision 和对应 config.dataset 沿用了 Real-IAD 默认值。旧记录保留追溯，科学结果只计一次，计算成本须计两次。V12a 与 V13a 仅核验 Real-IAD 开发源域，原登记正确。按 V 标签、V03 直接父、MVTec、AD2、a2.jsonl 及相关代码路径复查既有登记，V02 至 V11 未发现同类错误。

重放逐级使用更正后的计算父，另将对应原记录附在父列表末尾供核对。统一显式传入 `--dataset MVTec-AD-2@P0-13d63d8f+P2b-ea3732f7`。两次的模型、环境清单、split、清单路径与版本凭据相同。均为 [V03](../runs/20261226T205051Z-gpu39-cf54d569ddeb4d1db8e16f979d6d16f1.json) 已开放四品，清单 SHA256 为 `872e665cf01aab6a4f2d6260cd09386d465844a3cf711877ecff8aa5e6c3b63d`。沿用 16 件正常拟合与原 8 参考形成的距离图，未增添工件。先验固定的常规光与换光口径不变。

## 核对规则

在实验目录执行 `python -B vten/replay_check.py`。该[只读脚本](../../vten/replay_check.py)查登记和原始产物，不打开数据集。除运行配置、日志、计时、代码快照和说明摘要外，逐文件核对内容、字节数和各自原始 artifacts.json 的 SHA256。所列件数包括 NPZ、CSV、逐品特征身份 JSON 和指标 JSON。另核摘要中的父编号替换，V12c-score 由于评分程序扩展到两个版本，共用说明从 “six equal D26b2 heads” 改为 “six equal source heads”。这处说明变更独立核对，V12 仍用原六个 D26b2 头。自 V13c-control 起两版复用同一程序。

| 阶段 | 误登记，停用 | 正确登记，采用 | 比对文件数 |
|---|---|---|---:|
| V12b-336 | [原登记](../runs/20261227T005539Z-gpu39-75277414e77b4c92833fe4b02eb87a30.json) | [重放](../runs/20261227T010546Z-gpu39-837196d6d2184463bf3517c7b614be0d.json) | 9 |
| V12b-392 | [原登记](../runs/20261227T005539Z-gpu39-e4375f7c3a8649a0a303bc2e3fa7bdba.json) | [重放](../runs/20261227T010546Z-gpu39-4c5156a7bfe94f7ebeafe0d99e9a47de.json) | 9 |
| V12c-positions | [原登记](../runs/20261227T005817Z-gpu39-57ed634d359b4125b952e70ba168a92e.json) | [重放](../runs/20261227T010802Z-gpu39-8f2f5373fd2f40698442f200db7524a9.json) | 9 |
| V12c-area | [原登记](../runs/20261227T005829Z-gpu39-a8ce5043a91243e8aaf5682d785ce8d6.json) | [重放](../runs/20261227T010808Z-gpu39-8e559149eeb54bb39e3e40f5b91912c1.json) | 5 |
| V12c-score | [原登记](../runs/20261227T005852Z-gpu39-104aa715997846628db9295074f01085.json) | [重放](../runs/20261227T010821Z-gpu39-f143abe6a20646e3a8f5f4e269f037cf.json) | 11 |
| V13b-positions | [原登记](../runs/20261227T010153Z-gpu39-c251260b509d4df7939577b9374f3204.json) | [重放](../runs/20261227T010824Z-gpu39-214deacd1cbc40029ef5e1cc9c0a72d6.json) | 9 |
| V13c-control | [原登记](../runs/20261227T010234Z-gpu39-9a3b75029dc9451a9fa69fe3e8eae918.json) | [重放](../runs/20261227T010926Z-gpu39-73ee5873c8e9435fbc40ff1337b41ba5.json) | 11 |
| V13c-area | [原登记](../runs/20261227T010308Z-gpu39-dfb20e3e769b4f839d1f00129b37e896.json) | [重放](../runs/20261227T010928Z-gpu39-c2dbb43906004f2ebddb501c9461f162.json) | 5 |
| V13c-score | [原登记](../runs/20261227T010453Z-gpu39-850e5db91038422dbb06b5d65b93c593.json) | [重放](../runs/20261227T010943Z-gpu39-4e79930b97c1421885966e5c69095288.json) | 11 |

九对合计 79 个结果文件全部逐字节相同。原始评分表与名下仓内摘表也逐字节相同。这里只核对重放和已声明的数据范围，没有获得新的独立样本。
