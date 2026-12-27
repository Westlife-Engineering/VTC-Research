# PD · 运行与证据

2026-12-27 · gpu39 · CPU · MMAD 开发集。均通过 E001 的 `./run` 入账。登记链接含命令、快照、原件目录和父编号。四个共同父节点为 [MR02 3B](../runs/20261227T072111Z-gpu39-b0dde4a185dd450a98202564c090b041.json)、[MR02 7B](../runs/20261227T072313Z-gpu39-b8d624a5ccc3472db1c2cc964a9f8946.json)、[NZ01 3B](../runs/20261227T093309Z-gpu39-8b856c972b304adf891c1aa66f605a01.json)、[NZ01 7B](../runs/20261227T093405Z-gpu39-4c19ead485eb4948aef4d41706c6e117.json)。第二项起逐项另接前一 PD 运行。原件经 `common.parent_file` 核对回执。

| 运行 | UTC 与登记 | 结果 | 摘要 |
|---|---|---|---|
| PD00-check | [11:58:10](../runs/20261227T115810Z-gpu39-c8f28ba63f2f457aaac2f99274b00813.json) | 通过 | [三个合成检查](../../tests/test_contextinteraction.py) |
| PD01-masks | [11:58:46](../runs/20261227T115846Z-gpu39-319980c18c25433fb7aa980986c8d719.json) | 通过 | [互补](mask.csv) · [同图换问](control.csv) |
| PD02-transfer | [12:00:00](../runs/20261227T120000Z-gpu39-145e8105338d4d41b18fea63f038a173.json) | 通过 | [删行](totals.csv) · [强度](align.csv) · [分配](policy.csv) |
| PD03-action | [12:01:17](../runs/20261227T120117Z-gpu39-1c419cf9697b4539819f135e2b402fd6.json) | 通过 | [交叉](cross.csv) · [按来源](sources.csv) · [等宽](choices.csv) · [去一图](check.csv) |
| PD04-veto | [12:02:05](../runs/20261227T120205Z-gpu39-b52d19beeec840a495224cfafa527e04.json) | 通过 | [否决](veto.csv) · [分项](tails.csv) |

共 5 条通过，无失败或未完，均为 CPU 重评分，新增 0 GPU·h。表格直接复制自本机对应运行目录，未做列筛选。
