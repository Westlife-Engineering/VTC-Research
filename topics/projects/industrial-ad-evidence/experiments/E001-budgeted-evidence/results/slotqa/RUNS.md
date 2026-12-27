# OC · 登记

2026-12-27 · gpu39 · [分树](TREE.md) · [报告](REPORT.md) · [MMAD 修订清单](../multitask/DATA.md)。原图缩略图、标签和逐瓶输出仅留仓外。未动预留。每次均以 `./run` 和 `--split mmad` 注册。

| 登记 | 直接父 | 仓外证据 |
|---|---|---|
| [OC00-atlas](../runs/20261227T093730Z-gpu39-bd363abc97c74670a0eedfc2f21d52dc.json) | [NO00 冻结](../runs/20261227T083502Z-gpu39-730a793f4f4444fbb87df510e6e5fb1e.json)、[核对](../runs/20261227T083652Z-gpu39-f5ab41de4a824b91b497a0e82388b3b6.json)、[NV00](../runs/20261227T090831Z-gpu39-c322e03bac3e43dd8498c14fe6b95a14.json) | `atlas.jsonl`、五张同规格图版、`queries.jsonl`，CPU 7.51 秒 |
| [OC00-verify](../runs/20261227T093835Z-gpu39-f7e3da97101c4af98c1db29c0fbf7b09.json) | atlas | `labels.jsonl`、`colors.csv`，CPU 0.83 秒 |

[图版与掩码](../../slotqa/atlas.py) · [人工复阅与核对](../../slotqa/verify.py)

| 登记 | 直接父 | 仓外证据 |
|---|---|---|
| [OC01-read7](../runs/20261227T093921Z-gpu39-06462d0ad6194cb1972c7bca7a3c767b.json) | atlas、[M03 权重](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json)、verify | `read.jsonl`、`blind.json`、`records.json`，双卡 119.89 秒 |
| [OC01-score7](../runs/20261227T094126Z-gpu39-372096765c204aaba5931092fb2d16d3.json) | atlas、verify、read7 | `decisions.jsonl`、[状态](actions.csv)、[分差](paired.csv)、[翻转](flips.csv)、[错图](mismatch.csv)、[回答](outputs.csv)、[语言](language.csv)，CPU 6.10 秒 |
| [OC01-pairs7](../runs/20261227T094219Z-gpu39-bf5d667de42e4a1ab162dbfb42e9843a.json) | score7、read7 | 看过主结果后的 `pairs.jsonl` 和[子集表](subsets.csv)，CPU 0.83 秒 |

[问题](../../slotqa/design.py) · [读图](../../slotqa/read.py) · [判定](../../slotqa/measure.py) · [聚合](../../slotqa/score.py) · [子集](../../slotqa/pairs.py) · [主测试](../../tests/test_slotqa.py) · [子集测试](../../tests/test_slotqa_pairs.py)

五次登记均通过。首图各臂六问单条与并批首词 18/18 一致，最大 logit 绝对差 .046875。原生另核六问直接前向全向量。未触发非有限值恢复。四项测试核编码方向、工单一致、视觉行位置、子集歧义及越界拒判。仓内不存逐件原图、原始应答或私有票据。
