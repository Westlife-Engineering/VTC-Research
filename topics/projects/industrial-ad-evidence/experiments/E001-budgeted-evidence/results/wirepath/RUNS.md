# OI · 登记与证据

2026-12-27 · gpu39 · [分树](TREE.md) · [报告](REPORT.md) · [MMAD 修订清单](../multitask/DATA.md)。均为 `./run`、官方清单、`--split mmad`，图版、逐题回答和记录仅留登记的仓外路径。

| 登记 | 直接父 | 证据 |
|---|---|---|
| [OI00-atlas](../runs/20261227T100225Z-gpu39-d53792656301465fa8468378816e5b82.json) | [NO00 冻结](../runs/20261227T083502Z-gpu39-730a793f4f4444fbb87df510e6e5fb1e.json)、[核对](../runs/20261227T083652Z-gpu39-f5ab41de4a824b91b497a0e82388b3b6.json) | CPU 3.23 秒。五张纵排图版、`queries.jsonl`、`context.jsonl` |
| [OI00-verify](../runs/20261227T100334Z-gpu39-0846c21094a5428fbbfc1c0136856481.json) | atlas | CPU 2.80 秒。人工录入与中间 RGB 核对，`labels.jsonl` |
| [OI00-ends](../runs/20261227T100615Z-gpu39-0e042d275c88462091e0c8940e3cfe3b.json) | atlas、verify | CPU 9.96 秒。50 个统一朝向端头和顺序 `order.jsonl` |
| [OI00-cross](../runs/20261227T100654Z-gpu39-5a11ef289a5d4db4ab339b4a06e32f3b.json) | ends、verify | CPU 1.06 秒。第二轮读位及与原位的对照 `pairs.jsonl` |

[整图](../../wirepath/atlas.py) · [人工与色彩](../../wirepath/verify.py) · [单端](../../wirepath/ends.py) · [第二轮复核](../../wirepath/cross.py)。OI00 后两项在 OI01 图像推理中并行进行，后者未作速度比较。

## OI01

| 登记 | 直接父 | 证据 |
|---|---|---|
| [OI01-read7](../runs/20261227T100425Z-gpu39-d7eb397ecbd040f2ab3d9ddeb37822d7.json) | OI00-atlas、[M03 权重](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json)、OI00-verify | **incomplete**，双卡时间上界 264.94 秒。包装器返回 143，观察到 22/25 后子进程仍运行，最终日志到 25/25。确认子进程已消失后，经[现有脚本](../../integrity/interrupted.py)登记退出码不可知，不用其回答计分。保留 `interruption.json` 与全部输出。|
| [OI01-read7-retry](../runs/20261227T100905Z-gpu39-f4c525846dc640839f9f18eaf612e52a.json) | 原三父、read7、cross | 双卡 251.54 秒，`read.jsonl`、`blind.json` 与模板及数值检查 |
| [OI01-score7](../runs/20261227T101322Z-gpu39-e8ff8c73212a446fbe3906993d019008.json) | atlas、verify、read7-retry、read7、cross | CPU 5.82 秒。各问计量、`decisions.jsonl`、隐藏来源后的 `review.jsonl` |
| [OI01-review7](../runs/20261227T101345Z-gpu39-8336138c2cb84188b876a29527a1154b.json) | score7、read7-retry、verify | CPU 0.86 秒。人工编码映回原答 `reviewed.jsonl` |

[问题与选行](../../wirepath/design.py) · [推理](../../wirepath/read.py) · [前件核验](../../wirepath/receipt.py) · [实答计量](../../wirepath/measure.py) · [汇总](../../wirepath/score.py) · [三项测试](../../tests/test_wirepath.py) · [人工编码](../../wirepath/coding.py) · [复核](../../wirepath/review.py)

重跑保留同一推理、选行与读取源码，输出 `read.jsonl`、`blind.json` 分别与中断登记的 SHA-256 相同。只计重跑。首图 56 项单条与并批首词核对，55 项首选相同。例外是均值 49 的左侧总数问题，保留原并批实答，未据此调口径。所有核验最大 logit 差 .0625。19 项另有原生前向整向量核验。没有非有限值恢复。测试核选行、顺序、格式、偏差符号和镜像换端。

## OI01a

| 登记 | 直接父 | 证据 |
|---|---|---|
| [OI01a-long7](../runs/20261227T101436Z-gpu39-96ddeb8a1e4c406fa5d6baa5ab8fe944.json) | atlas、M03、read7-retry、review7 | 双卡 169.11 秒。`long.jsonl` 含 51 个原答前缀核对，`review.jsonl` 含 44 个去重答复 |
| [OI01a-finish7](../runs/20261227T101744Z-gpu39-518f24547f6a4a0aa8486c4ed0e79cd7.json) | long7、verify、review7 | CPU 0.85 秒。人工复核映回 `checked.jsonl`，[汇总](long.csv) |

[延长与词元回归](../../wirepath/long.py) · [人工复核](../../wirepath/coding_long.py) · [计分](../../wirepath/finish.py)

全分枝 10 个登记，其中 9 次通过，一次中断并完整重跑，未使用中断原答评分。上限 128 仍有 9 条有图回答未正常终止，按图全部保留。
