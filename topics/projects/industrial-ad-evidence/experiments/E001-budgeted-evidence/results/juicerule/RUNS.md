# RJ · 运行与验收

[方案](PLAN.md) · [报告](REPORT.md) · [MMAD 版本与清单](../multitask/DATA.md) · [NO00 准入](../locofields/RUNS.md)

2026-12-27 gpu39，Tier 3。各登记的 `command` 为实验目录内的重放命令，`artifact_uri` 和 `snapshot_uri` 给出仓外原件与当时快照，`artifacts.json` 核字节和摘要。均用 `./run`，MMAD 修订清单，`--split mmad`。7B 质量前向按层分到两张自动锁定的 RTX 2080 Ti，FP16、SDPA，不训练。每次单独启动，不改权重。模型为 Qwen2.5-VL-7B-Instruct，修订 cc594898137f460bfe9f0759e9844b3ce807cfb5，沿用 [M03 来源](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json)。

| 登记 | 直接前件 | 验收与仓外原件 |
|---|---|---|
| [RJ00-atlas](../runs/20261227T133441Z-gpu39-58f4de321ab746c1952526a0e0160173.json) | [NO00 冻结](../runs/20261227T083502Z-gpu39-730a793f4f4444fbb87df510e6e5fb1e.json)、[核对](../runs/20261227T083652Z-gpu39-f5ab41de4a824b91b497a0e82388b3b6.json)、[OC00](../runs/20261227T093730Z-gpu39-bd363abc97c74670a0eedfc2f21d52dc.json)、[NP01](../runs/20261227T084222Z-gpu39-af9e8d78cd4a4846b7038caafe5fa6ca.json) | CPU 5.45 秒通过，`icon.png`、`liquid.png`、`queries.jsonl` |
| [RJ00-review](../runs/20261227T133520Z-gpu39-f3893d1c74364adaada11945be992342.json) | atlas | CPU 1.24 秒通过，`review.jsonl`、`bottles.jsonl`、[九格](cells.csv) |
| [RJ01-read7](../runs/20261227T133632Z-gpu39-ab3e41194cb54934aa2cfa2f877c2c45.json) | review、M03 | 双卡 155.58 秒通过，`read.jsonl`、`records.json`、`summary.json` |
| [RJ00-audit](../runs/20261227T133827Z-gpu39-2278e3dcf9cf46458cd17d3ea20f2ded.json) | review | CPU 1.26 秒失败，`stdout.log`。误用 NP01 的 inputs 父清单核摘要，在断言处停止 |
| [RJ00-audit-r1](../runs/20261227T133835Z-gpu39-b1ec81589e0f442d9260b1189755cb86.json) | review、audit | CPU 1.31 秒通过，沿用 NP01 自带读取器核 inputs_digest，[历史查询重合](exposure.csv)与[液色](liquid.csv) |
| [RJ01-score7](../runs/20261227T133919Z-gpu39-ceebc552dbe1485dadee0e26a471f658.json) | review、read7、audit-r1 | CPU 1.09 秒通过，`scored.jsonl`、[动作](decisions.csv)、[字段](fields.csv)、[混淆](confusion.csv)、[成对](pairs.csv)、[救丢](shifts.csv)、[步骤交集](joint.csv) |
| [RJ02-code7](../runs/20261227T134048Z-gpu39-71267c9b75914c5191297b72f6d31e76.json) | review、M03、read7、score7 | 双卡 122.50 秒通过，`read.jsonl`、`records.json`、`summary.json` |
| [RJ02-score7](../runs/20261227T134254Z-gpu39-e60c92fb916d44909f8b545cf638e559.json) | review、read7、RJ01-score7、code7 | CPU 0.95 秒通过，`codes.jsonl`、[回答](codes.csv)、[同题救丢](code_shifts.csv) |

两次 GPU 运行合计约 0.1545 GPU·h。时间含加载和自核，只作资源记录。每次首张照片取三题，原行先核原生与手工拼接的整词表分数完全一致，各臂再核单问与并批。RJ01、RJ02 首词一致分别为 9/9、6/6，最大绝对 logit 差 .046875、.037109375，未触发非有限值修复。RJ02 两臂 18 张的像素、内容摘要和保留位置均与 RJ01 相同。两次计分随运行分别执行[三项主测试](../../tests/test_juicerule.py)和[两项答码测试](../../tests/test_juicerule_codes.py)，覆盖置换、对照配对、判空、真值、救丢、答码方向与改签身份。

RJ01 的 `target` 只问工单要求的果签，`compare` 把这个回答与实读果标送程序判等，`lookup` 以实读两字段外查，`transcript` 用实读字段重问文字版本。RJ02 的 `first+last`、`keep+replace` 要求两次语义都对，`changed` 指归一语义不一致。`action` 要求改对具体果签，`binary` 只分保留、改签。`codes.csv` 中的救丢相对于同题原答码，二选时也把原答码归为两类。`code_shifts.csv` 比 196→均值 49。
