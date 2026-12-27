# NY01 · 登记索引

2026-12-27 · gpu39 · [报告](REPORT.md) · [分树](TREE.md) · [MMAD 修订清单](../multitask/DATA.md)。逐盒原始材料保留在登记的仓外目录。

| 登记 | 直接父 | 主要证据 |
|---|---|---|
| [NY01-read7](../runs/20261227T092614Z-gpu39-757abdf052f0486a9172ba5b17b84290.json) | [NV00-review](../runs/20261227T090958Z-gpu39-59f5162c42684d30a7e6102f5a3146a6.json)、[M03 权重](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json)、[NV03-board7](../runs/20261227T091933Z-gpu39-59becd8590cd447187fe9c830a276d8d.json) | `joint.jsonl` 264 个整盘原答与行序、位置、内容摘要，`blind.json` 同问无图 |
| [NY01-score7](../runs/20261227T092747Z-gpu39-f0d22b14d8f848c4b688a56d5165e1c5.json) | NV00-review、NY01-read7、NV03-board7、[NV02-local7](../runs/20261227T091437Z-gpu39-1567236481f540c28a2349853cb78095.json) | [分项](records.csv)、[次序](order.csv)、[成本](cost.csv)、`decisions.jsonl` |

[排序](../../trayread/design.py) · [推理](../../trayread/read.py) · [解析](../../trayread/measure.py) · [聚合](../../trayread/score.py) · [测试](../../tests/test_trayread.py)

双卡 89.97 秒，CPU 2.49 秒，均通过。每臂首盒单条首词与 11 盒并批首选 24/24 相同，数字候选最大 logit 差 .03125。首盒整板 240 光栅核原生前向首词整向量相同。无图首词回归一致。两项模拟检查验证行重排和均值、完整列表、漏项和逆序计量。没有逐步核对长答案与单盒生成的数值一致性。

## NY02 · 前缀与独立支路

| 登记 | 直接父 | 主要证据 |
|---|---|---|
| [NY02-prefix7](../runs/20261227T093047Z-gpu39-a00002c4f09c478a94be00dbf7d6a8e7.json) | NV00-review、同一 M03 权重、NV03-board7、NY01-read7 | `prefix.jsonl` 各格首选及其解码、数字候选分数、坐标和掩码摘要 |
| [NY02-prefix-score7](../runs/20261227T093156Z-gpu39-d672764054b34d5c8ec9ca59a739dbec.json) | NV00-review、NY02-prefix7、NY01-score7 | [命中](prefix_counts.csv)、[翻转](prefix_delta.csv)、[开销](prefix_work.csv)、`decisions.jsonl` |

[输入与读出](../../trayread/prefix.py) · [评分](../../trayread/prefix_score.py) · [单元测试](../../tests/test_trayread_prefix.py)

双卡 64.07 秒，CPU 6.11 秒。两次登记通过。核同题一图原生模板首词 logits 与重放全向量一致。首盒三种配置各取第 1、8、15 格，比较共享同格和抽出可见子序列单独前向，首选 9/9 一致，最大 logit 差 .046875。模拟测试核显式掩码各格可见范围、顺序、坐标和连边。运行时间含加载和核验，不用作服务测速。
