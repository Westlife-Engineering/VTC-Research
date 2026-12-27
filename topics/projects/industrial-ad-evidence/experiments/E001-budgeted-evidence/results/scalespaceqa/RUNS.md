# MY01 · 7B 尺度与编号登记

[分树](TREE.md) · [主要结果](REPORT.md) · [区域映射](../../scalespaceqa/grid.py) · [生成和计数](../../scalespaceqa/read.py) · [评分](../../scalespaceqa/score.py) · [单元测试](../../tests/test_scalespaceqa.py)

2026-12-27 UTC，gpu39，MMAD 固定清单。Qwen2.5-VL-7B-Instruct 版本 cc594898137f460bfe9f0759e9844b3ce807cfb5。直接依赖 [7B 两卡核验](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json)、[MU01-panel](../runs/20261227T071814Z-gpu39-4b90ab16b7e444268ca2760783f60d2d.json) 和 [MU01-pilot7](../runs/20261227T071903Z-gpu39-87771376fc004ab49338e1b94692b36f.json)。每次只占同一组两张空闲卡或 CPU。命令、源码快照与仓外位置见各自登记。

- [MY01-pilot7](../runs/20261227T072936Z-gpu39-980df1c59b4943408d1f826dfe0270d0.json) 未通过。第一对首轮解码时，计数钩子只接收了预填的 inputs_embeds，后继解码改走 input_ids，触发 KeyError。无完整交付。
- [MY01-pilot7-r1](../runs/20261227T073023Z-gpu39-ce7041197c704a42b94708a6c11e7baf.json) 追加失败父，计数钩子兼容两种输入。其余模板、图像、解码及干预维持原设置。cases.jsonl 按对保存两图的原始回答、候选、坐标与内容摘要及每次前向的类型和尺寸。summary.json 含额外原生核验与总调用数。
- [MY01-score7](../runs/20261227T073304Z-gpu39-d15d6c7bcc704ffab95ba4f9a025c625.json) 通过，CPU。调用 MU01 原分差、解码评分及聚合函数，核对图对、三轴、内容和旧结果，执行分区与坐标测试。首轮、重跑、评分分别用时 37.02、156.81、7.54 秒。前两次合计 0.10769 GPU·h，含失败与加载。

| 评分文件 | 内容 |
|---|---|
| reading.csv | 每项任务及全组每种读法。s 是内容输入边长，p 是原生编号所用边长，full 为 392² 完整 |
| pairs.csv | 每对每臂的正确数、分差、稳定性、题型、来源与对号 |
| effects.csv | 同一批对内差值。content 固定位置，span 固定内容，native 同时换两者，anchor 相对 392 完整。swap_content 和 swap_span 分别为两种替换顺序的平均贡献，interaction 为差中差 |
| replication.csv | 每图每个 392 对照相对 MU01 的张量摘要、候选漂移和生成核对 |
| passes.csv、cost.csv | 每图和每臂的编码规模、批量预填、增量调用与生成长度。共享的视觉前向实际次数在原始 summary.json |

## MY01b · 129 对完整和压缩

- [MY01b-all7](../runs/20261227T073523Z-gpu39-7ff3a1c34d98455fa0f985fc0d77d773.json) 通过，两卡 620.48 秒，依赖先导评分与 [MU01-rest7](../runs/20261227T072103Z-gpu39-80bb21dd191e41df8b126a15fd63843e.json) 等。先重复 24 对，再做 105 对。使用 [wide 模式](../../scalespaceqa/read.py)，六臂含新增 full784。full 表示 392 原生，s196.p196 为 196 原生，其余 s*.p* 为 49 行。
- [MY01b-score7](../runs/20261227T074545Z-gpu39-871977459c5646cab7943e6682449dfc.json) 通过，CPU 9.09 秒。[评分脚本](../../scalespaceqa/wide_score.py)中 pilot.csv 比对先导共同五臂，replication.csv 比对 MU01 两个 392 锚点。reading.csv、effects.csv、cost.csv 分 rest、all、pilot，sources.csv 加来源。interaction 为各自原位压到 49 行相对完整读出的效应之差，先 784 后 392。pairs.csv 保存每对、每臂的对比分差、选项与生成评分。原题序与真值代码见冻结面板 pairs.jsonl，生成文本、候选分和坐标摘要见生成登记 cases.jsonl。

## MY02 · 四合一同倍率

- [MY02-all7](../runs/20261227T074910Z-gpu39-2047dace11f14937b732cb2f6d9f0c12.json) 通过，两卡 314.64 秒。[生成脚本](../../scalespaceqa/ratio.py)沿用 MY01b-all7 和评分登记。新增 m196.p784 和 m196.p392 均来自 784 原图、四合一后 196 行，p 为实际位置表。先导和余组各首对重跑 full、full784 和 s784.p784。
- [MY02-score7](../runs/20261227T075427Z-gpu39-e890ac1325b146d49a0392f4954aa983.json) 通过，CPU 8.53 秒。[合并核验与评分](../../scalespaceqa/ratio_score.py)复用 MY01b 六臂，复算并核对 120 个题型、子集、臂组合的五个主字段。content.csv 对应逐图三轴和像素、内容复核，replication.csv 对应三个重跑读法。cost.csv、passes.csv 只计本次实跑，其他臂查 MY01b。reading.csv、sources.csv、pairs.csv 与 effects.csv 采用旧定义。matched_factor 是 784 四合一减自身完整，再扣去 392 四合一减自身完整，subtract 列标出扣去的比较。trajectories.csv 按 392 原生、784 原生、784→196、784→49 的成败组合统计图对数，两种 196 行位置分别计。每次评分均先按父回执核文件内容，全部数表位于相应仓外目录。

## MY03 · 同一支持区域放回细节

- [MY03-all7](../runs/20261227T075700Z-gpu39-a91c9819793b4196b1a85213800af4e2.json) 通过，双卡 334.34 秒。[生成与映射](../../scalespaceqa/zoom.py)从 [ND01b 7B 评分](../runs/20261227T075419Z-gpu39-3bb7c0e56f214b6394a753da137e6420.json)的先导与余组父本读取冻结布局，沿用 [MU02 空间分组](../runs/20261227T072531Z-gpu39-5d52e7d767ff471bb3cb87a8010a1873.json)。density.jsonl 保存 92 对的旧覆盖布局、4 个 196 行干预臂、首对附加重读、每图位置、投影视觉摘要、原始输出与逐次前向。每次只做原位 raw，不加面积偏置。
- [MY03-score7](../runs/20261227T080238Z-gpu39-8a8e8ed187e949408c9837d067100885.json) 通过，CPU 9.89 秒。[重建和评分](../../scalespaceqa/zoom_score.py)核 ND01b，复用 MY01b 与 MY02 已有自然读出。guided.csv 的 side 是输入边长，mean 为各自四合一，hot 和 cold 表示近框与远区，detail 和 repeat 分别为原生细节与重复均值。effects.csv 中 hot.detail 是近框细节减近框重复，interaction 再减远区同一差，hot.net 是近框细节减均匀四合一。side 为 784-392 时取对应效应的配对差，direct 为左项 784 读法直接减右项 392 读法。pairs.csv 含每一对分数，trajectories.csv 为原生与压缩的完整联合状态，retention.csv 按原生状态列出各臂保留数和相对 784 均值的救回、丢失、其余三个 784 选区对照均未救回的增量。passes.csv、cost.csv 和 replication.csv 仅统计新增实跑与回归。

MY01、MY01b、MY02、MY03 均对生成记录使用同一面板与模型版本，按父回执读取，配对事件保留在仓外。所有分片原子时间均小于 1800 秒，首轮失败与成功重试均保留。
