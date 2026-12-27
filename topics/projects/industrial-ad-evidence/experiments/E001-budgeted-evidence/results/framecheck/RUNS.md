# PT · 运行登记

2026-12-27，gpu39，Tier 3 开发。[问题与预设](TREE.md) · [结论](REPORT.md) · [生成](../../framecheck/predict.py) · [评分](../../framecheck/score.py) · [几何和路由测试](../../tests/test_framecheck.py)

每条登记保留命令、父 Run、资产版本、源码摘要、设备、环境及 `artifacts.json` 回执。原始目录为 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/runs/<run_id>/`。模型 Qwen/Qwen2.5-VL-7B-Instruct @cc594898137f460bfe9f0759e9844b3ce807cfb5，数据 jiang-cc/MMAD @13e5c0e403fb9c9a09babfab20027bc03736fb97 及 jam-cc/MMAD @49db95b39b49acd344c7b915d0b422b09d303102，清单 SHA-256 `7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b`。本机已有 [MF 面板](../runs/20261227T061910Z-gpu39-df2e9eb64e3245568fc3ca8894726907.json)、[双卡核验](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json)、[NL 原图评分](../runs/20261227T082731Z-gpu39-49c190c7074848cfaeb9856be6ee0ae1.json)。无训练。

- [PT00-frame7-01](../runs/20261227T125236Z-gpu39-a6702da355fc4ec8890dd18e3db758c7.json) 为 MVTec-AD、MVTec-LOCO。
- [PT00-frame7-23](../runs/20261227T125236Z-gpu39-009828c3a3df4d32b52ad9d3f19566ac.json) 为 VisA、GoodsAD。

两组各 48 件。每件四视图并批，单图独立指令。视觉塔按单视图运行，四视图各用原生和均值生成一次。每组 pred.jsonl 存框原文和 token、停止原因、帧与视觉向量摘要，summary.json 存实际布局和首词核验。FP16，SDPA，torch 2.5.1+cu118，transformers 4.51.3，seed 42，双卡按层分配见 [Sharded](../../contrast/language.py)。实际吞吐只用于分片调度。

两批双卡分别 237.63、217.66 秒，合计约 0.253 GPU·h，均通过。

- [PT01-score7](../runs/20261227T125639Z-gpu39-cc0a2b73bd304cedb509dca1d84baef6.json) CPU 14.61 秒，失败。生成逐图记录后，错配距离汇总缺少 `statistics.mean` 导入。保留失败登记和日志，未采用部分输出。
- [PT01-score7b](../runs/20261227T125659Z-gpu39-c1201cdbcb674693bf2a70a2740048ad.json) CPU 14.76 秒，通过。恢复导入并沿用两批预测。核验父回执、顺序、原图摘要、变换像素、输出 token、模板、布局、坐标、NL 原图中心命中和几何单测。images.csv 与 risk.csv 存逐件记录。quality.csv 为合法性、命中、长度，route.csv 为分组排序与补看变化，cost.csv 为调用次数及行数，null.csv 为循环错配，motion.csv 为各臂双角都合法时的运动，intervals.csv 为分层自举。route.csv 中 full 只看判错列，同宽替代不产生翻转。分组的 selected 沿用全体选件，不在组内重排。
- [PT02-cross7](../runs/20261227T125800Z-gpu39-99625055bbe541f8a621b984a75d8482.json) CPU 0.90 秒，通过。[交叉评分](../../framecheck/cross.py)只读 PT01-score7b 的 images.csv、risk.csv。fixed.csv 固定同一任务错误再换评分信号，movement.csv 对两臂四种输出全部合法的同件重新计算运动、近距与命中。

收尾自查通过。五条 Run 的登记与原始 run.json 一致，按各自 artifacts.json 回读仓外产物摘要。PT02 源码快照与当前分支代码和测试一致，局部文档链接可达。仅核对同机存储。
