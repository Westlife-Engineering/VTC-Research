# 实验索引

<!-- BEGIN GENERATED INDEX -->

| ID | 实验 | 状态 | 核心结论 | 下一步 |
| --- | --- | --- | --- | --- |
| E001 | [R1 作者路径回归与扩测](E001-qwen-public-replay/README.md) | 回归通过 | 14,658 条旧记录逐题一致 | 对照工业召回与误报 |
| E002 | [R2 补方 1008² 论文工作点复核](E002-qwen-ocrbench/README.md) | 同工作点复核完成 | SDPA 将完整输入分差缩至 23 分，Q 两档仍差 170 与 223 分 | 只在共同宿主内比较 |
| E003 | [M1–M4 工业路由与成对归因](E003-industrial-quality/README.md) | 四库配对复核通过 | 区域配额能增加覆盖，ERC 与目标的关系依宿主和任务变化 | 结合独占测速结果确定后续工业路由的优先对照 |
| E004 | [同卡时延与等时缩图](E004-deployment-cost/README.md) | 原定与追加后端单卡测量均通过 | C 的读数首词在 7B 上节省约 13%，在 3B 上仅约 1%–3%，3B Q 反而更慢 | 在目标部署环境按固定输出与报警约束复验小幅收益 |
| E005 | [DivPrune 的局部异常覆盖与微小缺陷召回](E005-divprune-anomaly-routing/README.md) | 本地静态准备，未运行模型 | 待检验动态覆盖能否优于静态加权和无正常库的空间抑制 | 共享基线登记后，在授权范围内复验 SDPA 并冻结 KSDD2 开发参数 |

<!-- END GENERATED INDEX -->
