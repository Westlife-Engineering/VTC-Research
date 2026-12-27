# PA · 运行与证据

通过 E001 目录的 `./run` 启动，按父链校验证据。每次登记包含命令、源码摘要、父项、配置、模型与数据版本、实耗、设备及环境。原件保存在 gpu39 的 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/runs/<run_id>/`。逐图记录只留在执行端。以下小表从登记产物复制，按 artifacts.json 逐份复核字节数和 SHA-256。

| 任务 | 登记（UTC） | 结果 | GPU·h | 轻量表 |
|---|---|---|---:|---|
| PA00-bank | [20261227T114635Z … 66cfba53](../runs/20261227T114635Z-gpu39-60599768284042ae9eb2033366cfba53.json) | passed | 0.000000 | [cost](cost.csv) |
| PA00-test | [20261227T114637Z … d21de420](../runs/20261227T114637Z-gpu39-88f19b8277e6487e9c0f90b6d21de420.json) | passed | 0.000000 |  |
| PA01-pilot3 | [20261227T114720Z … ff31db41](../runs/20261227T114720Z-gpu39-0caedd87999f4494956a5aa8ff31db41.json) | passed | 0.018117 |  |
| PA01-score3 | [20261227T114829Z … 78b1a09a](../runs/20261227T114829Z-gpu39-90f4a525946d4207a4bdc6a278b1a09a.json) | passed | 0.000000 | [summary](pilot-summary.csv) · [pairs](pilot-pairs.csv) · [tasks](pilot-tasks.csv) |
| PA02-rest3-02 | [20261227T114916Z … d0a9b210](../runs/20261227T114916Z-gpu39-04f815c4334546c9b0c711f6d0a9b210.json) | passed | 0.050594 |  |
| PA02-rest3-13 | [20261227T114916Z … 559412cc](../runs/20261227T114916Z-gpu39-1b788b7fe6c942b8b7415970559412cc.json) | passed | 0.051272 |  |
| PA02-test | [20261227T115034Z … 01f1f355](../runs/20261227T115034Z-gpu39-4061618564b6405da40c495101f1f355.json) | passed | 0.000000 |  |
| PA02-score3 | [20261227T115226Z … 3f07f882](../runs/20261227T115226Z-gpu39-349a5d25106d4378a36c3cfe3f07f882.json) | passed | 0.000000 | [summary](rest-summary.csv) · [pairs](rest-pairs.csv) · [tasks](rest-tasks.csv) |
| PA02-product | [20261227T115240Z … cde0ac95](../runs/20261227T115240Z-gpu39-b94ba8ec44ee4a24bbc2a64bcde0ac95.json) | passed | 0.000000 | [ledger](ledger.csv) · [contrasts](contrasts.csv) |

共 9 次登记，合计 0.119983 GPU·h。仅说明资源占用，质量实验允许并行。

summary 按来源和全体列出同图全对、实答与失真。gain/loss 比原图增减的全对图数，up/down 为增减的正确题数。pairs 为 b 换到 a 的逐题变化，closer_answer/farther_answer 均指与原图回答的一致性。tasks 按题型列出。
