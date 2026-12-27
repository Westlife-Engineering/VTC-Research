# RB · 运行登记

gpu39，2026-12-27，Tier 3。各项链接到命令、来源快照、父运行和仓外证据。

| 任务 | 登记，UTC | 状态 | GPU·h |
|---|---|---|---:|
| RB00-tests | [20261227T131342Z … 4f2b5b36](../runs/20261227T131342Z-gpu39-597b31b05f93455e88e8e9d94f2b5b36.json) | passed | 0.000000 |
| RB01-7B | [20261227T131428Z … de98d60c](../runs/20261227T131428Z-gpu39-89ca4c23953f40558162ded4de98d60c.json) | passed | 0.054661 |
| RB00-sign | [20261227T131546Z … dd5c4c53](../runs/20261227T131546Z-gpu39-a1f157afd028456b8061192cdd5c4c53.json) | passed | 0.000000 |
| RB01-score-7B | [20261227T131611Z … 424ee5f6](../runs/20261227T131611Z-gpu39-31db706a4df54e629543c0dd424ee5f6.json) | passed | 0.000000 |
| RB01-LLaVA7 | [20261227T131628Z … 69fdbb23](../runs/20261227T131628Z-gpu39-d1788b701ea44b53921eb4c469fdbb23.json) | failed | 0.002512 |
| RB01-LLaVA7-retry | [20261227T131646Z … 2a050e0e](../runs/20261227T131646Z-gpu39-c920b62689d84f1292817bd92a050e0e.json) | passed | 0.042537 |
| RB00-cancel | [20261227T131728Z … ec742fe9](../runs/20261227T131728Z-gpu39-73a15772c9884300bcc6ac1cec742fe9.json) | passed | 0.000000 |
| RB01-score | [20261227T131807Z … 53ac86e0](../runs/20261227T131807Z-gpu39-4c631f2e05c34c6a9133a53753ac86e0.json) | passed | 0.000000 |

共 8 条登记，1 条失败，累计 0.09971 GPU·h。

LLaVA 首次启动增加了 Qwen 评分作为沿革，入口仍按五个父运行解包，加载前退出。修正后保留五个输入位置，追加评分及失败记录，重跑通过。RB01-score 汇总两个成功的预测运行，评分测试关联先导评分。
