# RE · 运行登记

[分树](TREE.md) · [结果](REPORT.md) · [造图](../../retakeupdate/panel.py) · [读出](../../retakeupdate/read.py) · [评分](../../retakeupdate/score.py) · [测试](../../tests/test_retakeupdate.py)

2026-12-27，gpu39，Tier 3。数据 Real-IAD/Real-IAD@6713deac4c5fb286c2139b2d674258a25af5ddde，trainfit 清单 e0b09fdcc0675cb75141972af6db52241799083edd3effbf43cec4b85b206581。模型 Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b821cf421d4f5eb2576359d3770cd3，沿用 [Engine](../../engine.py)，fp16、SDPA、seed 42，Torch 2.5.1+cu118、Transformers 4.51.3。每次 ./run 独立快照，完整命令和原件路径见登记。每个原件目录下 artifacts.json 核对原始输出哈希，source.json 核对脚本。仅质量评测。

| 原子 | 状态 | 秒 | 内容 |
|---|---|---:|---|
| [RE00-mask](../runs/20261227T132113Z-gpu39-0690db87356d4a7e82087e7e137d741d.json) | passed | 6.82 | CPU。继承 [OO00](../runs/20261227T103807Z-gpu39-9917c3205b834b738c98c290bd8b6525.json)，重建六张底图，pairs.jsonl 固定图对、遮挡、目标、RGB 摘要。 |
| [RE01-read](../runs/20261227T132204Z-gpu39-84367441a9f34174a0f3202890fb7631.json) | passed | 144.13 | RTX 2080 Ti 第 5 卡，0.040036 GPU·h。pred.jsonl 按例存六臂内容摘要、四问生成与首词候选分数。summary.json 存题面、模板、位置、行摘要和单序列抽核。 |
| [RE01-score](../runs/20261227T132432Z-gpu39-cf432c39585643efb5734ca26956ef28.json) | passed | 8.48 | CPU。4 项单测通过，重建、核序和配对验收，details.csv 留仓外，导出 groups.csv、effects.csv。 |

共 3 项，顺次为父子。四问同批逐序列贪心，每问上限 8 词元含终止符，互不提供答案。相同内容张量、题面、位置的四问复用一次。共 480 组实际生成，展开为 120 × 6 组。首组单图五臂各抽两问，双图四问全抽。14 个批内首词与各自单序列首词一致。三项登记和原件哈希、本分支脚本快照与两张导出表均已在 gpu39 回读核对。

## RE02 · 撤回

[干预与回放](../../retakeupdate/withdraw.py) · [复核](../../retakeupdate/withdraw_score.py) · [增补测试](../../tests/test_retakeupdate_withdraw.py) · [撤回表](withdraw.csv)

| 原子 | 状态 | 秒 | 内容 |
|---|---|---:|---|
| [RE02-withdraw](../runs/20261227T133837Z-gpu39-1e48e34d15724f0da14b64ed13d4f779.json) | passed | 124.57 | 承接 RE01-read、RE01-score。RTX 2080 Ti 第 7 卡，0.034603 GPU·h。48 对各两端 × U、K、P = 288 组四问。withdraw.jsonl 保存图像与记录摘要、变化行、实答和单序列回放。 |
| [RE02-score](../runs/20261227T134047Z-gpu39-8e0eff038c2d4f8e95e2f950335cf05d.json) | passed | 9.81 | CPU，6 项测试通过。核验图对、提示、哈希、原答、分差与回放，withdraw_detail.csv 留仓外，导出 withdraw.csv。 |

继承 RE01 的模型、数据、部署与贪心上限。此次不复用答案，原端 576 序列与 RE01 比较。两个运行的登记、产物、分支代码与导出表 SHA-256 已回读。合计五项通过，累计约 0.07464 GPU·h。
