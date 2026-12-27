# NP01 · 登记索引

2026-12-27 · gpu39 · [方案](PLAN.md) · [复核与结果](REPORT.md) · [冻结清单](../locofields/REPORT.md) · [代码](../../liquidqa/protocol.py) · [测试](../../tests/test_liquidqa.py)

所有登记使用 MMAD 修订清单，`--split mmad`。原图、原码、逐题生成和诊断留仓外。记录的 `artifact_uri` 与 `command` 给出路径和重跑命令。7B 沿用 [M03 权重来源](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json)，不训练。

| 登记 | 前件 | 状态 | 内容 |
|---|---|---|---|
| [NP01-panel](../runs/20261227T084222Z-gpu39-af9e8d78cd4a4846b7038caafe5fa6ca.json) | NO00-freeze、NO00-check | CPU 通过 | 48图身份和目标分开，`panel.png` 原图缩略图按票号排序 |
| [NP01-read](../runs/20261227T084329Z-gpu39-efcb643d067b4274b4f4cd3227ca7cfa.json) | panel、权重 | 失败 | 首图重排校验假设有误，未写入逐图结果 |
| [NP01-read-r1](../runs/20261227T084426Z-gpu39-69683079d4c44fcc948c24ab3f447b77.json) | panel、权重、read | 双卡通过 | [推理](../../liquidqa/infer.py) 明确右列锚变化，按内容位置核查辅助臂 |
| [NP01-audit](../runs/20261227T084553Z-gpu39-dda44119c86b4465abd79dd90d76e053.json) | panel | CPU 通过 | [颜色](intensity.csv)、[近远配对](distance.csv)及 `visual.jsonl` |
| [NP01-score](../runs/20261227T084647Z-gpu39-b764a20752a14aa69e6e6a8db519c67f.json) | panel、read-r1、audit | CPU 通过 | [实答](actual.csv)、[分层](color.csv)、[排序](rank.csv)、[对照](paired.csv)及 `scored.jsonl`、`lexicon.jsonl`、`pairs.jsonl` |
| [NP01-occlude](../runs/20261227T084732Z-gpu39-9e659b1313be4d3d8d6f39da8211ef07.json) | panel、权重、read-r1、score | 双卡通过 | 同色近邻 12 对，原图复算与等面积遮挡 |
| [NP01-occlude-score](../runs/20261227T084859Z-gpu39-d95d1eb1ecfb4093876e8d061e9e1e48.json) | score、occlude | CPU 通过 | [遮挡](occlusion.csv)、[开放词去图](free_change.csv)、[同图翻转](changed.csv)及 `intervention.jsonl` |

[选图](../../liquidqa/panel.py) · [颜色计算](../../liquidqa/audit.py) · [分数定义](../../liquidqa/measure.py) · [原图评分](../../liquidqa/score.py) · [遮挡推理](../../liquidqa/occlude.py) · [配对复核](../../liquidqa/occlude_score.py)

首轮失败源于误以为换上锚而按原图位置排序时内容的先后次序也不变。重试保留失败父，按组内对应关系重新排列后逐臂核字节。两次成功推理均为单组双卡，读数分别用 139.9 s 和 86.3 s，含模型加载和各项检查，不能当作单图服务时间。第二次评分通过四项模拟测试，覆盖行坐标、同内容重排、格式与分数分离、并列配对和矩形面积。
