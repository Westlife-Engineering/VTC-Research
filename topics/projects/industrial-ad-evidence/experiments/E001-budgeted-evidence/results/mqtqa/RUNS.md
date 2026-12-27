# OE · MQT-LLaVA 工件与运行索引

[方案与分支](TREE.md) · [结果](REPORT.md) · [OC00 面板](../slotqa/REPORT.md) · [OC01 题目](../../slotqa/design.py)

适用 gpu39 上 E001 的 `./run`。每行链接到对应注册，`artifact_uri` 指向仓外目录。由 `config.json` 读取有序父链、参数和 GPU，由 `source.json`、`artifacts.json` 核对代码、日志和产物。墙钟为整个原子任务，含装载和核验，无逐件服务时间含义。全部沿用已开放 MMAD 的 `juice_bottle` 六十张，未新增数据、训练或依赖。

- [ME00-assets](../runs/20261227T060545Z-gpu39-d40fb7e207134135aa70a04049a9614e.json) 核定 LLaVA、CLIP、旧环境及源码清单。[OC00-atlas](../runs/20261227T093730Z-gpu39-bd363abc97c74670a0eedfc2f21d52dc.json) 供匿名 `queries.jsonl`，[OC00-verify](../runs/20261227T093835Z-gpu39-f7e3da97101c4af98c1db29c0fbf7b09.json) 供 `labels.jsonl` 和五态内次序。
- 本支使用 `--model gordonhu/MQT-LLaVA-7b@089bfb3094e9c8c27c8cc557fc3e1a54bd3394ee --split mmad` 中的模型版本。数据清单为 `/home/zengzx/vtc-assets/datasets/industrial/MMAD/.verification/manifest.jsonl`。
- 主评分的 `suite` 分 `pilot` 先导 10 瓶、`rest` 余 50 瓶、`all` 合计 60 瓶。各图所有臂共用相同 CLIP 前向，原生回归另计。`blind` 按一次无图输出复制给所有标签计分。

| 运行 | 状态 | 秒 | 核查入口 |
|---|---|---:|---|
| [OE00-assets](../runs/20261227T094643Z-gpu39-8ef1c88baf7545c7a89d3c606468c321.json) | 通过 | 60.38 | [assets.py](../../mqtqa/assets.py) 核本地摘要、安装清单、候选词片、每态先导两件 |
| [OE00-pilot7](../runs/20261227T094852Z-gpu39-ef6d2d7ba22f40549eba77ccfb93729b.json) | 失败 | 27.27 | `stdout.log` 在参数核对时遇 BF16 与 FP16 直接精确比较失败，无任务结果 |
| [OE00-pilot7-r1](../runs/20261227T094931Z-gpu39-10b8257810394d3aa00efaa956574484.json) | 通过 | 98.17 | [engine.py](../../mqtqa/engine.py) 挂失败父，按目标精度复核。保留原始舍入和视觉塔差值。先导 [read.py](../../mqtqa/read.py) 用归档版本 |
| [OE00-score7](../runs/20261227T095110Z-gpu39-d24666cfb6684507a45631cb2d9f4f61.json) | 通过 | 0.82 | [score.py](../../mqtqa/score.py) 先导评分，核扩组判据 |
| [OE01-rest7](../runs/20261227T095241Z-gpu39-de9dbf998cd447b7a369cf3f7e45ecab.json) | 通过 | 348.47 | 冻结原题，测其余 50 瓶。保留完整组截前 64 项的逐题复读 |
| [OE01-score7](../runs/20261227T095831Z-gpu39-b7b6da10443745c29aa4958dcba411c9.json) | 通过 | 1.16 | [最终评分](../../mqtqa/score.py) 回归先导和[单测](../../tests/test_mqtqa.py)，核两批无图、文字工单及 60 张图身份 |

### 产物导航

- 资产核查的 `summary.json` 载有八个模型文件的固定摘要、压缩器、环境、分词边界和先导票据。CPU 核完整原件，GPU 对照路径、元数据和来源。
- 两次通过的 GPU 登记各存 `loading.json`、`projector.json`、`pip-freeze-effective.txt`、`summary.json`、`read.jsonl`、`records.json`、`blind.json`。分别可查装载、权重差、实际依赖、原生回归、图像与投影摘要及原始逐题答码、文字工单、无图答案。两批的 `records.json` 和 `blind.json` 内容完全相同。
- 合并评分读先导与余组原始答码。先导部分排除新增 slice64 后，逐行核原有六表 `counts.csv`、`questions.csv`、`order.csv`、`details.csv`、`outputs.csv`、`flips.csv`。按序可查分状态汇总、回答直方图、同数量对、逐瓶结果、逐题输出和臂间得失。原始与还原语义的逆码分开。其余 `prefix.csv` 载每图截断检查，`language.csv` 为五态给真值文字，`coupling.csv` 为数签到其他题得失的交叉表，`transitions.csv` 为同色对排序迁移，平局计半。
