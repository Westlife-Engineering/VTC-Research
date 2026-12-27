# OK · 运行索引

[分树](TREE.md) · [结果](REPORT.md) · [权重与视觉塔边界](../mqtqa/REPORT.md)

仅在 gpu39 使用 E001 的 `./run`，数据清单 `/home/zengzx/vtc-assets/datasets/industrial/MMAD/.verification/manifest.jsonl`，拆分 `mmad`。模型 `gordonhu/MQT-LLaVA-7b@089bfb3094e9c8c27c8cc557fc3e1a54bd3394ee`。登记中的 `artifact_uri` 指向仓外证据，`config.json` 给出命令和有序依赖，`artifacts.json` 给出每项大小与摘要。

四个公共父分别是 [OF00-panel](../runs/20261227T095124Z-gpu39-8c3266eb23d94541b8f2c829a9f62ace.json)（匿名票和真值）、[OE00-assets](../runs/20261227T094643Z-gpu39-8ef1c88baf7545c7a89d3c606468c321.json)（权重、旧环境及原查询算子）、[OE01-score7](../runs/20261227T095831Z-gpu39-b7b6da10443745c29aa4958dcba411c9.json)（词表、加载链）、[OF01a-grade7](../runs/20261227T095619Z-gpu39-d30dff7df509476788e14b3633991376.json)（原题、计分来历）。评分只对照 OF 原题与面板身份，不复用 Qwen 的答码或分数。

| 标签与登记 | 状态 | 墙钟秒 | 内容 |
|---|---|---:|---|
| [OK01-read7](../runs/20261227T102022Z-gpu39-877c953eabc741d08d71650b5c156652.json) | 通过 | 361.64 | [GPU 入口](../../queryfields/read.py)。单组双卡，72 图，2592 次有图问答和 180 次文字控制，另有 12 次原生生成与前向核验 |
| [OK01-score7](../runs/20261227T102625Z-gpu39-126caa42fd404fa9a0bdcb9353214e32.json) | 通过 | 1.41 | [CPU 评分](../../queryfields/score.py)，[五项单测](../../tests/test_queryfields.py)，核票序、图像摘要与候选顺序 |

- GPU 产物 `read.jsonl` 存图像、CLIP 与各臂投影的摘要、实际生成、原始首步 A–D 分数。`templates.json`、`text.json` 存问题与文字控制，`summary.json`、`loading.json`、`projector.json` 和 `pip-freeze-effective.txt` 供核查模型、原生入口和环境。直接提取与截断的数值差另在 CPU `prefix.csv` 按票记。
- 评分产物 `answers.csv` 是按品、轴、全体的分任务成绩，`bare` 严格，`period` 只额外准许一个紧邻句号。`both` 两序全对，`stable` 两序语义相同且合法，`unique_top` 真值在合法候选中唯一领先的次数。答码与词表核查在 `lexical.csv`，`agreement.csv` 给出同件分问合成与联合读的交叉。
- `signal.csv` 的 `pairs` 是图对数，`n` 为图对乘两序，`rank` 即方向率，`bare_both` 是同一序两个工件都实际答对的次数，`bare_both_orders` 是两序均达到该条件的图对数。方向变化和相互作用见 `shift.csv`，逐问得失、跨问得失见 `moves.csv`、`transfer.csv`。变动均为 `arm` 减 `base`。`responses.csv` 存计分用逐票语义值。

## OK02 · 顺时针转 90° 与静态核验

前六个有序父为上述四个公共父、OK01-read7、OK01-score7。OK02-score7 再挂 OK02-read7 与 OK02-static。

| 标签与登记 | 状态 | 墙钟秒 | 内容 |
|---|---|---:|---|
| [OK02-read7](../runs/20261227T102844Z-gpu39-fc8e0ca9be084a0cb3860d0cbcd4cd62.json) | 通过 | 209.64 | [旋转入口](../../queryfields/turn.py)与[几何规则](../../queryfields/rotation.py)。双卡 72 件×3 臂×6 问，另含 180 次文字控制和 12 次原生核查 |
| [OK02-static](../runs/20261227T102911Z-gpu39-2a6981c3b0af49a98192cb6934fbcf16.json) | 通过 | 4.99 | [CPU 静态键](../../queryfields/static.py)，只用已有查询模块权重，不读工件 |
| [OK02-score7](../runs/20261227T103215Z-gpu39-6a400cf69c38494b9f7a6775972b2b76.json) | 通过 | 1.26 | [CPU 配对](../../queryfields/turnscore.py)，回归原始四表，另核[旋转与词序](../../tests/test_queryfields_turn.py)三项测试 |

`profiles.csv`、`centers.csv` 在 OK02-static，分别是头与组的相关、逐查询重心，`head=-1` 为先等权平均再算相关。OK02-read7 的原始产物同 OK01 入口。OK02-score7 中 `rot=0/1` 为原图、旋转，`group` 代表原产品组别，`current_axis` 是当次画面轴。原图部分复算 `answers.csv`、`signal.csv`、`agreement.csv`、`lexical.csv`，共享臂与 OK01 逐行一致。`axis.csv` 中 old、turn 为两方向下倒序减原序的响应变化，y_minus_x 为每产品按当前画面轴对齐后做差，含删一品和重抽界。`mapping.csv` 计语义映射回原画面后的实答得失。

## OK03 · 既有 64 行中的两种翻转及轮移

前八个父与 OK02-score7 相同，第九个父为 OK02-score7。评分再挂 OK03-read7。

| 标签与登记 | 状态 | 墙钟秒 | 内容 |
|---|---|---:|---|
| [OK03-read7](../runs/20261227T103513Z-gpu39-db76042b16dd415b8527c295298eaa99.json) | 通过 | 163.68 | [GPU 读取](../../queryfields/reorder.py)，24 件×2 视图×4 新排列×6 问，共 1152 次生成，另含 24 次端点复读 |
| [OK03-score7](../runs/20261227T103758Z-gpu39-bf7eaf706ab14726b407790fc0d3d2ba.json) | 通过 | 0.87 | [CPU 配对](../../queryfields/orderscore.py)，[两项置换单测](../../tests/test_queryfields_order.py)，复用 OK01/02 的端点原始实答与静态重心 |

GPU `summary.json` 保存各完整置换索引、复读误差及资源记录，`read.jsonl` 保存新增排列的投影摘要、实答和候选分数。CPU `answers.csv` 给出两种判读、两序及相对 q64 的变化。方向率看 `groups.csv` 全体与原、转两组，以及 `signal.csv` 逐品。`effects.csv` 中 x、y 为相应问轴方向率的新排列减基准，y_minus_x 再将两者按上下减左右，后六列为各品的同口径差值。`geometry.csv` 按 64 个向量序号分别比每种排列与 q64 在相同位置的原始权重重心。
