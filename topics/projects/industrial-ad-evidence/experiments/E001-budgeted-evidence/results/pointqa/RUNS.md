# NL01 · 直接定位登记

[设计](TREE.md) · [报告](REPORT.md) · [生成](../../pointqa/read.py) · [解析和几何](../../pointqa/rules.py) · [评分](../../pointqa/score.py) · [单测](../../tests/test_pointqa.py)

2026-12-27 UTC，gpu39，MMAD 原始先导，Qwen2.5-VL-7B-Instruct @cc594898137f460bfe9f0759e9844b3ce807cfb5。依赖 [MF01 面板](../runs/20261227T061910Z-gpu39-df2e9eb64e3245568fc3ca8894726907.json)、[双卡原生核验](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json)、[MF01-pilot7](../runs/20261227T062253Z-gpu39-ee7963a44ac74886848d452e552a5624.json) 和 [NH02-all7](../runs/20261227T080733Z-gpu39-08fb17246bfc4dfa960aeb7c7bd588db.json)。只处理面板先导的 16 张异常图。源文件、版本、调用参数与仓外存储位置以逐次登记为准。

- [NL01-pilot7](../runs/20261227T081548Z-gpu39-7bc1fc032470438caf5f5f7d735484fa.json) 双卡 93.19 秒。points.jsonl 保存 16 件的图像标识、正常参考摘要、B16 偏离、布局、选中行与内容摘要、坐标回答和生成 token。summary.json 记录提示、上限及原生复核。
- [NL01-score7](../runs/20261227T081747Z-gpu39-428a06eb6f92404488383aeccd3b4676.json) CPU 7.40 秒。以原始输出 token 去末尾停止码、保留其他特殊码重新解码。answers.csv 按件保留原文、形状及三种解析。images.csv 存归一化点和真框距离，point.csv 对照总体、选择题交集和同源错配，flips.csv 记录布局切换时位置选择题翻转与点命中变化，summary.json 汇总。first 是事后描述，独立于 strict 和 loose。

## NL01b · 明确双角框

- [NL01b-pilot7](../runs/20261227T081943Z-gpu39-9c02a28964ef40b78807902983d06200.json) 双卡 117.89 秒。[固定指令](../../pointqa/box_read.py)经原生成入口，输出 boxes.jsonl，80 token 上限。直接父含原两种选择题、单点生成与评分。
- [NL01b-score7](../runs/20261227T082142Z-gpu39-1d08c5f1dbdc400882aac0530a684e4a.json) CPU 7.22 秒。[框契约](../../pointqa/boxrules.py)与[核对脚本](../../pointqa/boxscore.py)。images.csv 逐图原文、合法性、框、中心、IoU、选择题答案，box.csv 主结果，permutations.csv 同来源错配，flips.csv 同件选择题与三种框判据的翻转。每轮都核可用父回执、输出 token、索引和视觉哈希。

## NL01c · 余组 80 张

- [NL01c-rest7-01](../runs/20261227T082322Z-gpu39-598fd64fdd3749969300270463faa323.json) 双卡 241.84 秒，MVTec-AD 与 MVTec-LOCO 各 20 张。直接父含 [MF01-7-all 余组](../runs/20261227T062519Z-gpu39-cb3123bb187542d18615184469a67dda.json)、NH02-all7 与 NL01b。
- [NL01c-rest7-23](../runs/20261227T082323Z-gpu39-1d3dff2f218543fab601f2160768d860.json) 双卡 246.44 秒，VisA 与 GoodsAD 各 20 张。两批共用 NL01b 的固定框提示，输出 boxes.jsonl、summary.json。四臂各完成 80 次生成，未改变布局、坐标和回答格式。
- [NL01c-score7](../runs/20261227T082731Z-gpu39-49c190c7074848cfaeb9856be6ee0ae1.json) CPU 8.99 秒。[余组评分](../../pointqa/restscore.py)按父回执核指定资料，回归先导四臂及两个控制的主指标。box.csv 为分组表，effects.csv 为配对差和分层重抽，flips.csv 为选择题与中心、交集或高 IoU 翻转。permutations.csv 只含余组同源错位，images.csv 含原文和几何信息。shifts.csv 标出相对完整、均值或旋转切到自动时的全部中心翻转、坐标和仓外原图路径。原图复核基于同一已登记清单，不拷贝图像。索引 0 至 79 为余组，80 至 95 为先导。

## NL02 · 已有框的坐标核验

- [NL02-score7](../runs/20261227T083148Z-gpu39-abeca7ba72ad471bab2eca08bce692a9.json) CPU 7.93 秒。直接父为 NL01c-score7 和 NH02-all7。[计算脚本](../../pointqa/drift.py)按已登记的预测坐标逐行回归 IoU、中心、距离，再分组。coordinates.csv 是每臂绝对位置、真框并集重心及锚点预测，changes.csv 是逐件差。paired.csv 报不同组内配对差和回归，conditional.csv 为回看命中翻转，exchange.csv 查局部锚点解释。translation.csv 覆盖六种预测、八方向三种尺度及原位。clipped 列只标记有部分出界，计算没有裁剪。测试在 [test_pointqa.py](../../tests/test_pointqa.py)。

## NL03 · 锚点与同内容副本

- [NL03-rest7-01](../runs/20261227T083410Z-gpu39-8a9289802f3b4cbea5d15dd8fd53fc92.json) 双卡 404.07 秒，MVTec-AD 和 MVTec-LOCO 各 20 张。
- [NL03-rest7-23](../runs/20261227T083411Z-gpu39-e329dfffe8004bbf8ef2bbc2a5ceaf0a.json) 双卡 406.97 秒，VisA 和 GoodsAD 各 20 张。两批以 [anchor.py](../../pointqa/anchor.py) 各生成 286 次，分别为七种新增读法 280 次及两张图各三种旧读法。boxes.jsonl 含布局、视觉摘要及完整生成，summary.json 含原装填和再次组装的首词核对，各批 20/20 个首词相同，五个字母 logit 最大误差 .0078125。字母仅作数值回归。
- [NL03-score7](../runs/20261227T084102Z-gpu39-0e83dcb28d12454b910c390f273fc7b0.json) CPU 8.35 秒。[anchor_score.py](../../pointqa/anchor_score.py) 从登记读两批和 NL01c 逐件输出，运行 [解析及坐标测试](../../tests/test_pointqa.py)。replication.csv 核三端对齐，images.csv 为原文及几何，box.csv 为分组指标，agreement.csv 为逐臂一致性，effects.csv 是配对效应，factors.csv 为四角交互与相同合法交集分解。命中在 effects.csv 计件，在 factors.csv 计率。

## NL04 · 生成各步对视觉键加权

- [NL04-rest7-01](../runs/20261227T084347Z-gpu39-6280faabd2354bfa8e43efdcf0aa917a.json) 双卡 360.66 秒，MVTec-AD 与 MVTec-LOCO 各 20 张。
- [NL04-rest7-23](../runs/20261227T084347Z-gpu39-a1088e8d518b45d98851207442bcc812.json) 双卡 380.17 秒，VisA 与 GoodsAD 各 20 张。[生成](../../pointqa/weight.py)沿用 [MQ02](../../attentionqa/decode.py) 和 [MQ01](../../attentionqa/mass.py) 的显式因果掩码。两批各 244 次生成，boxes.jsonl 保存每臂坐标序列、内容摘要、前向长度、步数和逐件原始回答。每来源首图重跑原生掩码的均值和连续副本，8 次首词都与单独核验一致，五个字母的 logit 最大差 .0078125。
- [NL04-score7](../runs/20261227T085008Z-gpu39-7cf84fabd80d4eea964a0ee96b6c962f.json) CPU 7.76 秒。[评分](../../pointqa/weight_score.py)逐件核 480 份输入与 8 次默认掩码回归，执行[框、锚点、掩码和两层注意力测试](../../tests/test_pointqa.py)。images.csv 逐件原文和几何，lengths.csv 每次输入、解码和终止长度，box.csv 汇总，agreement.csv 记录两两一致性，effects.csv 含配对效应、交互与到目标中心距离的变化。old.mean、old.repeat 为上一轮，mean、repeat 为四维零偏置对照。直接父为以上两批与 NL03-score7，其他输入按父登记和 SHA 回执复核。
