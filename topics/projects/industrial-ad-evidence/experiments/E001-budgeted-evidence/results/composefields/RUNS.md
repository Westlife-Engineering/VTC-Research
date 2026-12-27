# PV · 运行索引

[局部决策](TREE.md) · [结果](REPORT.md) · [PV00 组装](../../composefields/panel.py) · [合成与加载](../../composefields/read.py) · [评分](../../composefields/score.py) · [测试](../../tests/test_composefields.py)

2026-12-27 · gpu39 · E001 的 [run](../../run) 登记命令和截止时间。数据清单 `/home/zengzx/vtc-assets/datasets/industrial/MMAD/.verification/manifest.jsonl`，SHA-256 `7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b`，split `mmad`。只使用 [OF00](../amend/REPORT.md) 的冻结开发组。模型 `gordonhu/MQT-LLaVA-7b@089bfb3094e9c8c27c8cc557fc3e1a54bd3394ee`，查询实现 `92c35d063912fd5e21d64713b710dfb6bdbdf95a`。[OE](../mqtqa/REPORT.md) 有加载核查及外挂 CLIP 与检查点内视觉塔差异。[OK01](../queryfields/RUNS.md) 的四个公共父按原序接 OK01-read7、OK01-score7，依次追加下表各行。每行的登记含完整命令、源快照和仓外原件目录 `artifact_uri`，目录中 `artifacts.json` 提供每项摘要。

| 标签与登记 | 状态 | 墙钟秒 | 输入检查和产物 |
|---|---|---:|---|
| [PV00-panel](../runs/20261227T125714Z-gpu39-a497b6aed11547c39e9cb8774e1e9a2a.json) | 通过 | 0.89 | 原题、原生回归、面板及答卷核对。design.csv 按品、重复、目标编码冻结供体身份 |
| [PV01-read7](../runs/20261227T125740Z-gpu39-335a8b9430ef430298467dba4babb1fe.json) | 通过 | 328.30 | gpu39 双 RTX 2080 Ti，物理卡 5 与 8，合计 0.18239 GPU·h。2160 次合成前缀问答，另复读首图 12 问。保留 read.jsonl、装载核查与逐问分数 |
| [PV01-score7](../runs/20261227T130309Z-gpu39-9563fd3c46df4676b1915e89be798679.json) | 通过 | 3.11 | CPU 七项单测。核对目标、供体、两宽度的序列、共用的均值预测和原题，输出以下各表 |

## 表的读法

[组装规则](../../composefields/design.py)按 2×类型序号 + 半幅序号得到四格编码。target 为真图，type、side、opposite 为 A、B、C 各自的原图，mean 为两邻居均值，add 为同序相加减，flip 为减项组内逆序后相加减并匹配每行范数。实际生成沿用 [OK01](../../queryfields/read.py) 全词表贪心与 [OF](../../amend/design.py) 严格语义判分。候选诊断 invert、neg、linear 只比较语义对齐后的首步分数，最高分并列按无效。题型 kind、where、joint、fields 分别为类型、位置、直接选四选一、分开读两问后按同一序合并。group 为 all、x 左右、y 上下、各产品。

- `totals.csv` 是可导出总表。80 行覆盖两种宽度、十种输入或候选诊断、四个任务。rank1、rank2、rank3 依次为只换半幅、只换类型和两者一起换时的方向率。`*_vs_mean` 仅在同序合成相对均值时填写。
- `answers.csv` 给出命中、两序全中 both、同答且合规 same 和合法数。unique_hit 只看候选分数第一名。逐目标逐序的语义记录在 `responses.csv`，原始词元和分数在 GPU 的 `read.jsonl` 和 OK01-read7 同名原件。
- `moves.csv` 给出 arm 相对 base 的得失，两序全中另列。base 带 _256 表示同臂跨宽度。 `donors.csv` 的 neither 为 A、B 均未答出预期的次数，new 为其中本臂答出预期，beyond_mean 再排除均值命中，beyond_invert 继续排除 invert 命中。copies_type、copies_side 为与 A、B 实答相同，含二者都相同的 copies_both。
- [诊断定义](../../composefields/measure.py)中 `signal.csv` 只对同组配对，bit 取 1、2、3 表示换半幅、换类型、两项同时换。 `margins.csv` 记录目标相对同侧异类、同类异侧的分差在两臂间分别如何移动。up、down 要求两项同时严格上升、下降。 `norms.csv` 记录投影行范数均值和配平最大相对误差。
- `contrasts.csv` 对 hit、both 和首步方向率分别报告差值。六品内分别有放回抽三组，保留同组四个目标、两序及全部对照。4096 次重抽，种子 12027。lo、hi 为 2.5%、97.5% 分位数。按品、按组另列正负差数。
