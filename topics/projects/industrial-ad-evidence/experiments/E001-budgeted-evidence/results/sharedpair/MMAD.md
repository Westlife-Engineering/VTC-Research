# 从 MD 扩到 MMAD 的可证伪问题

静态方案，2026-12-27。只读项目内历史实现和文档。未读 MMAD 实际图像、题单行、答案与预测，未运行历史脚本，未读 E001 任何独立或预留工件。下述选择不构成启用数据的授权。实验未执行。

## 先查记录，再做任何模型比较

历史实现的两个目录为 [E001 MMAD 清单定义](../../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/mmad/README.md)和 [E009 七任务扩展](../../../../../fourier-backbone-landscape/experiments/E009-industrial-ad/mmad/SEVEN.md)。路径只作源码定位，不在本地直接调用。机器、框架、修订及输入分组的实际兼容性均待独立核验。

- [data.py](../../../../../fourier-backbone-landscape/experiments/E009-industrial-ad/mmad/data.py) 的前三任务是 Anomaly Detection、Defect Classification、Defect Localization。[extend.py](../../../../../fourier-backbone-landscape/experiments/E009-industrial-ad/mmad/extend.py) 的 partition 从原清单仅拆出另四任务 Defect Description、Defect Analysis、Object Classification 和 Object Analysis。故应明确使用原始、增量还是合并题集。不可假定每图都有七题，也不可按图号把不同题错配。
- [seven.py](../../../../../fourier-backbone-landscape/experiments/E009-industrial-ad/mmad/seven.py) 的 join_arm 以原题序验题 ID、图 ID、模型臂、格式和行数，同图所有题还应共用 pixels、selected、visual_hashes。固定每题原提示、选项次序、解码上限和解析，缺答与无效都计错。不可用属性任务题量差替代同图配对。保留每图第一随机正常参考及其指纹。题目列表、路径、状态、答案和任务字段均不能成为未声明的提示或路由输入。
- [engine.py](../../../../../fourier-backbone-landscape/experiments/E009-industrial-ad/mmad/engine.py) 的 modes 与 layout 表明，O 保留完整的 576 个参考行，D 与 S 都从查询 24² 合并格保留 256 行及其三轴原坐标。D 用图像内行距离选择，S 用 [VisionSelector](../../../../../fourier-backbone-landscape/experiments/E009-industrial-ad/mmad/selector.py)。F 重建 16² 坐标会改变文字位置。C 同时压参考，Z 无参考。这几项分开，避免将参考、布局和行数混为一种效应。

## 最小对照

**同一张图的分类与定位，是否频繁需要相反的行集？** 只在未来获准的数据范围内，对每图同时具备两题的固定交集，记录同一正常参考下 O-D 与 O-S 的两项正确性。多题时对同图题对先均值，再按图计权。禁止按是否正答、差值、分数或标注大小挑主分母。若走真图请求，各问题独立读取，不提供其他问题的答案。不同任务可在评分后分组，不能直接把隐藏任务字段当作在线目标。描述或分析题可能在题干中泄漏其他题的答案，禁止把它们连成一轮作答。

令 C 和 L 为分类与定位严格正确指示，J 中第一个下标选分类布局，第二个选定位布局。逐题对恒有

$$
J_{DD}+J_{SS}-J_{DS}-J_{SD}=(C_D-C_S)(L_D-L_S).
$$

+1 是两题同向独赢，−1 是反向独赢。零包括两端同对、同错和只有一项可切换。分别给四种组合双对率、只对一题、双错，以及反向的两个方向各自多少件。只有反向独赢才会让逐题真值最优提高双对上限；同向独赢也可能让僵硬的按题分配变坏。单列两个固定异布局方向相对每个共用布局的得失，严禁事后挑最好的方向宣称可执行。若同图分派方向在产品上相反，优先检验留来源固定方向与同品同配额随机分配。按图像为簇、来源与产品分层重抽。官方任务均值继续按原分母另算。

两个问题都读 256 行并不意味着同存储。逐题改选需要的查询行并集为 512−交集数，相对完全共用多 256−交集数。即使只编码一次，还要计选点、位置整理、额外常驻和重做语言前缀的费用。优先考虑在相同 256 位置池中，各问题选择 192 个，和固定 192、共用 256、同数错派及删 64 个无关背景比较。除非先看到足够的反向独赢及可复现的方向优势，否则无需启用新模型推理。

上述是 workspace-inference。该任务不同于两张同底图的人工等量形状与颜色。正常参考与查询即使同品也可能没有逐像素对应，且缺陷位置和类别有时需要同一证据。真实数据上更有价值的反例正是两问能共用同一批位置。
