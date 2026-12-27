# NI01 · LLaVA 内的等长局部细节干预

[子树](../results/crossdensity/TREE.md) · [结论](../results/crossdensity/REPORT.md) · [登记及命令](../results/crossdensity/runs.md) · [单模型内参照 ND](../results/reallocateqa/REPORT.md)

## 恢复和输入

沿用 [ME 锁](../otherfamily/README.md) 与 [MV01](../results/crossmass/REPORT.md) 的 LLaVA-1.5-7B 双卡分片、CLIP ViT-L/14-336 视觉塔、英文字母指令和 llava_v1 对话模板。调用前先切至原生环境，核 transformers 4.40.2、PyTorch 2.5.1+cu118、accelerate 0.30.1、pip 清单和权重锁。注册的通用启动环境另留，实际运行环境在 GPU Run 的 pip-freeze-effective.txt。只在 gpu39 的 E001 根目录按索引回执里的 command 执行，保持 MMAD 样本清单、模型版本与父本顺序。GPU 用 `--gpu-count 2 --kind evaluation`，CPU 用 `--cpu --kind score-only`，每次小于 1800 秒。

[MU 的 129 对](../results/identical/REPORT.md) 中取 92 对异常题。同来源、同类和同题，复用统一四项的两种顺序。两图的正确项互换，干扰项不动。模型每次只见单图，两个顺序沿批次维度隔离，不拼对话，不生成后续词。图片按既有 RGB 先缩至 392²，再经原生 CLIP 处理到 336²。视觉末端取倒数第二隐藏层的 patch，去 CLS 后投影，24×24 行。投影已携带全图信息。干预在完整视觉编码之后。

## 具体对照

1. [layout.py](layout.py) 单独在 CPU 上生成布局。将两图所有标注框各自求并集，精确算每个 12×12 网格单元交集面积，除以各自框并集再等权平均。选 12 个高覆盖格，零覆盖补位取邻近非零格者，再按行优先。四种 2×2 格组起始相位各自取 12 个不碰高覆盖格、面积最小的非重叠组，取总覆盖最小者，同分用固定的图对和格号哈希。另从余格中匹配 12 个控制格，先避免触框，再按交集质量、距画幅中心的平方半径差和中心镜像点平方距离的加权成本找最小匹配。半径匹配有残差。对图交换不得改变布局。
2. [content.py](content.py) 直接使用 [MV 原生均值](../crossmass/replay.py) 的 fp32 归约再回半精度。近框 hot 和远处 cold 各 12 格代表 48 行。每个精细格的四行在 detail 下取原向量，在 repeat 下都取同一格均值。12 个背景格组各以 16 个原向量求一次均值。余 84 格各用四行均值。每组内原始行不重叠，恰好覆盖全图。排序按代表区域最小原行号。近远两布局共享背景格组和对应内容。总 144 行与均匀均值相同，另留原 576 行。
3. [replay.py](replay.py) 原编号使用原格行号加前文长度，后文仍从 576 行之后开始。tight_ 组按删除后的输入连续编号，包括后文。序列顺序、视觉内容、后文文字不变。两图两序先读全词表下一词，在任一臂按合法四字母取分，保存首词、候选分、合法总概率、内容与位置摘要。另存 E 字母用于与 MV 的词表核验。首批与余组各任务首对所有臂再走单问前向，完整端核原生图片输入、嵌入和单步全词表。先导 [sanity.py](sanity.py) 先查这些数值与候选数量，不按表现调规则。
4. [compare.py](compare.py) 对每种选项顺序取 X 上本图正确项减另一图的目标项、Y 上同样本答减对答，再将两差平均。两序各一分，正号表示更支持原配。evidence 是两序均值，first_order 和 swap_order 分列。abs_d 先对每序取绝对值，bias 是单序两图的有向边际之差取一半绝对值再按序平均。sepboth 要求两序各自为正，robust 要求两图两序逐一胜配对项，positive 要求两序平均为正，ties 数单序图差相等。hits 计全词表首词为目标的次数，four 计四次都对的图对，valid 计首词落在合法字母的次数，strict 数严格压过另外三个合法字母的次数，mass 是合法字母总概率的均值。相同最高分可让 hits 和 strict 不同。
5. [audit.py](audit.py) CPU 重新读 RGB、布局、词表、模型修订、位置、内容摘要和单问核对值。按 ND 的图对和来源重抽。near_detail 与 far_detail 各为原行减同位均值重复，interaction 为前者减后者。repeat_site 是重复均值的近框减远处，detail_site 对应还原行的近框减远处。near_mean 和 copy_mean 分别为近框还原或复制减均匀均值。numbering. 前缀为压紧减原号。条件分组沿用 MU02 和 ND。所有方法都用同一真实标签和有序配对，先导是总数子集。
6. [check.py](check.py) 执行 [测试](../tests/test_crossdensity.py)，覆盖几何边界、完全覆盖、原始行和复制的索引、双图双序的符号以及首词并列。 [export.py](export.py) 对运行源码与证据重验摘要，仅复制组级 CSV，原始记录留在各 Run 的 artifact_uri。

[布局](../results/crossdensity/placement.csv) · [端点核对](../results/crossdensity/checks.csv) · [均值与计数](../results/crossdensity/means.csv) · [配对变化](../results/crossdensity/effects.csv)。仓外 layout.jsonl 为逐对布局，两份 density.jsonl 含每张图每臂的原始首词与候选记录，all_effects.csv 附所有对照的各指标。

## NI02 固定内容的编号干预

[任务](../results/crossdensity/TREE.md) · [结果](../results/crossdensity/NUMBERING.md) · [编号定义](positions.py) · [双卡复现](shift.py) · [计分与先导判据](assess.py)

只用 NI01 的分类、定位各 40 对。每组先取 MU rank 为 4 的倍数的 10 对，优先判断是否值得复核余 30 对。144 行均值、实际顺序、掩码、提示和文字嵌入在各次前向中相同。下表以原始第一个视觉位置为 0，忽略无效右填充。右填充不被读取。所有有效位置严格递增，原编号有空档。

|标识|图前文字位移|视觉位置|题文开始|
|---|---:|---|---:|
|mean|0|原 24×24 锚位，每两个行列取左上，首末 0 和 550|576|
|linear|0|把 0 至 550 分成 143 段，四舍五入至整数|576|
|left|0|0 至 143|576|
|middle|0|216 至 359|576|
|right|0|432 至 575|576|
|tight_mean|0|0 至 143|144|
|shift_all|432|432 至 575|576|

- joint 为 tight_mean 减 mean。先单改视觉段到左端得到 visual，再把后文前移得到 after，二者之和逐对等于 joint。这个顺序的效果不能当作两个因素独立作用。
- before 为 right 减 shift_all，仅移动前文。translate 为 shift_all 减 tight_mean，整串平移 432。固定前后文时的 right_left 等于 before、translate 和 after 的和。线性铺开相对锚位的 row_gap 同时改变每行内间距和跨行空档。centered 是 middle 减 mean，同时改变跨度、中心与前后空档。
- 每个 NI02 端点都必须逐图恢复 NI01 两个基线记录，所有位置经 GPU 与 CPU 分别构造并核摘要。位移组不读标签改位置。七项合成测试含两项编号对照。方向、首词、候选等口径同 NI01。题类差为类别减定位。两个题型分别按来源重抽，保留两图两序，4,096 次。先导命中预设判据后原臂与余组汇总，明确先导选择造成的不确定性。

仓外 shift.jsonl 按每个原图记录首词、候选分和位置摘要，先导判据与各组分解在计分 Run。全组表沿用同一口径和同一先导，导出组级结果。
