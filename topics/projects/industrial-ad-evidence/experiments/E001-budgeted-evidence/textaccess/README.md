# MT01 · 选项中同样多的 KV 行，哪些会改变回答

[报告](../results/textaccess/REPORT.md) · [分树](../results/textaccess/TREE.md) · [运行索引](../results/textaccess/runs.md) · [上游 MI03](../results/prefixreuse/REPORT.md) · [原始 MF 面板](../results/multitask/DATA.md)

仅用 MMAD 先导 24 图、119 题。保持 MI03 的 Qwen2.5-VL-3B、392²、原问题和选项、短序列分区 49 行、原 mRoPE 坐标及逐题最多 8 token 贪心生成。沿用项目调度 `./run`，使用 MMAD 清单，所有运行首两个父项为 [MF00b](../results/runs/20261227T061910Z-gpu39-df2e9eb64e3245568fc3ca8894726907.json) 和 [MF01](../results/runs/20261227T062201Z-gpu39-3623649b98db4c90b194de89428bb8bb.json)。每次调度的完整命令和源码摘要在各自登记。采集时另依赖 MT01-roles 与 MI03-panel，计分时使用相应采集 Run。

## 干预含义

[role.py](role.py) 先直接对 MF 原提示和每行选项独立分词，核整行解码、拼接顺序和边界与原提示完全一致。仅用 prompt 与 options，忽略正确答案、模型输出、图像和框。每题第一个与最后一个选项各取一行。所有位置相对于视觉末端。预算是替换的文本位置数，每位置替换全部 36 层原始键和值。

|标识|所取两行|
|---|---|
|label|各选项行的开头字母|
|dot|各选项行标号后的句点|
|begin|各选项正文中首个含字母或数字的 token|
|end|各选项正文中最后一个含字母或数字的 token|
|newline|各选项的末 token，包含换行|
|lead|固定引导最后两个 token|
|stem|题干段最后两个 token，包括末尾标点或空白|
|template|MI03 T 段末两个已读 token|
|uniform|整个选项列表的 1/4 和 3/4 分位，按 0 起始位置向下取整|

前五种还各自单独取第一个选项或最后一个选项中相应的一行，分别记作 first.*、last.*。正文是按字符串定义的候选子词，不保证单 token 恰好是一个词。两字符号、大小写和自然语言内容均可能影响结果。positions 与 distances 按最终未读提示词的位置减选中位置计距离，最近为 1。后者按子组给出最远、最近与均值。coverage 的 count 对 bare、adjacent、single 依次表示两个端点选项中有几个是独立换行、末正文贴近换行、首末正文落在同一词元。num 为一题的选项数。score 的 bare、combined 是末 token 是否只有换行的题组，single0/1/2 为上述正文首尾重合个数。

[collect.py](collect.py) 每个问题独立算到 MI03 T 切点，在模型读完选项和四个生成模板提示 token 之后，尚有最后一个提示 token 和生成回答待计算。pre 在语言模型入口将视觉序列裁成 49 行，full 保留 196 行。text 用 pre 的图前行和视觉行，加上 full 的全部图后文字行。addO 只取 full 的全部选项位置，其余来自 pre。四个对照全部与 MI03 核对键值、首词表摘要和生成结果，在所有问题完成后复验源缓存未改变。另做 19 种干预，将 pre 中选定的一行或两行直接换为 full 中同一文字、同一位置的 K/V。之后输入最后一个提示 token，按原坐标贪心生成。只在相同问题内换行，禁止跨问取状态。

换入的每行在计算时都能读全图及其之前的所有文字。未替换的其他文字行从一开始就只读 49 个视觉位置，替换之后不会重新传播给已算的后文。因而无法将替换位置数当作唯一预填成本、直接读图位置数或模型实际部署时可用的计算预算。干预同时依赖两份状态，未做生产计时。原始各题答案与指纹保留在登记指向的仓外目录。

## 计分约定

[audit.py](audit.py) 在采集落盘后使用 MF 评分。原始题序、语言路径和原答案固定。同一图的所有问题为一组，按来源分层重抽 4096 次，种子 2481。子组只抽实际出现的图。实际完成的图数 items、题数 n、正确题数 hit、全对图数 complete。won、lost、changed 相对 pre，different 为与 full 的选项差异题数，toward、away 分别记录从 pre 转向或离开 full 的题数。margin 是正确字母的分数减最高错误字母分数，shift 是相对 pre 的余量变化。abs_full、abs_pre 和 abs_opt 是相应余量相对 full、pre 和 addO 的逐题绝对差均值。budget 为平均移植的文字行数，full 记为 −1，pre 为 0。分数与解析答案分开统计。

differences 是 mode 减 ref。hit 和 different 用题数，其余为题平均值。up 和 down 仅计算正、负变化个数。abs_full 负值表示更接近完整图的余量，abs_pre 正值只表示改变更多。分位为 2.5% 和 97.5%。只作小样本探索，未按多重比较调整。聚合导出用 `python3 -B -m textaccess.export`，核对 [index.txt](../results/textaccess/index.txt) 内每份登记的冻结代码和产物摘要。
