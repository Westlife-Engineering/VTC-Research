# NG01 · 无选项的同题两图交叉续写

[结果](../results/lexicalqa/REPORT.md) · [方案记录](../results/lexicalqa/TREE.md) · [运行索引](../results/lexicalqa/runs.md) · [配对规则](../identical/freeze.py)

## 输入和执行

只恢复修订版 MMAD 的 MU01 冻结 129 对，每对由不同图组的两张图组成。两题同来源、目录类别、题干和候选文字集合，真答不同。没有在 NG 内重选或按模型反应过滤图。模型为本地 Qwen2.5-VL-3B-Instruct。逐图独立看图，分辨率 392²，按 [MU01](../identical/read.py) 取 196 行或 2×2 块 fp32 均值回 half 的 49 行，保留左上行 mRoPE 坐标。完整视觉塔在两臂共用，沿用 [非有限标量修复](../multitask/precision.py)，核图像、视觉摘要、修复记录、行号和内容。裸题和 MU 的前置文字长度不同，视觉格号相同，绝对序列坐标不要求跨提示相同。

按 [Run 索引](../results/lexicalqa/runs.md) 打开逐个回执。复跑用 gpu39 实验根目录的 `./run`，按回执原父本顺序和修订版 MMAD 清单登记，保持 split 为 `mmad`，计分、静态盘点与合成测试用 `--kind score-only --cpu`。单次上限 1,800 秒。仓外原始数据按登记路径读取。数据和模型见 [MF](../results/multitask/DATA.md)。

1. [freeze.py](freeze.py) 删除原始题头和选项，保持单行裸题，不新增指令。用同一 tokenizer 检查原真答、拼接聊天模板和结束符的边界，保留原大小写、空白和句末符号。每任务前两对和物体分析末对构成 13 对先导。静态盘点修复过一次先导下标。
2. [read.py](read.py) 依次传 `pilot` 和 `rest`。取 MU01 面板、NG01-text2、MU01 的 3B 两份原始记录和计分、MU02 冻结几何为父本，余 116 对另带先导。每对每臂用四个独立批行排列两图乘两条真答。将题干原位置之后的答案位置逐词元三轴加一，真实目标在前一位置计分，不生成。短行仅在右侧补齐，最后有效隐态预测聊天结束符，所有填充严格在该隐态之后。共享前文至首分叉的整词表 logits 必须逐位相同。先导每任务首对和余组第一对另做批行逆序、右填充值联改，校验有效 logits 摘要和逐词元读数。
3. [check.py](check.py) 执行 [五项合成测试](../tests/test_lexicalqa.py)。[audit.py](audit.py) 在前六个父本之后追加先导、余组与测试，调用 [parts.py](parts.py) 和 [MU01 原评分](../identical/grade.py)。原四选四答及两序结果须逐任务回归。种子 2481，按来源和任务分层整对重抽 4096 次。区间取百分位 2.5 与 97.5。
4. [export.py](export.py) 仅读取已登记的 Run，验证源码副本、产物摘要、版本与清单，再导出固定的 CSV 和索引。仓库不导出答案原文、原图 ID 或逐位置原始分。逐对数值以 MU 任务和零起始任务内 rank 对接。逐位置目标、真实前缀条件下的下词首选、严格更高者数加一、分数和摘要保存在两个推理 Run 的 records.jsonl。

## 字段

- [inventory.csv](../results/lexicalqa/inventory.csv) 和 [静态盘点](../results/runs/20261227T075500Z-gpu39-b983e11a9f5c4fbca63ea93c1e562681.json) 的仓外 lengths.csv 汇总任务与逐对长度。raw 指 MU 原选项顺序本来相同。period 计末尾为句号、问号或叹号的答案数。multiword 要求两答按空白切分都多于一词，single 要求两答都单词元。common 为相同的开头词元数。
- [statistics.csv](../results/lexicalqa/statistics.csv) 按 group、arm、part 分列，d 是图对方向分均值。zero 为完全相等，above02 和 below02 分别严格大于 0.02、小于 −0.02。both、reversed 为两图都更偏本答、两图都更偏对方真答的对数。correct 和 equal 按 2n 张图计偏本答、相等数。bias 为两图同向偏好某一文本的幅度，取两有向边际之差的绝对值除二再平均。各子组可重合。
- [审计运行](../results/runs/20261227T075932Z-gpu39-14349b9cb97c4ded8a1d497d90074e1c.json) 的仓外 items.csv 为逐对量。x、y 方向固定为本图真答减对图真答，d 为其均值。mu_ 前缀沿 MU01 原定义。[alignment.csv](../results/lexicalqa/alignment.csv) 给出逐对交集。mu_positive 是两序平均字母方向为正，mu_stable 是两序各自为正，mu_robust 是两图两序逐次本答字母胜对图字母，mu_four 是四次生成全对，mu_hits 的分母为 4n。pos_mu_hits 计本项正向对中的实答题次。
- [transitions.csv](../results/lexicalqa/transitions.csv) 从首分叉到原文总分，以严格为正计 gained 和 lost。flip_ 计相对原文换方向指示的对数。start 和 fork 分别计本图真答开始词元和首分叉词元是对应位置全词表首选的图数。exact 要求真答每个位置都是首选，complete 还要求结束符。lowrank 计分叉目标有至少 100 个严格更高词元的图数。均按 2n 图计。
- [paired.csv](../results/lexicalqa/paired.csv) 每对做均值 49 减原 196。delta 是方向分均值变化，net 是正向数变化。letter 用 MU01 两种选项顺序的平均字母分差。两种提示的分数尺度各自解释。
