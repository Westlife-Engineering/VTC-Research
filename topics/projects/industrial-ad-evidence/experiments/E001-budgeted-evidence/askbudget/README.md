# NN · 从既有真实答卷学习压缩分派

[补问](../results/askbudget/REPORT.md) · [换布局](../results/askbudget/LAYOUT.md) · [预定设计](../results/askbudget/TREE.md) · [运行索引](../results/askbudget/runs.md)

## NN01 每图一问

在 gpu39 的 E001 实验目录按各回执的 command 恢复。既有 MMAD 清单与题目均按固定版本登记。全部运行用 `./run --cpu --kind score-only`，单次上限 1800 秒，无模型加载、参数微调和新推理。先验用 [MK02 的 7B 登记](../results/runs/20261227T065006Z-gpu39-72dd3d892462402da0ca14c7db8cdfcc.json)。迁移另用 [MK01 两模型重核](../results/runs/20261227T064520Z-gpu39-cdf1b697514d4aecaab9ce7caa1f651c.json)。原始逐图作答和复现所需位置在父本指向的仓外文件。运行时不把数据导入仓库。

1. [opportunity.py](opportunity.py) 经 MK02、MF01 取 7B 392² 的 49 格均值、完整 196、棋盘式 98 行均值。核对图组、选择顺序、文字与视觉摘要、712 题三档命中、文字及生成词元总数。只取 96 张异常图各四问。逐图同一问题可补或不补的净命中为完整减首答，取该图四个值的最大者作为必须补一问的上界，负值也要补。若全体上界不超过 98 直接臂即停止。
2. [learning.py](learning.py) 把四个合法选项的首位置 logits 排序，计算前两名差的 log1p 和四项条件熵除 log 4，另取非视觉预填词元数的自然对数。三量同图去均值，附四个题型列、题型与前两量分别相乘的八列。15 列再次按图居中。按来源留一，只以训练来源估各列均方根，标准化后固定最小化逐题平均平方误差加 0.2 倍权重平方和。无截距，不调参。目标有三种，均先在图内减四问平均。
   - gain 为完整命中减首答命中，含净损失。
   - error 为首答未命中。
   - flip 为两次贪心生成的解析结果不同。两次均错也能换答。
3. [replay.py](replay.py) 取 MF01 原问卷，核 3B 与 7B 的原图摘要、题号哈希、来源及非视觉长度，回归旧计分中的命中与换答。主训练从 3B 取其余来源，迁移到 7B 留出来源。每张图 7B 只用自身四问首答信息选择一问，按预登记题号哈希解平局，直接取已记录的独立全量生成作为最终答复。另做同模型训练和题型均值、最低差、最高熵、最长题、各题固定、随机与上界。删 VisA 从拟合和评分同时移除。逐图选择与训练权重仅存仓外 state.json。
4. [refit.py](refit.py) 先核重算原所有动作和权重，再按来源将整图四问捆绑有放回抽取 4096 次。3B、7B 同一图共用抽取次数，每次重估训练特征标准化和净收益模型，留出源仍未进入对应训练。switch 计固定面板上的选择与原选择不同的比例，命中变化则在各次重抽的图上评分。抽样单位是图，来源数固定。
5. [check.py](check.py) 执行 [测试](../tests/test_askbudget.py)，核选项重排、同图平移、标签方向、更改留出侧数据、全损失时强制选择、同源置换期望。[export.py](export.py) 重查所有登记和源码快照，核对模型、清单和产物 SHA-256，仅导出白名单汇总表。

[ledger.csv](../results/askbudget/ledger.csv) 的 calls 是额外完整作答次数。gain 和 loss 始终相对一次 49，含固定臂在内。answer_changes 仅对被指定的重答计数。shuffle 是同源同动作数量下置换的净增期望，whole_shuffle 为期望全对图数。sh_low、sh_high、sampled、ge 是 4096 次置换的净增分位、均值和不低于实得净增的比例。ge 描述条件动作置换，不作显著性检验。均匀独立指派不锁各题数量，单列 [uniform.csv](../results/askbudget/uniform.csv)。[paired.csv](../results/askbudget/paired.csv) 为不重训、固定决策时重新抽图的比较，unique 和 lost 按问题计，image_up 和 image_down 按一图四问总分比较。

## NN02 同一行数，是否换布局

[结果](../results/askbudget/LAYOUT.md) · [上游 NH](../results/reallocateqa/AUTOMATIC.md) · [上游 MU](../results/identical/REPORT.md)

1. [overlap.py](overlap.py) 按 MF 与 MU 的冻结恢复器和 NH 登记核查询和正常参考。两角色均用文件 SHA-256、PIL RGB 双三次缩放到 392² 后的字节 SHA-256 和面板键比对。GoodsAD 键为来源、类别与文件名首个下划线前缀，其他来源为相对路径。训练排除触及 MU 任一角色的图，包含由正常 MU 排除的情况。聚类把查询或参考共用键的图连通，MU 把同题一对再绑定。links.json 留在仓外。
2. [layout_data.py](layout_data.py) 复验保留列表及偏离布局，恢复 MF 上 NH02 的四问与 MU 上 NH01 的两序生成答卷。g 为官方正确字母首步 logit 减另三项的平均，MU 每图跨序平均。D 遵循 [MU 评分](../identical/grade.py)，对手项为配对图的真答。取两图两序的四个差的均值。固定三布局逐对重算，回归 NH 统计。训练与评估题干和选项相同仅作报告，不参与建模。
3. [layout.py](layout.py) 在本模型第 16 块偏离图上按 NH 生成 7×7 格峰和布局。最高格、还原四格总量、粗化十六格总量除 49 格峰之和，另用还原格次峰之和除还原格峰之和。四格中心坐标各轴从 −1 到 1 等距，记录横纵均值、距中心平方均值、两轴总体方差之和。再附四个题型列与题型乘前两量，训练逐列标准化，常量标准差置 1。最小化平均平方误差加 0.2 倍系数平方和，截距不惩罚。位置对照仅保留坐标四量再加题型和与第一二量交互。跨题型对每种题只训练其余三问，去掉题型及其交互，按题型调用对应模型。
4. [gates.py](gates.py) 仅用 MF 训练，3B 或 7B 分别用本模型特征和收益，测试只用 7B 视觉偏离统计与题型。每图两序选同一布局。positive 对预测严格正者改布局。half 在同来源同题型取前一半，平局按图哈希。主目标 gain 为 g 的布局增量，absolute 取其绝对值，hit 为生成答对增量，detail 为同布局内真细节相对重复均值的增量，normal 改用正常参考内容，仍沿用原题正确字母比较该布局与参考均值。peak 直接按最高格占比。先保存 selected.json 在仓外，再核目标答卷。perfect 两种上界仅事后用真实收益选择。
5. [gate_refit.py](gate_refit.py) 复核冻结预测、系数与所有真实动作，按来源有放回抽取 MF 关联组并整组带入所有四问，重估特征标准化与回归。4,096 次。固定 MU 的变动及同时按组重抽 MU 的变化分列。仅对已指定的 3B 迁移主门、留题型和事后关注的细节对照复核。
6. 执行方式与 NN01 相同，用 [运行索引](../results/askbudget/runs.md) 的命令。当前 [check.py](check.py) 覆盖两项共十一例。除面板重合审计需重读原图外，均只需清单及已登记答卷。导出用 python3 -B -m askbudget.export，在源文件与登记的模型、数据、环境、快照及产物核对通过后只复制白名单汇总。

[gate.csv](../results/askbudget/gate.csv) 按图计 own，按两序生成计 hit、valid 与 tokens，first 只计第一种选项顺序的实答。win、loss 与全用自身偏离相比，rescue、drop 与全用普通均值相比。four 要求同题两张图两种顺序全对。sh 为同源同题型保持原改图数均匀置换的解析期望，net 为观察值减期望。switch 为对侧图布局，无可比的改图数，own 记零。perfect 只在事后作为各自目标的上界。

[gatepaired.csv](../results/askbudget/gatepaired.csv) 的 own、sh 后缀给出相对整批偏离、相对配置期望的差，lo 与 hi 为 MU 参考关联组按来源重抽的中央 95%。rand_mean 为配置期望，rand_lo、rand_hi 与 rand_ge 是 4,096 次同额置换分布的分位与不低于实得的比例。[gaterefit.csv](../results/askbudget/gaterefit.csv) 中 point 是原相对整批偏离的净答数。其余列在重拟合后统计，switch 记改派比例，n 记选择偏离的图数，own、peak、shuffle 分别相对整批偏离、峰占比半额、同额置换期望，gap 是相对整批偏离的 g 差。joint 同时重抽训练和 MU 评估组，单位为相对整批偏离的净答数。无后缀取均值，lo、hi 取中央 95% 的两端。
