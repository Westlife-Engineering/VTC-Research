# DINO15 · 子库等容量对照

[研究记录](../results/boundbank/TREE.md) · [文献依据](../../../literature/exact-search.md) · [运行登记](../results/boundbank/runs.md)

`bank.Shared` 继承 [DINO5a Bank](../smalltower/search.py)，复用 `refine`，不改变 64、256、全回退或 0.0002 的停止裕量。四个原 patch 收成一格，先取每格最大距离再取不同两格均值。初查 `bound` 给每个原 patch 一个上界。四种实现的查库均使用 FP32。

- `all` 全图直接查八件全库。
- `t4` 的 4×4 合并块只覆盖八件对应位置，各 64 个原 patch。
- `scatter` 把每件原 patch 栅格均分为 8×8 个区域，每区用 NumPy default_rng(4140) 固定取一点，共 512 点。
- `farthest` 由相同种子抽首个全库索引，按归一化向量的最小余弦距离最大者逐个加入。始终选实际库向量。并列时 PyTorch argmax 取首个未选索引。全库的扁平次序为合并格、参考、子格。

`bench.py` 由实验根的 `./run` 启动，依次传入 DINO1、汇总图分、缩图、DINO5、对应尺寸 DINO5a 的父 Run 以及一个边长。另测各初查结果直接参与分类，用本臂独立 16 件 trainfit 阈值。计时只含驻留查询特征到同步主机图分。每品先测 16 件拟合正常图，随后 506 件开发图每件轮转七臂后立刻反序重复。输出 `timing.jsonl` 和每品索引、建库、图分记录。没有跨请求复用查询图激活。

`audit.py` 通过 CPU Run 核设备独占、输入顺序、分值、峰值、报警及每次回退，从原始全查距离重算各规格。两次测量按同一工件配对，按品类、标签、微小标记分层，有放回重抽 4096 次，给出均值差 2.5% 和 97.5% 分位。该区间不覆盖跨卡漂移、抽样种子变化或新产品差异。

实验根执行 `python -m unittest boundbank.test_cpu` 检查索引、最远点和等价精查。已有本机证据时，`python -B -m boundbank.export` 校验每个 Run 的归档清单和源码指纹，生成紧凑表。完整命令见本目录上方运行登记链接中的各 JSON。
