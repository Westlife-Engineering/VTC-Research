# DINO13 · 空间复查与上下文

[分析与证据](../results/spatialzoom/REPORT.md) · [运行参数与依赖](../results/spatialzoom/RUNS.md) · [分支判断](../results/spatialzoom/TREE.md)

从实验目录执行。正式数值均通过 `./run`，依赖顺序及锁定模型以各次运行记录的 `command` 为准。回放需要仓外已核开发数据、原来各父运行产物及锁定的小塔。CPU 合成检查可执行 `CUDA_VISIBLE_DEVICES='' python -m unittest spatialzoom.test_cpu`。无需读工件文件。

- [regions.py](regions.py) 只从 280 的原始 patch 分和固定网格选址。换件对照用同品同角色的确定性循环，不分缺陷标签。候选区域为 28×28 个四点格，查库与定位坐标为 56×56 原始栅格。相等按栅格顺序。
- [diagnose.py](diagnose.py) 的三个父依赖分别是 DINO3a-score、DINO9-read、DINO9-pair。只屏蔽候选位置，保留完整编码器上下文。每品的 `.npz` 存选址次序、两点坐标、原始分、固定及重拟报警。所有逐件工件顺序见同名 `.json` 的 `ids`，依次为 16 拟合、开发、G02 另件异常配对。
- [short.py](short.py) 分片 0 与 1 在第一层前收窄序列。带 `--context` 还测上下文代表和同长读出。参考选址在低分辨率用其余七件作全局查库。每品 `key.ix` 是绝对坐标，`key.ref` 为 8 件参考的入选坐标，`key.scores` 为工件 × 3 个库 × 位置的 FP32 距离。第二轴依次为完整库、同位完整特征子集、同位短序列。所有库独立全局检索。
- [score.py](score.py) 核分片逐件哈希，保存 `readout.key.bank` 开头的 score、coords、call、alert、fixed、fixedcall、z。分数与两个坐标均为强制末段读出的结果。末次命中须按 call 还原。数表中 open 为固定原复查件，forced 为全调末段，fixed 为冻结完整读出标准化和切点，own 为每策略重拟。面积覆盖不代表真实定位。漂移表按相同候选逐级比较，query 为压缩查询，support 为缩小特征库，reference 为重算参考上下文。
- [service.py](service.py) 继承 DINO5 的图捕获。先以首段完整检索的 400 个距离按 100 格 × 4 排列，调用 `program.low.copy_(d)`，再 `features, ids = upload(program, rgb)`。从 `libraries(tower, refs, (key,))[0][key]` 中选取常驻参考库，`program.read(features, ids, bank, "far32")` 返回分和两处原始坐标。[check.py](check.py) 对 5 个方案全件复核。
- [bench.py](bench.py) 只计当前 RGB 至主机报警与位置返回。固定门槛、同量置换、全件调用共享单件模型路径。候选位置在 GPU 图内由当前低图分推得。先导用 `--probe`。全件计时的 `latency.jsonl` 逐件记录臂、执行顺序、位置、调用、计时和检索工作量。
- [audit.py](audit.py) 检查卡独占、真实调用、逐件报警及两次位置，重算各切点下最后一次实际命中。同产品、正常或异常、微小分层，4096 次抽取工件，正逆两次耗时成对保留。表中 patches 计编码器里去 class 的序列长度，pixels 计完整卷积前的缩放像素，dots 计各层所有实际内积对数。
- [cross.py](cross.py) 固定 1372 个 patch 加 class，主查库的前 784 个位置永远来自当前工件。交换只改剩余 588 个的上下文。order 为已带绝对位置的行置换，displace 置换相同内容但保留原位置槽，cross 与 cross2 从同品同角色循环中取前一、前两件的相同坐标，repeat 复用主区 588 个已带位置行。所有换件都只用于诊断。每个真实位置方案额外保存 588 个代表的完整库距离，以供复查支持集交换。
- [attribute.py](attribute.py) 读取 DINO13c 的两个分片，核哈希及同输入复现。每品 `.npz` 的键前缀为选址与查库策略，后缀同 score。预算列单位改为原 patch 数，main 固定 784 个高分主区或对照区域的查询。priority 与 central 在同一序列上分别按低图面积得分、中央距离取 784 点，one 为每格一个，extra 查所有 1372 点。等量对照使用离线分值的子集，未声称每种变体具有相同实测速度。
- [priority.py](priority.py) 复现中央 392 区域内优先分配主格，再按 20→56 投影选 784 个原始查询。位置排序、压缩与查询选择都在当前 GPU 图内完成，实际只做一次 784×25088 全局查库。结果用 DINO13c-score 的未限候选完整读出表按位置复核。
