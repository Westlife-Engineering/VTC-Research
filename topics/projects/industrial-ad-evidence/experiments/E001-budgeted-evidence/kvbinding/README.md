# NW · 视觉缓存内局部键值配对

使用与 [NR](../kvreduce/core.py) 相同的 Qwen2.5-VL-7B 开发输入。所有推理及计分仅经 E001 的 `./run` 调度。实际命令及父本以 [登记](../results/kvbinding/RUNS.md) 为准。

- [core.py](core.py) 只操作已经预填完成、尚未读入问题的视觉缓存。以共同三轴旋转后的 K 和原 V 做组内干预，组外与图前文字保持原样。
- [read.py](read.py) 对 NO 做视觉哈希、提示和原缓存逐图复核。供 [multi.py](multi.py) 的 MF 先导调用同一个干预与解码函数。原样和各干预从相同缓存开始，输出原件在相应运行的 `answers.jsonl`。
- [score.py](score.py) 和 [multi_score.py](multi_score.py) 复用原题评分器，核每个等价对照的首词候选最大差、首词与逐词元一致数。绝对分偏差和去掉共同常数后的偏差分列。
- [测试](../tests/test_kvbinding.py) 不加载检查点。检查两种布局、四格赋值、配套交换和相同键的数学等价，及单次固定查询的四种置换平均值。

[子树](../results/kvbinding/TREE.md) · [报告](../results/kvbinding/REPORT.md)

NW02 用 [pairs.py](pairs.py) 构造实际压成 98 行的缓存。[halve.py](halve.py) 复用上面的数据载入和分题框架，[decode.py](decode.py) 从 NR 原解码器适配 98 行与 log 2 读图权重。压缩后文字仍使用 196 行输入下的原位置。[测试](../tests/test_kvbinding_pairs.py) 独立检查配对代价、稠密回填顺序和注意力权重。[评分](pair_score.py) 从 NR 原件取前置均值等参考，同时重验原生及 49 行端点。

导出轻表与登记前，在实验目录执行 `PYTHONPATH=. python kvbinding/export.py`。只读 [运行清单](../results/kvbinding/index.txt) 的仓外凭据，核查数据、模型、环境、源码、运行与产物哈希。角色限既定开发面板。

复核 98 行多问时使用 `kvbinding/multi_score.py paired`，分题逻辑复用 [NR02](../kvreduce/multi_score.py)。计数用 `kvbinding/pair_score.py NO`。两个计分器只对开发面板执行，读入原模型回答和当前模型回答后合并统计。
