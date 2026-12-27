# R111 固定布局的掩码行与对照行

Tier 2 静态准备，合成测试 [test_swap_matched.py](test_swap_matched.py) 尚未运行。此模块只用于离线归因。原选集、分支、供体、读出阈值先冻结。真实掩码不得进入在线选格、拟合、校准或部署。调用方核实正常供体与查询同产品，所有干预共用同一供体及原位置。

## 约定

`cost(query, donor)` 接受从 BF16 精确扩宽的有限 FP32 数组，形状均为 [576, 3584]，原图行号 0 至 575。返回 FP64 的 576 个平方扰动量，即每行查询向量与**供体同号行**的平方欧氏距离。按 32 行分块，FP64 做差、平方、沿通道求和，不重新归一化。可共用同一查询和供体的结果。

`choose_cost(cost, selected, target, *, exclusive=None)` 对全部合资格命中格匹配。直接输入特征时为 `choose(query, donor, selected, target, *, exclusive=None)`。传入实际严格升序的冻结选集。全图传 `range(576)`，不得把空列表当全图。target 传真实非零格号，exclusive 可选传某一子集，例如 R 独有格。target 和 exclusive 无顺序要求，各自都不允许重复。

先求 allowed 为选集与限制集的交集，默认整个选集。处理格为 allowed 中全部命中格，对照池为 allowed 中全部未命中格。单行诊断使用 `single_cost(cost, selected, target, weights, *, exclusive=None)` 或 `single(query, donor, selected, target, weights, *, exclusive=None)`。weights 用 576 维非负面积或只含全部命中格正面积的字典，正权重格须与完整 target 一致。在合资格命中格中取面积最大者，平局取小格号。其余命中格仍排除出对照池。

```python
ids, area = record["target"]
d2 = cost(query, donor)
all_hit = choose_cost(d2, selected, ids, exclusive=eligible)
single_hit = single_cost(d2, selected, ids, dict(zip(ids, area, strict=True)), exclusive=eligible)
```

## 配对与使用

每格尺度为平方扰动的平方根。两侧分别按尺度升序、原格号升序排列。若 a≤b 且 c≤d，交叉配对相对顺序配对的额外平方差为 2(b−a)(d−c)≥0，故一维有最优顺序解。设有 m 个处理格、n 个对照候选。处理到第 i 格时只需在前 i+s 个对照中选 i 个，s 从 0 到 n−m。选末格的代价为上一行同 s 的最小代价加本对尺度差平方，跳过则用本行 s−1 的值。前缀最小值完成一整行。完全平局跳过更晚候选。DP 不作贪心截断或容差打平，代价按 FP64 计算，回溯表大小为 m×(n−m+1) 个布尔量。

- 返回原生字典。`status` 依次判断 empty_allowed、no_hit、insufficient_controls，余为 ok。仅 ok 可形成配对。其余保留 treated 和 treated_sq，control 和 pairs 为空，control_sq、mismatch_sq 和 max_gap 为缺失。不得把未匹配样本按效应零计入平均。
- `allowed_n`、`hit_n`、`pool_n` 始终按单行收缩前统计。`treated` 和 `control` 各自按原格号升序。`pairs` 逐对给出处理格号和对照格号，按处理尺度排序。`treated_sq` 与 `control_sq` 是各组原始平方扰动总和。`mismatch_sq` 是各对 L2 范数之差的平方和，`max_gap` 是最大绝对范数差。
- 模块只产出索引与核查量。两次干预分别从同一份原查询开始，一次替换全部 treated，另一次替换全部 control。格 i 只换为供体格 i，配对两端**不相互交换**。其余行、原始选集、顺序、位置、提示和判分均保持。变更后的模型输入须真实前向。若只存压缩后的行，须先把原格号映射到其在 selected 中的序号。

等数量及最优范数匹配仍可能有大失配。记录不可匹配率与失配量，分别报告同图分差和固定阈下的双向翻转。对照只约束扰动大小，未控制方向、纹理、布局偏好、供体配准误差或视觉塔已有的跨位置混合。未命中格也可能携带异常信息。两臂独有格分析的合资格样本可能不同，跨臂配对时另报共同分母。
