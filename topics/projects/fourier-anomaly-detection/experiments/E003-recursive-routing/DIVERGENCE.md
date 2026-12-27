# R83 首次分歧只交换一格

本内核处理同一查询、同一低侧 LF、两个残差 Gram 下的自然轨迹。它不读取门、标签、语言分数、支持库或图像。换入的是另一个已有格的原行号，格子的特征与坐标保持。轨迹的输出顺序为优先序，送入语言模型前由外层恢复光栅顺序。

## 原始规则

直接包含 E001 的 [Track](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/trajectory.cpp) 及其使用的 E006 [first_diversity 与 ScaleMap](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/cross_routes.cpp)。固定 24×24 个候选、192 步、λ = 2、每步 β = 0.1、普通覆盖和残差距离重排。与 [R57](FROZEN_LF.md) 的双更新、开覆盖一角相同。

输入 G 为原查询余弦相似度，A 为原正常距离，E₀ 与 E₁ 是原始、替代残差方向的相似度矩阵。每份输入为对齐、C 连续、有限 FP32，A 的形状为 [576] 且在 [0,2] 内，三份矩阵均为 [576,576]。矩阵以 FP32 执行 1 减，不额外夹紧或对称化。两个自然顺序是长度 192、值在 0 到 575 且不重复的 int64 数组。

1. 首格前，普通与残差距离分别取排除自身后的每列最小值。首格后，对各自矩阵取已选行的逐列最小值。
2. 在剩余格上取普通距离的升序值，按残差距离升序名次赋回，得到 D。同分用原格号升序。残差距离全相同时保持各格普通距离。
3. C 为已选八邻格 j 提供的 max(0,G[j,i]) × A[j] 的最大值，初值 0。选择 D + 2 × max(0,A − 0.1 × C) 最大的剩余格，平手取原号较小者。C 使用普通 G，残差距离的改动不进入覆盖公式。

## 只改变一次选择

`compare(gram, a, full, alt, order0, order1, verify=False)` 返回 `(alt_once, full_once, diag)`。C++ 按两份 E 分别用原 Track 重算完整自然顺序并逐项校验。首次分歧前两者共享已选格前缀，各自的残差距离状态仍由本规则独立计算。在分歧步前为每一方复制自身 Track 状态，仅改这一格。仍按原顺序删除候选、增加步号、更新距离和覆盖，后续交回 Track 正常推进。若分歧恰在第 192 步，换入后直接结束。完全同序时两个结果保持原序。

| 输出 | 对照自然顺序 | 强制换入 | 后续使用 |
|---|---|---|---|
| alt_once | order0 | order1 的分歧格 | E₀ |
| full_once | order1 | order0 的分歧格 | E₁ |

`diag` 为扁平 JSON 字典。`first` 是从 1 起算的首次分歧步，完全同序为 0。`full_winner`、`alt_winner` 是该步两个自然赢家的原号，同序时均为 −1。以下字段分别带 `alt_once_` 或 `full_once_` 前缀，同序时全部为 0。

- `gap` 为本规则在同一前缀下的最优分减去强制格的分。两项均按原 FP32 路径计算，再各自转为 FP64 相减。
- `rank` 为强制格在本规则中按分数降序、格号升序的名次，1 起算。存在分歧时至少为 2。若分差为零，原赢家的格号必须更小。
- `max_diff`、`final_diff` 是各步前缀集合中单边差集大小的峰值和第 192 步的值。一个原格被另一个格替换计 1。共同格从两条轨迹中较晚的到达步起计入交集。
- `rejoin` 为强制后与自己自然前缀集合首次恢复相同的步号，未发生记 0。同一步的活动格按原序排列，距离取最小，覆盖取最大，后续决策由已选集合和固定规则确定。因此重合后的所有优先序必须相同。内核实际继续计算并断言该性质。

## 只观察每一步的另一种选择

`cross(gram, a, full, alt, order0, order1, verify=False)` 也独立复原两个自然顺序。固定 order0 的每一个实际前缀，在该前缀上用 E₁ 提议下一格。仅记录提议，每次仍加入 order0 本步赢家。相反方向固定 order1 并用 E₀ 提议。

返回 `full_changes`、`full_outside`、`alt_changes`、`alt_outside`。前缀名指被固定的一方。changes 计提议与本步实际选择不同的步数，outside 计提议落在本方最终 192 格之外的步数。各自分母均为 192，重复提议逐次计数。同一格可被提议 192 次。每步提议必须尚未入选。首次分歧前须一致，首次分歧步恰好提议对方的赢家。两方向均检查 0 ≤ outside ≤ changes。固定前缀下的分歧与单次换格后的后续变化分别记录。

## 构建和独立核对

`native()` 只加载预建共享对象。构建时与上游保持相同的浮点选项，隐藏原入口，仅公开两个 R83 接口。须由外层绑定两份上游源文件、内核和共享对象摘要。下列为未经执行的命令示例，状态 `unverified`。

```bash
source env.sh
g++ -std=c++17 -O3 -fPIC -shared -fvisibility=hidden -fno-fast-math -ffp-contract=off \
  -I "$E1/bank" -I "$E6/extension" divergence.cpp -o "$R/build/divergence_v1.so"
"$PY" -B -m unittest -v test_divergence
```

`reference` 独立使用 NumPy 重算全部已选行的列最小距离、活动集重映射、八邻域覆盖和决平。compare 开启 verify 后核对两条自然顺序、两条干预全序、原生分差与名次，并逐步用集合交叉核对差集。cross 开启 verify 后另核对两个方向各 192 个逐步提议。小批使用此路径，测试覆盖完全同序、首步与末步分歧、分数并列、永久不重合和错误父序拒收。
