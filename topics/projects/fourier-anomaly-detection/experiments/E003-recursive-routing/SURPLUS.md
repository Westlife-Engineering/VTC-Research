# R33 · 已选格距离减去正常距离

[CPU 内核](surplus.cpp) · [接口与构建](surplus.py) · [合成用例及独立复验](test_surplus.py) · [R12 纯 D](JOINT.md)

## 要检验的问题

以下是 workspace-inference。低侧 LF 用查询格对十近邻均值的残差方向重排多样性距离。若低侧的主要作用是补齐图内仍缺失的正常参照，可以优先选那些离已选行远、却与正常库相近的格。两种距离同为余弦距离，先试单位系数的差值。这个规则也可能漏掉唯一缺陷格，尤其在门误将异常图送到低侧时。

第一阶段只换低侧。分派、高侧、正常库、读出和预算由上层固定。六种选择器只接收 A 与查询 Gram，不读取分支、十近邻、位置掩码或标签。即使省去低侧的邻居排序和残差 Gram，也仍须计算到正常库的第一近邻距离 A。该干预不直接减少正常库大小。质量复核需将原阈与重校准分开，特别注明高侧读出未变却因共享阈值移动而翻转的样本。

## 六种选择顺序

A 是查询格到全部产品正常行的最小余弦距离，G 是归一化后的查询行内积。首格 s 取 A 最大者。对已选集合 S 和未选格 i，定义

\[
D_S(i)=\min_{j\in S}(1-\operatorname{clip}(G_{ji},-1,1)).
\]

只在剩余格中选择。所有同分，包括首格和最低 A 同分，均取原格号小者。距离、加减和排序键统一用 FP32 舍入后的值，不加容差，不把负分截断。表内步数指实际生成决策分数的轮数，包含首格。

| mode | 第 2 格开始的规则 | steps | updated |
|---|---|---|---|
| `minus` | 最大化 D_S − A | k | true |
| `plus` | 最大化 D_S + A | k | true |
| `diverse` | 最大化 D_S，与 j12_diverse 同序 | k | true |
| `frozen_minus` | 按 D_{s} − A 降序一次取足 | min(k,2) | false |
| `frozen_plus` | 按 D_{s} + A 降序一次取足 | min(k,2) | false |
| `least` | 按剩余 A 升序一次取足 | 1 | false |

同号的动态和冻结规则至少前两格相同。纯 D 隔离 A 在后续步骤的作用，加法检验 A 的方向，最低 A 检验单纯偏向正常格能否达到相近效果。动态内核每步只需读最新所选格的 Gram 行。已入选行采用单独的排除判断，保证在最大分数低于 −1 时仍不会重复入选。静态规则先完成一次局部排序。开启审计后才按该次序回放真实 D，回放不影响候选顺序。

## 接口与统计

```python
import surplus
from test_surplus import verify

order, stats = surplus.select(a, gram, 192, "minus", inspect=True)
verify(a, gram, 192, "minus", order, stats)
library_path = surplus.native()._name
```

输入为有限 FP32 的 A[n]、G[n,n]，A 取值在 [0,2] 内。支持 1 ≤ k ≤ n ≤ 576，实际图 n=576，预算为 192 或 72。只读和跨步数组可用。调用者负责归一化、Gram 的含义及光栅行序。返回的 order 为零基 int64 决策顺序，最终读出按原位置升序收集。独立的 `test_surplus.oracle(a, gram, k, mode)` 在每一步从完整前缀重算距离，返回参考顺序和完整诊断。`verify` 仅核对传入的一张图，成功返回 True，适合小批逐图复查。

`inspect=False` 仅返回 steps 和 updated。updated 标识选格规则是否使用动态距离，与是否开启审计、实际预算能否出现第三格无关。开启后增加以下字段，除终局计数外均在选入该格之前取值。涉及时序的计数只覆盖第 2 至第 k 步。

| 字段 | 定义 |
|---|---|
| first_score / last_score | 首格 A 与末步实际排序键。k=1 时后者为 None |
| negative | 获选的实际排序键严格小于零的次数。最低 A 用 A 作升序键，只有两种减法可能产生负数 |
| d_lt_a / d_le_a | 真实前缀下获选格 D_S < A 和 D_S ≤ A 的次数 |
| first_d_le_a | 真实 D_S ≤ A 的首个选中步号，从 1 起算，最早为 2，未发生为 None |
| score_d_le_a | 实际排序所用 D ≤ A 的次数。冻结规则按距首格的 D 比较，最低 A 为 None |
| remaining_d_gt_a | 第 k 格也加入 S 后，未选格中仍满足 D_S > A 的行数 |

动态 `minus` 的每个剩余分数只能持平或下降，候选集合逐步缩小。若第 t 步胜者首次满足 D_S ≤ A，此步全体候选都已非正。因此 `d_le_a == k - t + 1`、`remaining_d_gt_a == 0`，且 `negative == d_lt_a`。启用审计时内核拒收后续又出现的正差或终局正差，独立复验也逐步检查。即使没有出现非正胜者，最后一格加入后也可能恰好清空全部正差。冻结减法中的真实 D 与打分 D 不同，不套用上述后缀判据。

## 手动构建与复核

以下命令均为 unverified。由执行方在 E003 目录及授权的 CPU 范围内运行。编译入口内部获取共享 timing 锁。运行期只加载 `$R/build/surplus_v1.so`。同路径已有库时只允许字节一致的复核，不覆盖其他构建。

```bash
source env.sh
"$PY" -B surplus.py --build
"$PY" -B - <<'PY'
from control import lock
with lock("timing", shared=True):
    import unittest, test_surplus
    unittest.main(module=test_surplus, verbosity=2)
PY
```

合成用例覆盖两档完整尺寸、离散小矩阵的所有预算、全负并列、浮点舍入同分、静态与实际距离分离、非正后缀、错误诊断拒收和非法输入。纯 D 逐格对照另需已有的 `$R/build/joint_v1.so`。此说明未给出真实数据、编译、测试或时延结论。
