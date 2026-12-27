# D12 · 正常距离与多样性距离何时影响选格

[R12 预设](records/R12.md) · [选择定义](JOINT.md) · [诊断程序](joint_diagnostics.py) · [合成测试](test_joint_diagnostics.py)

## 统计单位与解释

以下设计和一致性条件为 workspace-inference。首格由正常库距离 A 决定。每张图固定 192 格，距离比较的分母始终为首格后的 **191 个胜者**。每张图每臂核对三种计数非负且和为 191。汇总率以该层所有图的 191 倍为分母，也等于每图比例的算术平均。

| 记录 | joint 与 frozen | diverse |
|---|---|---|
| a_lt_d | A 较小，胜者得分为 A | 若加回 A 限制，该胜者当步得分会下降 |
| a_eq_d | 两个 FP32 值相等 | 加回 A 不改变当步得分 |
| a_gt_d | D 较小，胜者得分为 D | 加回 A 不改变当步得分 |

joint 与 diverse 的 D 来自各自当时的已选集合。frozen 的 D 永远只看首格，191 个胜者来自一次固定排序。diverse 实际忽略 A，计数仅供反事实解释。三项累计值没有记录每一步的事件序号，也不包含落选候选的 A 和 D。因此不能从某次 A>D 精确定位首次偏离静态排序的原因。

每个候选分别对 A192，再以 joint 对 frozen、joint 对 diverse、frozen 对 diverse。所选集合指 192 个实际送入模型的原行号，决策顺序指选格优先序。相同集合必须有完全相同的位置、Yes/No、分差与掩码证据。仅优先序不同不会改变读出。按库、A 与独立正常校准分开汇总，A 另列微小、其他异常和正常三个互斥子集。逐产品沿用同一口径。各项只作描述，不重新标定或评价报警。分数升高仅表示 Yes 减 No 增大。真实报警及区间使用独立的 S12。

## 可以推翻错误解释的检查

- 零次 A>D 仍可改变集合。一个原本 A 很高的候选可能因接近前缀被压低而未选中。反过来，出现 A>D 也可能完全保留原先顺序。对 A192 的 zero_gt_changed_set 和 gt_same_order 记录这两类同图反例。
- 若 joint 或 frozen 全部胜者满足 A≤D，且和 A192 同集，则必须同序。任意后来的胜者在更早步骤的 D 至少一样大，当时它的分数也等于 A。所有共同胜者之间只能按 A 降序、原行号升序选出。若同集却异序，至少一次胜者被 D 限制。
- joint 与 frozen 的前两格必须相同。共同入选格的动态 D 不大于仅看首格时的 D，所以 joint 的 A<D 数最多比 frozen 多出非共同格数，A>D 数最多比 frozen 少同样数量。joint 末步得分不高于 frozen 末步，因为 joint 的 191 个后续胜者在 frozen 排序中的分数均不低于 joint 的末步得分。
- 若 diverse 的胜者没有一次 A<D，则它们逐步加回 min(A,D) 后仍能胜出。其他格只可能降分，同分规则不动，因此 joint 和 diverse 必须同序。若两臂同序，则每一步的 D 输入都相同，三种计数都应相等。
- 核对角色与图像身份、输入签名、首格、紧凑序列位置、A 图谱与 Gram 哈希、固定预算、步数及选格内核的单调检查标志。A 图谱的参照哈希来自 R01 的 merger-only。对 R12 借用的原始读出，依据来源臂名、选集、位置和三个分数核验与 R01 实际前向一致。R12 内部复用也检查真实来源。本诊断不重新运行视觉塔、生成距离矩阵或读缓存。

## 注册与输出

使用 [study.py](study.py) 登记的 CPU 分析，脚本接收 study.json 路径。建议配置如下。

```python
from designs import study
study("D12", ["R01","R12"], "records/R12.md", "joint_diagnostics.py",
      ["paired.py","match_gate.py","joint_router.py","joint.cpp",
       "test_joint_diagnostics.py","JOINT_DIAGNOSTICS.md"],
      outputs=["summary.json","products.csv","cases.jsonl","audit.json"],
      kind="analysis", amount=100_000_000)
```

仅允许已验收的 R01、R12 和清单 A、calibration。两父样本哈希、模型与读出必须匹配，且 R12 的视觉缓存与复用索引均指向原 R01。只通过登记的预测文件读取逐图记录。

- `out/summary.json` 的 rows 按库、角色、图类、候选和参照汇总。size=all 涵盖整层，不能再与子集相加。winners 和各距离计数只描述候选，同一候选换参照时会重复。以 reference=A192 的三行读取三臂分布。`*_rate` 在 [0,1] 内。`*_images` 指至少出现一次的图数，`*_all_steps` 指所有 191 个胜者均属于该项的图数。
- same_set、same_order、same_set_reordered 均为图数。changed_groups 按至少一图换集的原组去重。common_rows 是同图交集格数之和，overlap_rate 除以图数乘 192。每图替换格数等于 192 减交集格数。mean_prefix 表示相同开头的平均长度。score、hit、coverage 统计候选减参照的方向、有效图数与均值，正常图不计入掩码证据分母。
- coincidence 中的 set_mask、order_mask 按 joint、frozen、diverse 的顺序排列三位，每个 1 表示该臂和 A192 相同。例如 011 表示后两臂与 A192 相同而 joint 不同。各掩码记录非零图数，未列模式为零。
- `out/products.csv` 使用与 rows 相同的列，按产品细分。`out/cases.jsonl` 每图一行，trace 保存计数、比例和读出来源，pairs 顺序与 summary 的 pairs 相同。first_difference 使用从 1 开始的步号，完全一致为空。明细只留执行端。
- `out/audit.json` 记录预测摘要、父回执、配置、代码及清单哈希和三个输出的哈希。verified_rows 为 A192 和三条 R12 臂的记录数，其他 R01 臂只供身份、一致性和来源核验。

## 核验边界

2026-12-26，gpu41 CPU，local-measurement。实验目录执行以下合成测试。4 项通过，含模拟登记、同集异序、错误轨迹拒收和随机单位向量与并列值下的独立全前缀计算。未读真实逐图结果，未运行正式诊断。终端输出未另存。

```bash
source env.sh
taskset -c 116-119 "$PY" -B - <<'PY'
from control import lock
with lock("timing", shared=True):
    import unittest
    unittest.main(module="test_joint_diagnostics", verbosity=2)
PY
```
