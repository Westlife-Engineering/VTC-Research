# A13 · 如何复算选步和同路复查

2026-12-28 · gpu41 · Tier 3。依据[专项预案](SPECIALIST-EVAL.md)，使用[独立评分入口](../lt/specialist_choice.py)。本页只说明算法、收据和合成检查。训练域的复查工件在历史研究中已经用过。开发域的双部署结果另表解释。

## 选择前后各允许读取什么

1. 重验八条专项训练、预热权重与训练和评测的工件隔离。选择阶段只按标签索引查找 28 个成功的 A13 评测。每个网络分别以 wide、DIV 实测。每组一次起点、两条学习率各三次快照，均包含 576 件选择题和 192 件训练锚点。起点的专项步数为 0，实际加载共享预热第 384 步。
2. 逐件核对登记、输入清单、父权重、实际模型哈希、缓存命中、工件和题目顺序、菜单和答案、首符号解码、位置和序列长度。正常参考为 16 个池化视觉token，待检图从 16×16 原网格取 16 个视觉token，检查来源索引、特征摘要和参考一致性。相同路由的布局在两网络、两学习率、各步和起点间逐件保持一致。锚点与实际专项训练前 192 件的布局摘要相等。
3. 每题按菜单 logits 以双精度重算 CE，先三问平均再对工件平均。只以选择组 CE 排序。完全同分先取早步，再取 10⁻⁴。每个网络和路由各选一次，起点、锚点与单率最低点均无额外入选机会。
4. 复查只放行起点、两种学习率各 192 步及六选一，按网络、路由、学习率和步数去重。复查评分先用选择预测重建收据，逐字段比对成功后再读复查预测。每一行的来源可沿 `sources.csv` 的 `run` 追至 `$LT_ROOT/runs/<run>/` 的配置、证据、布局和预测。

## 读表

- `grid.csv` 中 `selected`、`frequency` 是六选一结果与重抽选择频率，`rate_selected`、`rate_frequency` 只描述该学习率的三个时点。`decisions.csv` 仅四行。收据 `specialist_choices.json` 保留各权重摘要与可复查名单，`summary.json` 锁定输出、代码及上游训练验收。
- `cost.csv` 按每个网络和路由列新增专项开销。搜索训练共两条 192 步轨迹，各用相同 1,536 件，答案曝光计两次。选择与锚点评测量含起点，复查题量按去重后的计划计算。共享预热每网络 384 步单独计算。这里不推算耗时。
- `training.csv` 只含锚点，`metrics.csv` 和 `points.csv` 对应当前选择或复查组。首符号按全词表贪心严格匹配，三问全对为 `singles`。可见件 `joint_strict` 要求类别与位置分别去空后严格胜出，并列不计。正常、不可见两组的 `vis_alarm` 分别表示误报。分题 `vis_ce/type_ce/loc_ce` 是完整菜单损失，`binary` 与 `specific` 是对三问均值的两项贡献。
- 复查 `comparisons.csv` 中 `policy` 取 `start/base/slow/chosen`，其中 base、slow 均为 192 步。每个网络的 `wide_minus_div` 是 wide 减 DIV。主判断取 `chosen` 下 `change_in_wide_minus_div` 的 `all/ce`，即选中后两路差减起点两路差。交互行 `t320-m512` 再将两网络的对应差相减。`delta` 均为 `after` 减 `before`。直接两臂的二值指标用 `up/down` 记 0→1 和 1→0，分母为 `n` 件。报警指标上升表示更多报警。
- 各臂使用相同的 24 个产品块配对重抽 2,000 次，种子 20261228。区间取重抽分布的 2.5% 和 97.5% 分位数。复查固定所选权重，区间不含重新选步、重训或换随机种子的变异。

## 命令

在实验目录执行。下列选择与复查评分命令为 `unverified` 示例。输出目录必须是新的。两次评分之间须先按冻结名单完成物理复查并登记。

```bash
source env.sh
SEL="$LT_ROOT/scores/a13-selection"
timeout 1450 taskset -c 44-47 "$LT_PY" -B -m lt.specialist_choice --out "$SEL"
timeout 1450 taskset -c 44-47 "$LT_PY" -B -m lt.specialist_choice --out "$LT_ROOT/scores/a13-recheck" --recheck "$SEL/specialist_choices.json"
```

## 合成验收

2026-12-28 08:23 UTC，gpu41，`source env.sh` 后执行 `timeout 120 taskset -c 44-47 "$LT_PY" -B -m unittest discover -s tests -p 'test_specialist_choice.py' -v`。[五项合成测试](../tests/test_specialist_choice.py)通过，覆盖起点排除与同分次序、复查去重、配对方向与双向翻转、逐件预测及布局错配、文件多行、收据改动和重算失败时阻断复查。仅用 CPU，不读真实预测。此项检查不构成任务质量证据。
