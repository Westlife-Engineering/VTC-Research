# 跨路由和权重的配对比较

2026-12-28 · [比较器](../lt/score_compare.py) · [基础指标与输入核验](SCORE.md) · [合成单测](../tests/test_score_compare.py)

## 怎样看专项训练前后

一臂写成 `adapter/route`。每次只比较同一题单、同一 shot 和相同题型。文件可以包含多臂，分片合并后逐臂校验完整题单。若同一路由有多份权重，须以不同 Adapter 名称区分。对已有 `option_order` 的预测，额外核对选项语义顺序。每条 `--pair 名称 基线 候选` 计算候选减基线，每条 `--interaction 名称 旧对 新对` 计算新差减旧差。两者可重复传入，交互只引用已声明的配对。

下列 C1 示例（unverified）中，`PRED` 数组应包含 B1-m512 和两份 C1-x 的预测路径，`OUT` 指向新目录。一般只需列与当前问题有关的对照。

```bash
source env.sh
timeout 1200 taskset --cpu-list 16-18 "$LT_PY" -B -m lt.score_compare \
  --manifest "$LT_ROOT/manifests/dev1.jsonl" --pred "${PRED[@]}" --out "$OUT" \
  --shot 1 --fields vis type loc binding --bootstrap 2000 --seed 20261228 \
  --pair B m512/global m512/partition \
  --pair C c1_global/global c1_partition/partition \
  --pair Swap c1_partition/global c1_global/partition \
  --pair Gown c1_partition/global c1_global/global \
  --pair Pown c1_global/partition c1_partition/partition \
  --pair Gwt c1_global/global c1_global/partition \
  --pair Pwt c1_partition/global c1_partition/partition \
  --interaction BC B C --interaction OwnMinusSwap Swap C --interaction Match Gwt Pwt
```

| 名称 | 读数与解释（workspace-inference） |
|---|---|
| B、C、BC | B 是共享预热权重下 Partition 减 Global。C 是各自专训后两个完整系统的差。BC 等于 C 减 B，衡量专项训练如何改变差距。还需核两份训练的起点、数据、监督和步数。 |
| Swap、Gown、Pown | Swap 在互换权重后仍计算 Partition 减 Global。Gown 和 Pown 固定各自推理路线，比较用本路线专训权重和用对方专训权重。 |
| OwnMinusSwap | C 减 Swap，等于 Pown 减 Gown，衡量哪条路由对权重匹配更敏感。两条路线都同等获益时此值为零。 |
| Gwt、Pwt、Match | 固定 Global 专训权重、固定 Partition 专训权重，各算一次 Partition 减 Global。Match 等于 Pwt 减 Gwt，也等于 Pown 加 Gown。求两条路线的平均匹配效应时，点估计和区间端点都除以 2。 |

## 怎样读输出

先在 `summary.json` 核对输入路径、哈希、题单、权重名称、视觉token 分布及 `greedy_conflicts`。权重内容与推理配置须回到父 Run 的加载记录。其余表只输出存在的比较。按 `mode / subset / field / metric` 锁定指标，随后按臂名、`pair` 或 `contrast` 查数。各项比率及 AUROC 均为 0–1，准确率差乘 100 得百分点。

- **单臂和配对。** `arm.csv` 给单臂值。`paired.csv` 给 `base / value / delta`，以及同一观测的数值上升与下降次数。答对率、屏蔽后的具体首选正确率及 `recognized_yes` 另报救回和丢失。`transitions.csv` 按同一对臂列答案状态转移。准确率以模型实际回答的 `first` 为主，限定字母的 `constrained` 作诊断。
- **交互。** `interaction.csv` 给旧对差 `base_gap`、新对差 `gap` 和两者之差 `interaction`。`flipped` 仅表示差值异号。看误报率、名次时降低才代表改善。`same_budget` 核对所有相关臂每题各图槽及额外视觉token 数，`same_side_budget` 仅核对两对基线之间和两对候选之间。两者都不校验耗时。
- **AUROC。** `mode=margin` 用可见性题的语义 Yes logit 减 No logit。即使首 token 非法也保留诊断分。`mean_margin` 为每个子组均值。`auroc` 把可见件当正例，在 `visible_vs_normal`、`visible_vs_invisible`、`visible_vs_both` 分别与正常件、不可见件、两者合并比较。合并按图计，正负分数相等记半胜。AUROC 衡量排序能力，不能代替固定阈值下的误报与召回。
- **辨认与报警。** 仅在可见和微小子组，`constrained / specific_top1` 将无缺陷选项屏蔽。字段 `type`、`loc` 为具体类型或象限正确，`type_loc` 为两道单问分别都对。`binding` 另计。对前三个字段，`mode=decomposition` 交叉屏蔽后的辨认结果 `recognized / missed` 和可见性题严格首 token 的语义 `yes / no / invalid`。六种状态共享全部合格可见图分母，合计为 1。例如 `recognized_yes` 是能辨认且实际报警的占比，`recognized_no` 是强制具体作答能辨认却回答不可见的占比。只报真实端到端三题全对时选 `first / singles / accuracy`。
- **不确定性。** 默认按指标有效工件组配对重抽 2,000 次，使用各臂同一次抽样重算差和差中之差。AUROC 按工件组抽样权重重新计算中秩，剔除缺正例或负例的抽样。`n_pos / n_neg` 记原始分母，`valid_draws` 记有效次数。`lo / hi` 为 2.5 与 97.5 百分位。少于两个组或无有效重复时留空。区间用于探索，没有校正多重比较。

## CPU 验证（local-measurement）

gpu41，0 GPU·h，基线 `67c791f3f5a24d0a0986d26682d841d947ef2040`，比较器 SHA-256 为 `4d2f4d899e05ea7429daf4a3d4f06164b38f501a9d326e26fb028564b8e3ea70`。证据目录为 `~/vtc-runs/lightweight-training/E001-routing-adaptation/logs/compare-20261227T213429Z-gpu41-b62a797a-a193-4dac-9eca-b77bc02f7f8e/`。

1. 在实验目录加载 `source env.sh`，执行 `timeout 180 taskset --cpu-list 16-18 "$LT_PY" -B -m unittest discover -s tests -p 'test_score*.py' -v`，12 项测试通过，包括 5 项新增测试。含人为冲突和无效回答的合成输入只用于单测，详见 `unittest-01.log`。
2. 对已通过的 S1-cross（`20261227T213115Z-gpu41-5d3afc1eea3840e9bdb68b6ba366b885`）取冻结预测与原摘要，按原有 27 臂、42 对和 16 个交互重算。4,374 条单臂、6,804 条配对、2,592 条交互及 6,228 条状态转移均匹配，浮点绝对误差不超过 10⁻¹²。按正负例逐对穷举复核全部 81 个 AUROC，结果一致。真实预测的 `greedy_conflicts` 为 0。
3. 原始核对脚本 `verify_s1.py` 和日志 `verify-01.log` 留在证据目录，日志 SHA-256 为 `f843e0869bfc376cc387a16f7af04b9e2779c7a73a76110f0d171b6f2db60144`。只检验比较器与既有 S1-cross 的一致性，C1 专训结果由相应的正式 Run 另记。
