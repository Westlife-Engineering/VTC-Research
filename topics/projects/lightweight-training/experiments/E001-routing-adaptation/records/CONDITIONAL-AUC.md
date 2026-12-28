# O4 · 同产品、同机位下还能排出可见缺陷吗

2026-12-28 · Tier 3 · [配置](../configs/o4.json) · [评分](../lt/conditional_auc.py) · [测试](../tests/test_conditional_auc.py) · [双序核验](FIELD-ORDER.md)

## 先看哪些工件可比

每个开发组单独计算。正常与当前视角不可见分开，混合阴性仅作补充。每幅图均有原序与换序，按 Yes 在 A 或 B 对齐。每对工件均可比较**完全相同的两种题面**，不要求原序相同。同产品同机位还核验同一正常参考。下表为锁定清单的 local-measurement。每格依次列匹配对数、独立可见件数、独立阴性件数、覆盖产品数。

| 组 | 可见 / 正常 / 不可见 | 配正常 | 配不可见 |
|---|---:|---:|---:|
| dev1 | 96 / 48 / 48 | 36 / 31 / 32 / 18 | 33 / 27 / 29 / 17 |
| dev2 | 96 / 48 / 48 | 36 / 30 / 27 / 19 | 37 / 34 / 28 / 19 |
| dev3a | 107 / 46 / 44 | 79 / 61 / 32 / 11 | 70 / 55 / 31 / 10 |

每对等权，同件可多次参与。`coverage.csv` 另报同产品、仅原序题面相同等分母。可见件按 `mask_pixels × 400 < 1024²` 划为 tiny，其余为 large。dev2 的 large 对正常只剩 8 对、5 个产品。

## 判别标准（workspace-inference）

- 先看 `arm.csv` 的 `left=visible` 配 `right=normal`、`invisible`。用 Yes−No 两序分差的均值做 AUROC，同分计半。`all_auc` 全交叉，`product_auc` 限同产品，`cell_auc` 再限同机位。若仅根据产品、机位、参考和题面评分，匹配内只会得到 0.5。另看两种题面各自的 `cell_yes_A/B`，以及两序均严格排对的比例 `cell_both_strict`，后者同分也失败。
- `remix_auc` 将每个匹配对拆成两侧，再让两侧自由交叉。每件按原匹配出现次数重复，保留阴阳两侧的样本和权重。`remix_minus_all` 衡量构成改变，`cell_minus_remix` 衡量固定两侧分布后恢复匹配的变化。匹配内排序好仍可能利用成像条件或工件来源，不能据此断言已定位缺陷。
- `right` 留空时，`first_alarm` 是真实首符号两序报警率的平均，无效另报。`mean_alarm` 用两序平均分差严格大于零。两开发组之间再取阴性同产品同机位图对，分别在两个相同题面下计算同时报警率，再平均。`excess_joint_alarm` 扣去相同两侧权重自由交叉的同时报警率。若为正，说明同条件下误报有聚集迹象。共享正常参考和产品难度仍混在一起。`views.csv` 可追溯到工件。
- `paired.csv` 为同样本的 adapter 减 base_adapter。固定训练和部署预算时 `feature` 比 map 减普通投影。`train` 固定部署换训练预算，`deploy` 固定权重换部署预算，`both` 两者同步换，均为 64 减 16。待检视觉token 数看名称中的 q16 或 q64，尾数为训练预算，另有 16 个参考视觉token。共 14 个对照。
- 95% 百分位区间分别在正负两侧独立重抽工件，或按产品整组重抽。各臂共用索引并重建匹配权重。同产品内的配对随抽中的产品重复一次，自由交叉按两端频次相乘。无有效配对的重抽不计，见 `unit_valid` 与 `product_valid`。未含训练波动或多重比较校正。

## CPU 核验与登记

以下是正式 O4 前的接口核验。[登记器](../lt/records.py) 以 `--variant conditional`、入口 dev1 和八份完整 O4 Run 一次评分。核验六份清单、双序、四题 B1 请求、权重、实际预算及同预算的视觉特征和位置。三组共 581 件。

```bash
source env.sh
timeout 1200 taskset --cpu-list 16-18 "$LT_PY" -B -m lt.conditional_auc \
  --root "$LT_ROOT/manifests" --runs "${RUN_DIRS[@]}" --out "$OUT" \
  --shot 1 --bootstrap 2000 --seed 20261228
```

local-measurement · gpu41 CPU · `$LT_ROOT/logs/conditional-check-20261227T224423Z-gpu41-6cf265df-b040-4158-b855-51cbc0151322/`。六项单测见 `tests-01.log`，配置与权重校验见 `grid.log`。真实 E2-B1-map 与 E2-B1-level 两份已通过 Run 的 384 件离线检查见 `ordinary-02.log`。例如前者 dev1 配正常，全部、重配、同机位匹配 AUROC 依次为 0.8372、0.8947、0.9167。`full-01.log` 用冻结题单与八臂相同的模拟回答验证全部差值及其区间为零。仅验证统计实现。

## 正式评测

2026-12-28 · [SC-O4](../results/runs/20261228T015032Z-gpu41-cf60e65f925144cea4716aec74c64a45.json) 通过。以原题、原序开发组 1/2/3a 各一次登记 S1-O4、S2-O4、S3a-O4，[逐臂答题](../results/budget_cross.csv)和[并列审计](../results/budget_cross_ties.csv)。首份双序复核 [S1-O4order](../results/runs/20261228T015133Z-gpu41-228e4677aced4ebd9f00fe82778e3a2d.json) 因混合预算触发保护并失败。原配置和输出保留。按 K 分开重做 S{1,2,3a}-O4order-{16,64} 六次，均通过。跨预算比较使用 SC-O4 及[八格核验](BUDGET-CROSS.md)。

八格核验上节所述正式数据，命令见 BUDGET-CROSS 复验，另带 `--out`，绑核 12–15。输出 `$LT_ROOT/scores/budget-cross-audit-20261228T015555Z-gpu41-933d262e-fb2d-4ece-a439-396da4b67c5e`，summary.json SHA-256 `5b0256bfcff7ec4f24f23dfd4636ef02c5d78316ae7502c806d0ca5992988989`。[所选效应](../results/budget_cross_effects.csv)直接取自 estimates.csv。与 SC-O4 的比较统一改记 16 减 64，重抽实现和产品样本的随机流不同，区间以各自输出为准。
